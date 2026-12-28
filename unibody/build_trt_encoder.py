"""Build the optional FP16 TensorRT encoder for the released UniBody checkpoint."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from unibody.accelerate import (
    BLOCKS, BODY_LEN, HAND_LEN, HEAD_DIM, HEADS, PACKED_LEN, WIDTH,
    checkpoint_config, checkpoint_digest, metadata, metadata_path, plan_digest, tensorrt,
)


def validate_weights(weights):
    hidden = 5120
    for index in range(BLOCKS):
        prefix = f"blocks.{index}."
        shapes = {
            "norm1.weight": (WIDTH,), "norm1.bias": (WIDTH,),
            "norm2.weight": (WIDTH,), "norm2.bias": (WIDTH,),
            "attn.qkv.weight": (3 * WIDTH, WIDTH), "attn.qkv.bias": (3 * WIDTH,),
            "attn.qkv.bias_mask": (3 * WIDTH,),
            "attn.proj.weight": (WIDTH, WIDTH), "attn.proj.bias": (WIDTH,),
            "mlp.w1.weight": (hidden, WIDTH), "mlp.w1.bias": (hidden,),
            "mlp.w2.weight": (hidden, WIDTH), "mlp.w2.bias": (hidden,),
            "mlp.w3.weight": (WIDTH, hidden), "mlp.w3.bias": (WIDTH,),
            "ls1.gamma": (WIDTH,), "ls2.gamma": (WIDTH,),
        }
        for suffix, shape in shapes.items():
            name = prefix + suffix
            if name not in weights or tuple(weights[name].shape) != shape:
                raise ValueError(f"Expected {name} with shape {shape}")
    if any(weights.get(name, torch.empty(0)).shape != (WIDTH,) for name in ("norm.weight", "norm.bias")):
        raise ValueError("Unexpected final normalization shape")
    if any(name.startswith(f"blocks.{BLOCKS}.") for name in weights):
        raise ValueError(f"Expected exactly {BLOCKS} encoder blocks")


def build(checkpoint, output, workspace_mib, optimization_level):
    trt = tensorrt()
    with checkpoint.open("rb") as stream:
        checkpoint_hash = checkpoint_digest(stream)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    checkpoint_config(state["cfg"])
    if state.get("lora"):
        raise ValueError("TensorRT requires the released full-backbone checkpoint")
    weights = state["backbone_sd"]
    validate_weights(weights)

    log = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(log)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 2**20)
    config.builder_optimization_level = optimization_level
    config.max_aux_streams = 0
    config.clear_flag(trt.BuilderFlag.TF32)
    dtype = trt.float16
    torch_dtype = torch.float16
    tokens = network.add_input("tokens", dtype, (-1, -1, WIDTH))
    sin = network.add_input("sin", trt.float32, (-1, 1, -1, HEAD_DIM))
    cos = network.add_input("cos", trt.float32, (-1, 1, -1, HEAD_DIM))
    profile = builder.create_optimization_profile()
    for name, shape in (("tokens", (1, PACKED_LEN, WIDTH)),
                        ("sin", (1, 1, PACKED_LEN, HEAD_DIM)),
                        ("cos", (1, 1, PACKED_LEN, HEAD_DIM))):
        profile.set_shape(name, shape, shape, shape)
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("Could not add TensorRT optimization profile")

    # TensorRT borrows these buffers until the build finishes.
    buffers = []

    def constant(value):
        if isinstance(value, torch.Tensor):
            value = value.contiguous()
            data_type = dtype if value.dtype == torch_dtype else trt.float32
            data = trt.Weights(data_type, value.data_ptr(), value.numel())
        else:
            value = np.ascontiguousarray(value) if value.ndim else value
            data = trt.Weights(value)
        buffers.append(value)
        return network.add_constant(tuple(value.shape), data).get_output(0)

    def cast(x, target):
        return network.add_cast(x, target).get_output(0)

    def op(a, b, kind):
        return network.add_elementwise(a, b, kind).get_output(0)

    def mul(a, b):
        return op(a, b, trt.ElementWiseOperation.PROD)

    def add(a, b):
        return op(a, b, trt.ElementWiseOperation.SUM)

    def linear(x, name, masked_bias=False):
        w = constant(weights[name + ".weight"].to(torch_dtype).unsqueeze(0))
        bias = weights[name + ".bias"]
        if masked_bias:
            bias = bias * weights[name + ".bias_mask"]
        b = constant(bias.to(torch_dtype).reshape(1, 1, -1))
        y = network.add_matrix_multiply(x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE)
        y.name = name
        return add(y.get_output(0), b)

    def norm(x, name):
        scale = constant(weights[name + ".weight"].float().reshape(1, 1, -1))
        bias = constant(weights[name + ".bias"].float().reshape(1, 1, -1))
        layer = network.add_normalization(cast(x, trt.float32), scale, bias, 1 << 2)
        layer.epsilon = 1e-5
        layer.name = name
        return cast(layer.get_output(0), dtype)

    def reshape(x, shape, before=None, after=None):
        layer = network.add_shuffle(x)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    indices = [constant(np.array(i, np.int32)) for i in range(3)]
    rotation = constant(np.roll(np.arange(HEAD_DIM, dtype=np.int32), HEAD_DIM // 2))
    signs = np.ones((1, 1, 1, HEAD_DIM), np.float32)
    signs[..., :HEAD_DIM // 2] = -1
    signed_sin = mul(sin, constant(signs))
    # Native IAttention expects Q or K to carry the SDPA scale.
    attention_scale = constant(torch.full((1, 1, 1, 1), HEAD_DIM ** -0.5, dtype=torch_dtype))

    def apply_rope(x):
        x = cast(x, trt.float32)
        rotated = network.add_gather(x, rotation, 3).get_output(0)
        return cast(add(mul(x, cos), mul(rotated, signed_sin)), dtype)

    def attend(q, k, v, name):
        attention = network.add_attention(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, False)
        attention.name = name
        attention.decomposable = True
        return attention.get_output(0)

    def isolated_attention(q, k, v, name):
        # Project body + hands together, but keep the three softmax domains separate.
        body, hands = [], []
        for item in (q, k, v):
            body.append(network.add_slice(item, (0, 0, 0, 0), (1, HEADS, BODY_LEN, HEAD_DIM),
                                          (1, 1, 1, 1)).get_output(0))
            hand = network.add_slice(item, (0, 0, BODY_LEN, 0), (1, HEADS, 2 * HAND_LEN, HEAD_DIM),
                                     (1, 1, 1, 1)).get_output(0)
            hands.append(reshape(hand, (HEADS, 2, HAND_LEN, HEAD_DIM), after=(1, 0, 2, 3)))
        body_context = attend(*body, name + ".body")
        hand_context = attend(*hands, name + ".hands")
        hand_context = reshape(hand_context, (1, HEADS, 2 * HAND_LEN, HEAD_DIM), before=(1, 0, 2, 3))
        together = network.add_concatenation([body_context, hand_context])
        together.axis = 2
        return together.get_output(0)

    x = tokens
    for i in range(BLOCKS):
        block = f"blocks.{i}"
        qkv = linear(norm(x, block + ".norm1"), block + ".attn.qkv", masked_bias=True)
        qkv = reshape(qkv, (0, 0, 3, HEADS, HEAD_DIM))
        q, k, v = [
            reshape(network.add_gather(qkv, index, 2).get_output(0),
                    (0, 0, HEADS, HEAD_DIM), after=(0, 2, 1, 3))
            for index in indices
        ]
        q = mul(apply_rope(q), attention_scale)
        k = apply_rope(k)
        context = reshape(isolated_attention(q, k, v, block + ".attention"),
                          (0, 0, WIDTH), before=(0, 2, 1, 3))
        context = linear(context, block + ".attn.proj")
        gamma = constant(weights[block + ".ls1.gamma"].to(torch_dtype).reshape(1, 1, -1))
        x = add(x, mul(context, gamma))

        y = norm(x, block + ".norm2")
        gate = linear(y, block + ".mlp.w1")
        up = linear(y, block + ".mlp.w2")
        sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        y = linear(mul(mul(gate, sigmoid), up), block + ".mlp.w3")
        gamma = constant(weights[block + ".ls2.gamma"].to(torch_dtype).reshape(1, 1, -1))
        x = add(x, mul(y, gamma))

    result = norm(x, "norm")
    result.name = "encoded"
    network.mark_output(result)
    print("Building FP16 TensorRT encoder", flush=True)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    spec = metadata(trt, checkpoint_hash, plan_digest(memoryview(plan)))
    sidecar = metadata_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            partial = Path(stream.name)
            temporary.append(partial)
            data = memoryview(plan)
            chunk_size = 64 * 2**20
            for offset in range(0, len(data), chunk_size):
                stream.write(data[offset:offset + chunk_size])
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            partial_metadata = Path(stream.name)
            temporary.append(partial_metadata)
            json.dump(spec, stream, indent=2)
            stream.write("\n")
        partial.replace(output)
        partial_metadata.replace(sidecar)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    print(f"Wrote {output.stat().st_size / 2**30:.2f} GiB to {output} and metadata to {sidecar}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workspace-mib", type=int, default=768)
    parser.add_argument("--optimization-level", type=int, default=2)
    args = parser.parse_args()
    if args.checkpoint.resolve() in (args.output.resolve(), metadata_path(args.output).resolve()):
        parser.error("output must not overwrite the checkpoint")
    build(args.checkpoint, args.output, args.workspace_mib, args.optimization_level)


if __name__ == "__main__":
    main()

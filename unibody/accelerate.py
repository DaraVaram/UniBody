"""Optional TensorRT encoder for the released single-person UniBody checkpoint."""
import hashlib
import json
import mmap
from pathlib import Path
from threading import Lock

import torch
from torch import nn
from torch.nn import functional as F


WIDTH, HEADS, HEAD_DIM, PREFIX, BLOCKS = 1280, 20, 64, 5, 32
BODY_SIZE, HAND_SIZE, PATCH_SIZE = 448, 160, 16
BODY_LEN = (BODY_SIZE // PATCH_SIZE)**2 + PREFIX
HAND_LEN = (HAND_SIZE // PATCH_SIZE)**2 + PREFIX
PACKED_LEN = BODY_LEN + 2 * HAND_LEN
TOKEN_SHAPE = (1, PACKED_LEN, WIDTH)
ROPE_SHAPE = (1, 1, PACKED_LEN, HEAD_DIM)


def tensorrt():
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError("Install TensorRT 10.16 to build or use the optional encoder") from exc
    if trt.__version__.split(".")[:2] != ["10", "16"]:
        raise RuntimeError(f"TensorRT 10.16 is required, found {trt.__version__}")
    return trt


def checkpoint_config(cfg):
    expected = {
        "mode": "fovea_joint", "backbone_name": "dinov3_vith16plus",
        "r_body": BODY_SIZE, "r_hand": HAND_SIZE, "enc_isolated": True, "rope_mode": "global",
    }
    if any(cfg.get(name) != value for name, value in expected.items()):
        raise ValueError("TensorRT requires the released 448/160 isolated UniBody DINOv3 H+ checkpoint")
    if any(cfg.get(name) for name in ("tome_r", "k_body", "skip_blocks")):
        raise ValueError("TensorRT requires all encoder blocks and dense patch grids")


def checkpoint_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 2**20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def plan_digest(data):
    return hashlib.sha256(data).hexdigest()


def metadata_path(plan):
    plan = Path(plan)
    return plan.with_suffix(plan.suffix + ".json")


def metadata(trt, checkpoint_hash, plan_hash):
    return {
        "format": 1,
        "checkpoint_sha256": checkpoint_hash,
        "plan_sha256": plan_hash,
        "tensorrt": trt.__version__,
        "precision": "fp16",
        "layout": [BODY_LEN, HAND_LEN, HAND_LEN],
    }


class TensorRTEncoder:
    """Run the three crop sequences in one context on one CUDA stream."""

    def __init__(self, path, checkpoint, device):
        trt = tensorrt()
        self.device = torch.device(device)
        self.lock = Lock()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        sidecar = metadata_path(path)
        try:
            spec = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read TensorRT plan metadata at {sidecar}; rebuild the plan") from exc

        with Path(checkpoint).open("rb") as file:
            checkpoint_hash = checkpoint_digest(file)
        with torch.cuda.device(self.device):
            self.stream = torch.cuda.current_stream(self.device)
            # Deserialize from a mapping to avoid allocating a second copy of the plan.
            with Path(path).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if spec != metadata(trt, checkpoint_hash, plan_digest(data)):
                    raise ValueError("TensorRT plan, metadata, checkpoint or runtime mismatch; rebuild the plan")
                self.engine = self.runtime.deserialize_cuda_engine(data)
            if self.engine is None:
                raise RuntimeError(f"Could not deserialize {path}; build the plan on this GPU")
            inputs = {
                "tokens": (trt.float16, TOKEN_SHAPE),
                "sin": (trt.float32, ROPE_SHAPE),
                "cos": (trt.float32, ROPE_SHAPE),
            }
            if (self.engine.num_optimization_profiles != 1
                    or {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
                    != {*inputs, "encoded"}
                    or self.engine.get_tensor_dtype("encoded") != trt.float16
                    or self.engine.get_tensor_mode("encoded") != trt.TensorIOMode.OUTPUT):
                raise ValueError("Unexpected TensorRT encoder bindings; rebuild the plan")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Could not create the TensorRT execution context")
            for name, (dtype, shape) in inputs.items():
                if (self.engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT
                        or self.engine.get_tensor_dtype(name) != dtype
                        or any(tuple(dims) != shape for dims in self.engine.get_tensor_profile_shape(name, 0))
                        or not self.context.set_input_shape(name, shape)):
                    raise ValueError(f"Unexpected TensorRT encoder input {name}; rebuild the plan")
            if tuple(self.context.get_tensor_shape("encoded")) != TOKEN_SHAPE:
                raise ValueError("Unexpected TensorRT encoder output shape; rebuild the plan")

    @staticmethod
    def pad_rope(rope):
        sin, cos = rope
        return (F.pad(sin.float(), (0, 0, PREFIX, 0)),
                F.pad(cos.float(), (0, 0, PREFIX, 0), value=1))

    def encode_pair(self, body, body_rope, hands, hand_rope):
        if tuple(body.shape) != (1, BODY_LEN, WIDTH) or tuple(hands.shape) != (2, HAND_LEN, WIDTH):
            raise ValueError("TensorRT encoder requires a single person with 448/160 crops")
        stream = torch.cuda.current_stream(body.device)
        if stream != self.stream:
            raise RuntimeError("Run the TensorRT encoder on the CUDA stream that created it")

        tokens = torch.cat((body, hands.reshape(1, 2 * HAND_LEN, WIDTH)), dim=1).half().contiguous()
        rope = tuple(torch.cat((b, h.reshape(1, 1, 2 * HAND_LEN, HEAD_DIM)), dim=2).contiguous()
                     for b, h in zip(self.pad_rope(body_rope), self.pad_rope(hand_rope)))
        encoded = torch.empty_like(tokens)
        with self.lock:
            for name, tensor in zip(("tokens", "sin", "cos", "encoded"), (tokens, *rope, encoded)):
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"Could not bind TensorRT tensor {name}")
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT encoder execution failed")
        encoded = encoded.to(body.dtype)
        return (encoded[:, PREFIX:BODY_LEN],
                encoded[:, BODY_LEN:].reshape(2, HAND_LEN, WIDTH)[:, PREFIX:])


def use_tensorrt_encoder(model, path, checkpoint):
    """Install the verified encoder before releasing the PyTorch encoder blocks."""
    cfg = model.cfg
    checkpoint_config(vars(cfg))
    if (not str(model.dev).startswith("cuda") or not model.fovea.enc_pair_hands
            or (model.r_body, model.r_hand) != (BODY_SIZE, HAND_SIZE)):
        raise ValueError("TensorRT requires CUDA and paired 448/160 crops")
    backbone = model.model.backbone.encoder
    if len(backbone.blocks) != BLOCKS or backbone.n_storage_tokens + 1 != PREFIX:
        raise ValueError("Unexpected UniBody DINOv3 H+ encoder layout")
    encoder = TensorRTEncoder(path, checkpoint, model.dev)
    backbone.blocks = nn.ModuleList()
    model.fovea._trt_encoder = encoder
    torch.cuda.empty_cache()

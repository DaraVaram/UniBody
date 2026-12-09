"""Load Fast SAM 3D Body and run its body branch on pre-cropped 3DPW samples.

- `load_model`: the released SAM 3D Body (DINOv3 ViT-H+/16 backbone in bf16, decoders/heads in fp32) with the
  Fast 3DB inference flags from `unibody/__init__.py`.
- `BackboneCtl`: replaces the DINOv3 forward with an identical re-implementation that can also (a) capture the
  residual stream entering chosen blocks (for gradients), (b) compute attention scores at a block, and
  (c) drop patch tokens before a block (token pruning; dropped tokens keep their features from that point).
- `make_batch` / `forward_body`: body-only inference (backbone -> body decoder -> MHR head with FK), which gives
  exactly the body joints of the full Fast 3DB pipeline (the hand decoder only changes hand pose and wrist twist).
"""
import contextlib
import io
from typing import Callable, Dict, Optional

import torch

import unibody  # noqa: F401  (sets env + sys.path)
from unibody import CKPT

QUIET_MODULES = [
    "sam_3d_body.models.meta_arch.sam3d_body",
    "sam_3d_body.models.decoders.promptable_decoder",
    "sam_3d_body.models.heads.mhr_head",
    "sam_3d_body.models.heads.camera_head",
    "sam_3d_body.models.backbones.dinov3",
    "sam_3d_body.models.backbones.vit",
    "sam_3d_body.build_models",
    "sam_3d_body.sam_3d_body_estimator",
    "sam_3d_body.models.modules.camera_embed",
]


def _noop(*args, **kwargs):
    return None


def silence_prints():
    """The upstream code prints timing lines on every call; shadow `print` in those modules."""
    import importlib

    for name in QUIET_MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        mod.print = _noop


def cpu_shim():
    """Upstream code calls .cuda() / torch.cuda.synchronize() unconditionally. For CPU smoke tests only."""
    if torch.cuda.is_available():
        return
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.cuda.synchronize = lambda *a, **k: None


def encoder_of(model):
    """The module that holds the encoder's blocks: backbone.encoder for the DINOv3 checkpoint, the backbone itself
    for the ViT-H checkpoint (upstream's ViT class has no wrapper)."""
    return model.backbone.encoder if hasattr(model.backbone, "encoder") else model.backbone


def is_abs_vit(model) -> bool:
    """The ViT-H checkpoint: absolute position embedding, 4:3 crops (the middle 3/4 of the square crop's width)."""
    return not hasattr(model.backbone, "encoder")


def _vit_attention_shim():
    """Upstream's ViT blocks call flash_attn_func of the flash_attn package, which the job image does not have.
    The same operation through PyTorch's scaled_dot_product_attention (flash_attn's layout: [B, N, heads, dim])."""
    import torch.nn.functional as F
    with contextlib.redirect_stdout(io.StringIO()):
        import sam_3d_body.models.backbones.vit as V

    if hasattr(V, "flash_attn_func"):
        return

    def flash_attn_func(q, k, v, dropout_p=0.0, causal=False):
        assert not causal and not dropout_p
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return o.transpose(1, 2)

    V.flash_attn_func = flash_attn_func


def load_model(device: str = "cuda"):
    from sam_3d_body.build_models import load_sam_3d_body

    if device == "cpu":
        cpu_shim()
    if unibody.BASE != "dinov3":
        _vit_attention_shim()
    # upstream prints while it builds; a buffer, not None: torch.hub writes to sys.stdout when it downloads
    # the DINOv3 code on a machine that has no cached copy
    with contextlib.redirect_stdout(io.StringIO()):
        model, cfg = load_sam_3d_body(
            f"{CKPT}/model.ckpt", device=device, mhr_path=f"{CKPT}/assets/mhr_model.pt"
        )
    silence_prints()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # hooks into the DINOv3 forward (block skipping, token pruning / merging); the ViT-H checkpoint is run as it is
    model.backbone_ctl = BackboneCtl(model.backbone) if not is_abs_vit(model) else None
    return model, cfg


# ----------------------------------------------------------------------------------------------------------------
# Backbone control (capture / attention scores / token pruning)
# ----------------------------------------------------------------------------------------------------------------
class BackboneCtl:
    """Re-implements Dinov3Backbone._forward_impl:
    encoder.get_intermediate_layers(x, n=1, reshape=True, norm=True)[-1], with optional hooks."""

    def __init__(self, backbone):
        self.backbone = backbone
        self.enc = backbone.encoder
        self.P = 1 + self.enc.n_storage_tokens  # cls + storage(register) tokens
        self.reset()
        backbone._forward_impl = self.forward

    def reset(self):
        self.capture = set()  # block indices whose *input* residual stream is kept (for autograd.grad)
        self.captured: Dict[int, torch.Tensor] = {}
        self.attn_layers = set()  # blocks at which attention scores are computed from the block input
        self.attn_scores: Dict[int, Dict[str, torch.Tensor]] = {}
        self.prune_layer: Optional[int] = None  # drop tokens right before this block
        # keep_fn(ctl, x, layer, rope) -> LongTensor [B, K] of kept patch indices (0..HW-1)
        self.keep_fn: Optional[Callable] = None
        self.last_keep: Optional[torch.Tensor] = None
        self.token_perturb: Optional[Callable] = None  # fn(layer, x) -> x, applied to block inputs
        self.skip_blocks: set = set()  # blocks removed entirely (depth-pruning baseline)

    @torch.no_grad()
    def attention_scores(self, blk, x, rope):
        """Attention of block `blk` on input x (B, N, C): CLS->patch attention and mean attention received by
        each patch (both averaged over heads). Returns dict of [B, HW]."""
        P = self.P
        attn = blk.attn
        h = blk.norm1(x)
        qkv = attn.qkv(h)
        B, N, _ = qkv.shape
        C = attn.qkv.in_features
        nh = attn.num_heads
        qkv = qkv.reshape(B, N, 3, nh, C // nh)
        q, k, _ = torch.unbind(qkv, 2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        if rope is not None:
            q, k = attn.apply_rope(q, k, rope)
        out_cls, out_recv = [], []
        for b in range(B):  # per sample to bound memory (20 heads x 1029^2)
            a = (q[b].float() @ k[b].float().transpose(-1, -2)) * (C // nh) ** -0.5
            a = a.softmax(-1)  # [nh, N, N]
            out_cls.append(a[:, 0, P:].mean(0))
            out_recv.append(a[:, :, P:].mean(1).mean(0))
        return {"cls": torch.stack(out_cls), "recv": torch.stack(out_recv)}

    def forward(self, x):
        enc = self.enc
        P = self.P
        x, (H, W) = enc.prepare_tokens_with_masks(x)
        rope = enc.rope_embed(H=H, W=W) if enc.rope_embed is not None else None
        keep = None
        frozen = None
        self.last_keep = None
        for i, blk in enumerate(enc.blocks):
            if i in self.skip_blocks:
                continue
            if self.token_perturb is not None:
                x = self.token_perturb(i, x)
            if self.prune_layer is not None and i == self.prune_layer and self.keep_fn is not None:
                keep = self.keep_fn(self, x, i, rope)  # [B, K]
                self.last_keep = keep
                frozen = x
                idx = keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                x = torch.cat([x[:, :P], torch.gather(x[:, P:], 1, idx)], dim=1)
                if rope is not None:
                    sin, cos = rope
                    rope = (sin[keep].unsqueeze(1), cos[keep].unsqueeze(1))  # [B, 1, K, D]
            if i in self.capture:
                self.captured[i] = x
            if i in self.attn_layers:
                self.attn_scores[i] = self.attention_scores(blk, x, rope)
            x = blk(x, rope)
        if keep is not None:
            idx = keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            patch = frozen[:, P:].scatter(1, idx, x[:, P:])
            x = torch.cat([x[:, :P], patch], dim=1)
        if enc.untie_cls_and_patch_norms:
            x = torch.cat([enc.cls_norm(x[:, :P]), enc.norm(x[:, P:])], dim=1)
        else:
            x = enc.norm(x)
        out = x[:, P:]
        B = out.shape[0]
        return out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()


# ----------------------------------------------------------------------------------------------------------------
# Batches and the body forward
# ----------------------------------------------------------------------------------------------------------------
BATCH_KEYS = ["img_size", "ori_img_size", "bbox_center", "bbox_scale", "bbox", "affine_trans"]


def make_batch(crops: Dict[str, torch.Tensor], idx, device) -> Dict[str, torch.Tensor]:
    """crops: dict from data/prepared/*.pt (img uint8 [N,3,512,512], per-sample fields, cam_int [N,3,3]).
    Returns the batch layout of `prepare_batch` with batch_size=B, num_person=1."""
    idx = torch.as_tensor(idx, dtype=torch.long)
    img = crops["img"][idx].to(device).float() / 255.0
    B, _, H, W = img.shape
    batch = {"img": img[:, None]}
    for k in BATCH_KEYS:
        batch[k] = crops[k][idx].to(device).float()[:, None]
    batch["mask"] = torch.zeros(B, 1, 1, H, W, device=device)
    batch["mask_score"] = torch.zeros(B, 1, device=device)
    batch["person_valid"] = torch.ones(B, 1, device=device)
    batch["cam_int"] = crops["cam_int"][idx].to(device).float()
    return batch


def forward_body(model, batch) -> Dict[str, torch.Tensor]:
    """Body branch: backbone -> body decoder (interm. preds at layers 0,1,2 + final) -> MHR head (FK + LBS).
    Returns the final `mhr` dict: pred_keypoints_3d [B,70,3] (m, camera axes), pred_vertices [B,18439,3],
    pred_pose_raw [B,266], shape, scale, hand, global_rot, body_pose, pred_cam_t, focal_length, ..."""
    model._initialize_batch(batch)
    out = model.forward_step(batch, decoder_type="body")
    return out["mhr"]


def theta_vector(mhr: Dict[str, torch.Tensor]) -> torch.Tensor:
    """The regressed parameter vector theta that feeds forward kinematics: global rotation (6D) + body pose
    (260 continuous) + shape (45) + skeleton scale (28) + hand pose (108). Face is zeroed by the head."""
    return torch.cat([mhr["pred_pose_raw"], mhr["shape"], mhr["scale"], mhr["hand"]], dim=1)


THETA_SLICES = {
    "global_rot": slice(0, 6),
    "body_pose": slice(6, 266),
    "shape": slice(266, 311),
    "scale": slice(311, 339),
    "hand_pose": slice(339, 447),
}

"""Track B: cheaper hand paths inside the full Fast SAM 3D Body pipeline.

The full Fast 3DB pipeline (SAM3DBodyEstimator.process_one_image -> SAM3DBody.run_inference, merged path) runs the
backbone once on [body crop x n, left-hand crop (mirrored image) x n, right-hand crop x n] (512 px each), the body
decoder on the body crops and the hand decoder on the hand crops, then fuses the hand estimates into the body (wrist
IK, hand pose / scale / shape, validity checks) and runs MHR once more.

`install(model, HandPath(...))` replaces `model.forward_step_merged` (the only call that sees the crops) so that the
hand decoder's image features come from somewhere cheaper. Everything downstream (hand decoder, fusion, final MHR)
is the upstream code:
  crop      teacher path re-implemented (must match the original bit for bit; checked by the scripts)
  lowres r  hand crops resized to r px: (r/16)^2 backbone tokens per hand instead of 1024
  roi g     no hand crops at all: RoIAlign of the body crop's final feature map over each hand crop's region,
            g x g output, mirrored for the left hand, optionally through a learned adapter
Hand-decoder inputs that depend on the crop geometry (bbox, affine, CLIFF condition, camera rays) are those of the
original 512-px hand crops in every mode, so the decoder sees the same geometry; the ray map is resampled to the
feature grid.
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

# MHR70 hand keypoints: wrist first, then the 20 finger keypoints (same order for both hands)
RHAND = [41] + list(range(21, 41))
LHAND = [62] + list(range(42, 62))
TIPS_R = [21, 25, 29, 33, 37]  # finger tips (FreiHAND order: tip is the 4th of each finger: 24->21 ...)


@dataclass
class HandPath:
    mode: str = "crop"  # crop | lowres | roi
    r: int = 512  # lowres: hand crop side (multiple of 16)
    g: int = 32  # roi: output grid
    adapter: Optional[nn.Module] = None  # roi (or lowres): maps hand features -> hand-decoder input features
    hand_backbone: Optional[nn.Module] = None  # lowres: separate (e.g. LoRA'd) backbone for the hand crops
    skip_small: float = 0.0  # >0: skip hand crops whose box side is <= this (the fusion rejects them: exact)
    stats: Optional[dict] = None  # counts of skipped / run hand crops
    roi_mid: int = 0  # roi: also RoIAlign the (normalised) input of this backbone block, fed to the adapter


def _no_mask(model, n, h, w, like):
    return model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(n, -1, h, w).to(like)


def _mask_prompt(model, batch, idx, emb):
    """Upstream mask prompt for persons `idx`. Without masks (this pipeline) it is the learned no-mask embedding;
    with masks (e.g. the compiled pipeline's warm-up) the upstream embedding when the mask matches the grid."""
    ms = model._flatten_person(batch["mask_score"])[idx]
    nm = _no_mask(model, emb.shape[0], emb.shape[2], emb.shape[3], emb)
    if not (ms > 0).any():
        return nm
    me, _ = model.prompt_encoder.get_mask_embeddings(model._flatten_person(batch["mask"])[idx], emb.shape[0],
                                                     emb.shape[2:])
    if me.shape[-2:] != emb.shape[-2:]:  # mask resolution does not match a reduced grid: ignore the mask
        return nm
    ms = ms.view(-1, 1, 1, 1)
    return torch.where(ms > 0, ms * me.to(emb), nm)


def default_owners(body_idx, hand_idx):
    """Pipeline layout (one image, n persons): hands are [left (mirrored crop) x n, right x n]
    (upstream _merge_hand_batches); hand k belongs to body k % n."""
    n = len(body_idx)
    owner = [body_idx[k % n] for k in range(len(hand_idx))] if n else [None] * len(hand_idx)
    left = [k < len(hand_idx) // 2 for k in range(len(hand_idx))]
    return owner, left


def roi_boxes(batch, model, body_idx, hand_idx, hand_owner, hand_left):
    """Region of each hand crop in its body crop's pixels, as roi_align boxes [K, 5] (index into the body
    embeddings, x1, y1, x2, y2). All crops are axis-aligned scalings: crop = A[:, :2] @ img + A[:, 2]; a left-hand
    crop was cut from the mirrored image (x -> W - 1 - x)."""
    A = model._flatten_person(batch["affine_trans"]).float()  # [P, 2, 3]
    S = model._flatten_person(batch["img_size"]).float()  # [P, 2] (w, h) of the crop
    W = model._flatten_person(batch["ori_img_size"]).float()[:, 0]  # [P]
    dev = A.device
    hid = torch.as_tensor(list(hand_idx), device=dev)
    own = torch.as_tensor(list(hand_owner), device=dev)
    pos = torch.as_tensor([list(body_idx).index(o) for o in hand_owner], device=dev, dtype=torch.float32)
    left = torch.as_tensor(list(hand_left), device=dev, dtype=torch.bool)
    Ah, Sh, Ab, Wl = A[hid], S[hid], A[own], W[hid]
    x0 = (0 - Ah[:, 0, 2]) / Ah[:, 0, 0]  # hand crop region in (possibly mirrored) image coordinates
    x1 = (Sh[:, 0] - Ah[:, 0, 2]) / Ah[:, 0, 0]
    y0 = (0 - Ah[:, 1, 2]) / Ah[:, 1, 1]
    y1 = (Sh[:, 1] - Ah[:, 1, 2]) / Ah[:, 1, 1]
    x0, x1 = torch.where(left, Wl - 1 - x1, x0), torch.where(left, Wl - 1 - x0, x1)
    boxes = torch.stack([pos, Ab[:, 0, 0] * x0 + Ab[:, 0, 2], Ab[:, 1, 1] * y0 + Ab[:, 1, 2],
                         Ab[:, 0, 0] * x1 + Ab[:, 0, 2], Ab[:, 1, 1] * y1 + Ab[:, 1, 2]], 1)
    return boxes, left


class RoIAdapter(nn.Module):
    """Residual adapter on RoI features (identity at init): per-side embedding + LN + 1x1 down + 2 x (dw3x3 + 1x1)
    + 1x1 up (zero-init)."""

    def __init__(self, dim=1280, hidden=384, depth=2, extra=0):
        super().__init__()
        self.side = nn.Parameter(torch.zeros(2, dim, 1, 1))
        self.norm = nn.GroupNorm(1, dim + extra)
        self.down = nn.Conv2d(dim + extra, hidden, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                                                   nn.GELU(), nn.Conv2d(hidden, hidden, 1), nn.GELU())
                                     for _ in range(depth)])
        self.up = nn.Conv2d(hidden, dim, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, left, extra=None):
        x = x + self.side[left.long()]
        h = self.down(self.norm(x if extra is None else torch.cat([x, extra], 1)))
        for b in self.blocks:
            h = h + b(h)
        return x + self.up(h)


def _scatter_hands(ph, sub, n, batch, pb):
    """Hand-decoder outputs for all n hand crops from those of the crops in `sub`; skipped crops get placeholders
    (identity rotations, zeros). The fusion discards them through its box-size check, so values are irrelevant."""
    keys = {"hand": (108,), "scale": (28,), "shape": (45,), "pred_keypoints_2d_cropped": (70, 2),
            "pred_keypoints_2d": (70, 2), "pred_keypoints_3d": (70, 3)}
    ref = pb["hand"] if pb is not None else None
    dev = ref.device if ref is not None else batch["img"].device
    out = {}
    idx = torch.as_tensor(sub, device=dev, dtype=torch.long)
    for k, shp in keys.items():
        t = torch.zeros((n,) + shp, device=dev)
        if ph is not None and k in ph:
            t = torch.zeros((n,) + tuple(ph[k].shape[1:]), device=dev, dtype=ph[k].dtype)
            t[idx] = ph[k]
        out[k] = t
    J = ph["joint_global_rots"].shape[1] if ph is not None else 127
    R = torch.eye(3, device=dev).expand(n, J, 3, 3).clone()
    if ph is not None:
        R[idx] = ph["joint_global_rots"].to(R.dtype)
    out["joint_global_rots"] = R
    return out


def merged_forward(model, batch, body_idx, hand_idx, hp: HandPath, hand_owner=None, hand_left=None,
                   run_body_decoder=True):
    """Drop-in for SAM3DBody.forward_step_merged / forward_pose_branch (DINOv3 backbone, no mask prompts).
    hand_owner / hand_left: flattened body index and side of each hand crop (default: pipeline layout).
    run_body_decoder=False skips the body decoder (training the hand path)."""
    m = model
    if hand_owner is None:
        hand_owner, hand_left = default_owners(list(body_idx), list(hand_idx))
    if hp.skip_small > 0 and len(hand_idx):  # the fusion requires both box sides > 64 px; others are discarded
        bs = m._flatten_person(batch["bbox_scale"])[list(hand_idx)]
        keep = (bs > hp.skip_small).all(dim=1).tolist()
        if hp.stats is not None:
            hp.stats["hands_skipped"] = hp.stats.get("hands_skipped", 0) + keep.count(False)
            hp.stats["hands_run"] = hp.stats.get("hands_run", 0) + keep.count(True)
        if not all(keep):
            sub = [k for k, kk in enumerate(keep) if kk]
            hp2 = HandPath(hp.mode, hp.r, hp.g, hp.adapter, hp.hand_backbone, 0.0, None, hp.roi_mid)
            out = merged_forward(m, batch, body_idx, [hand_idx[k] for k in sub], hp2, [hand_owner[k] for k in sub],
                                 [hand_left[k] for k in sub], run_body_decoder)
            out["mhr_hand"] = _scatter_hands(out["mhr_hand"], sub, len(hand_idx), batch, out["mhr"])
            m.body_batch_idx, m.hand_batch_idx = list(body_idx), list(hand_idx)
            return out
    m.body_batch_idx, m.hand_batch_idx = list(body_idx), list(hand_idx)
    nb, nh = len(body_idx), len(hand_idx)
    imgs = m._flatten_person(batch["img"])
    x = m.data_preprocess(imgs, crop_width=False)
    ray = m._flatten_person(m.get_ray_condition(batch))  # [P, 2, H, W] at the crop resolution (512)
    if nb:
        batch["ray_cond"] = ray[body_idx].clone()
    dt = m.backbone_dtype
    emb_b = emb_h = None
    if hp.mode == "crop":  # one backbone call on the selected crops (= all crops, in order, for the teacher)
        sel = list(body_idx) + list(hand_idx)
        xs = x if sel == list(range(x.shape[0])) else x[sel]
        emb = m.backbone(xs.type(dt), extra_embed=None)
        emb = emb.type(x.dtype)
        emb_b = emb[:nb] if nb else None
        emb_h = emb[nb:] if nh else None
        if nh:
            batch["ray_cond_hand"] = ray[hand_idx].clone()
    else:
        mid = None
        if nb:
            ctl = getattr(m, "backbone_ctl", None)
            if hp.mode == "roi" and hp.roi_mid and nh:
                ctl.capture = ctl.capture | {hp.roi_mid}
            emb_b = m.backbone(x[body_idx].type(dt), extra_embed=None).type(x.dtype)
            if hp.mode == "roi" and hp.roi_mid and nh:
                t = ctl.captured.pop(hp.roi_mid)[:, ctl.P:]
                ctl.capture = ctl.capture - {hp.roi_mid}
                assert t.shape[1] == emb_b.shape[2] * emb_b.shape[3], "roi_mid needs unpruned tokens at that block"
                t = ctl.enc.norm(t).type(x.dtype)
                mid = t.transpose(1, 2).reshape(emb_b.shape)
        if nh and hp.mode == "lowres":
            xh = x[hand_idx]
            if hp.r != xh.shape[-1]:
                xh = F.interpolate(xh, size=(hp.r, hp.r), mode="bilinear", align_corners=False, antialias=True)
            bb = hp.hand_backbone if hp.hand_backbone is not None else m.backbone
            emb_h = bb(xh.type(dt), extra_embed=None).type(x.dtype)
            rh = ray[hand_idx]
            batch["ray_cond_hand"] = (F.interpolate(rh, size=(hp.r, hp.r), mode="bilinear", align_corners=False,
                                                    antialias=True) if hp.r != rh.shape[-1] else rh.clone())
            if hp.adapter is not None:
                emb_h = hp.adapter(emb_h, torch.as_tensor(list(hand_left), device=x.device))
        elif nh and hp.mode == "roi":
            assert nb > 0, "roi mode needs the body crops of the same persons"
            boxes, left = roi_boxes(batch, m, body_idx, hand_idx, hand_owner, hand_left)
            stride = imgs.shape[-1] / emb_b.shape[-1]
            emb_h = roi_align(emb_b.float(), boxes.float(), output_size=(hp.g, hp.g), spatial_scale=1.0 / stride,
                              sampling_ratio=2, aligned=True)
            emb_h = torch.where(left[:, None, None, None], emb_h.flip(-1), emb_h).type(x.dtype)
            ext = None
            if mid is not None:
                ext = roi_align(mid.float(), boxes.float(), output_size=(hp.g, hp.g), spatial_scale=1.0 / stride,
                                sampling_ratio=2, aligned=True)
                ext = torch.where(left[:, None, None, None], ext.flip(-1), ext).type(x.dtype)
            if hp.adapter is not None:
                emb_h = hp.adapter(emb_h, left, ext)
            side = int(round(hp.g * stride))
            rh = ray[hand_idx]
            batch["ray_cond_hand"] = (F.interpolate(rh, size=(side, side), mode="bilinear", align_corners=False,
                                                    antialias=True) if side != rh.shape[-1] else rh.clone())
        elif nh:
            raise ValueError(hp.mode)
    if emb_b is not None:
        emb_b = emb_b + _mask_prompt(m, batch, body_idx, emb_b)
    if emb_h is not None:
        emb_h = emb_h + _mask_prompt(m, batch, hand_idx, emb_h)
    cond = m._get_decoder_condition(batch)
    P = imgs.shape[0]
    kp = torch.zeros((P, 1, 3), device=imgs.device, dtype=imgs.dtype)
    kp[:, :, -1] = -2
    pose_b = pose_h = tok_b = tok_h = None
    if nb and nh and not run_body_decoder:
        tok_h, pose_h = m.forward_decoder_hand(emb_h, init_estimate=None, keypoints=kp[hand_idx], prev_estimate=None,
                                               condition_info=cond[hand_idx], batch=batch)
    elif nb and nh:
        tok_b, pose_b, tok_h, pose_h = m._forward_decoders_combined(
            emb_b, kp[body_idx], cond[body_idx], emb_h, kp[hand_idx], cond[hand_idx], batch)
    elif nb:
        tok_b, pose_b = m.forward_decoder(emb_b, init_estimate=None, keypoints=kp[body_idx], prev_estimate=None,
                                          condition_info=cond[body_idx], batch=batch)
    elif nh:
        tok_h, pose_h = m.forward_decoder_hand(emb_h, init_estimate=None, keypoints=kp[hand_idx], prev_estimate=None,
                                               condition_info=cond[hand_idx], batch=batch)
    if isinstance(pose_b, list):
        pose_b = pose_b[-1]
    if isinstance(pose_h, list):
        pose_h = pose_h[-1]
    out = {"mhr": pose_b, "mhr_hand": pose_h, "condition_info": cond,
           "image_embeddings": emb_b if emb_b is not None else emb_h}
    if m.cfg.MODEL.DECODER.get("DO_HAND_DETECT_TOKENS", False):
        if pose_b is not None:
            out["mhr"]["hand_box"] = m.bbox_embed(tok_b).sigmoid()
            out["mhr"]["hand_logits"] = m.hand_cls_embed(tok_b)
        if pose_h is not None:
            out["mhr_hand"]["hand_box"] = m.bbox_embed(tok_h).sigmoid()
            out["mhr_hand"]["hand_logits"] = m.hand_cls_embed(tok_h)
    return out


def install(model, hp: Optional[HandPath]):
    """hp=None restores the original method."""
    if hp is None:
        if "forward_step_merged" in model.__dict__:
            del model.__dict__["forward_step_merged"]
        return
    model.forward_step_merged = lambda batch, body_batch_idx, hand_batch_idx: merged_forward(
        model, batch, body_batch_idx, hand_batch_idx, hp)


def backbone_tokens(mode, r=512, n_hands=2):
    """Patch tokens through the backbone per person (body crop 512 -> 1024 tokens)."""
    if mode == "body":
        return 1024
    if mode == "roi":
        return 1024
    return 1024 + n_hands * (r // 16) ** 2


def hand_metrics(kp_s, kp_t):
    """kp_* [B, 70, 3] in mm (any common origin). Per-sample wrist-relative MPJPE and PA-MPJPE over the 21 keypoints
    of each hand, averaged over both hands, plus per-hand values."""
    from unibody.metrics import joint_err, procrustes_align  # not in this release

    out = {}
    for name, ids in (("r", RHAND), ("l", LHAND)):
        s, t = kp_s[:, ids], kp_t[:, ids]
        rel = joint_err(s - s[:, :1], t - t[:, :1]).mean(1)
        pa = joint_err(procrustes_align(s, t), t).mean(1)
        out[f"hand_rel_{name}"], out[f"hand_pa_{name}"] = rel, pa
    out["hand_rel"] = 0.5 * (out["hand_rel_r"] + out["hand_rel_l"])
    out["hand_pa"] = 0.5 * (out["hand_pa_r"] + out["hand_pa_l"])
    return out


def rot_err_deg(Ra, Rb):
    """Geodesic angle (deg) between rotation matrices [..., 3, 3]."""
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


# ------------------------------------------------------------------------------------------- students (Track B)
class LoRA(nn.Module):
    """y = base(x) + s * B A x (B zero-init); `on` toggles the low-rank branch (teacher vs student in one model)."""

    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = alpha / r
        self.on = True

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not self.on:
            return y
        return y + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(y.dtype)


def add_lora(model, prefixes, r=8):
    """Wrap every nn.Linear under the given module-name prefixes. Returns {name: LoRA}."""
    names, seen = [], set()
    for n, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(n.startswith(p) for p in prefixes) and id(mod) not in seen:
            seen.add(id(mod))
            names.append(n)
    out = {}
    for n in names:
        parent, _, leaf = n.rpartition(".")
        par = model.get_submodule(parent)
        lo = LoRA(getattr(par, leaf), r=r)
        setattr(par, leaf, lo)
        out[n] = lo
    return out


def set_lora(loras, on: bool):
    for lo in loras.values():
        lo.on = on


def build_student(model, ckpt_path, device):
    """Load a trained hand-path student (adapter + hand-decoder LoRA) into `model`.
    Returns (HandPath, loras); toggle with set_lora(loras, on)."""
    ck = torch.load(ckpt_path, map_location=device)
    a = ck["args"]
    adapter = None
    if a.get("adapter", True):
        adapter = RoIAdapter(hidden=a.get("adapter_hidden", 384), depth=a.get("adapter_depth", 2),
                             extra=1280 if a.get("roi_mid", 0) else 0).to(device)
        adapter.load_state_dict(ck["adapter"])
        adapter.eval()
    loras = add_lora(model, a["lora_prefixes"], r=a["lora_rank"]) if a["lora_rank"] > 0 else {}
    for n, lo in loras.items():  # torch.compile'd submodules appear as '<name>._orig_mod.<child>'
        d = ck["lora"][n.replace("._orig_mod", "")]
        lo.A.data.copy_(d["A"])
        lo.B.data.copy_(d["B"])
    hp = HandPath(a["mode"], r=a.get("r", 512), g=a.get("g", 32), adapter=adapter, roi_mid=a.get("roi_mid", 0))
    return hp, loras


def load_lora_file(model, path, trainable=False):
    """Wrap the Linear layers named in a phase1_distill `.lora.pt` with their (frozen) LoRA branches, unmerged
    (exact: merging into bf16 backbone weights would round the small updates away). Returns (checkpoint, {name: LoRA})."""
    ck = torch.load(path, map_location="cpu")
    out = {}
    for n, d in ck["lora"].items():
        parent, _, leaf = n.rpartition(".")
        par = model.get_submodule(parent)
        lo = LoRA(getattr(par, leaf), r=d["A"].shape[0])
        lo.A.data.copy_(d["A"])
        lo.B.data.copy_(d["B"])
        lo.scale = float(d["scale"])
        lo.A.requires_grad_(trainable)
        lo.B.requires_grad_(trainable)
        setattr(par, leaf, lo)
        out[n] = lo
    return ck, out

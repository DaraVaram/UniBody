"""Foveated Single-Pass Whole-Body HMR for Fast SAM 3D Body.

Replaces Fast SAM 3D Body's 3-crop (3x512 = 3072 tokens) + 2-decoder + heuristic IK-fusion pipeline with:
  - One coarse body crop (e.g. 320x320 -> 400 tokens) + two high-res UNMIRRORED hand fovea crops
    (e.g. 192x192 -> 144 tokens each) = 688 tokens total (4.5x fewer tokens than 3072).
  - Exact continuous 2D RoPE in DINOv3 (body-crop frame [-1, +1]^2) so coarse body and fine hand tokens
    co-attend inside ONE ViT forward pass (mode="fovea_joint"), or decoupled ViT encoding for ablation
    (mode="fovea_decoupled"), or coarse body only (mode="body").
  - Exact continuous 2D Fourier positional encoding + exact camera rays + foveated keypoint feature sampling
    into the SINGLE body decoder -> directly predicts fused whole-body MHR (body + both hands + wrists),
    eliminating the hand decoder, heuristic IK fusion, and 2 extra MHR passes.
"""
import math
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import unibody
from unibody.model import encoder_of, is_abs_vit
from unibody.wholebody import LHAND, RHAND, LoRA, add_lora

STUDENT_BACKBONES = {
    "dinov2_vitb14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_reg4_dinov2.lvd142m",
}


def swap_student_backbone(
    model,
    backbone_name: str,
    device: str = "cuda",
    drop_path_rate: float = 0.0,
    load_pretrained: bool = True,
    cast_bf16: bool = False,
):
    """Replace SAM 3D Body's 841M DINOv3-H+ encoder with a smaller pretrained DINOv2 student backbone."""
    if backbone_name == "dinov3_vith16plus":
        return model
    if backbone_name not in STUDENT_BACKBONES:
        raise ValueError(f"Unknown backbone_name={backbone_name}; expected one of {list(STUDENT_BACKBONES)}")
    ext_pkgs = f"{unibody.ROOT}/external/ext_pkgs"
    if ext_pkgs not in sys.path:
        sys.path.append(ext_pkgs)
    import timm

    timm_name = STUDENT_BACKBONES[backbone_name]
    enc = timm.create_model(timm_name, pretrained=False, dynamic_img_size=True, drop_path_rate=drop_path_rate)
    if load_pretrained:
        ckpt_p = f"{unibody.ROOT}/checkpoints/dinov2_student/{timm_name}.pt"
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        enc.load_state_dict(sd, strict=True)
    enc = enc.to(device=device, dtype=(model.backbone_dtype if cast_bf16 else torch.float32))
    model.backbone.encoder = enc
    model.backbone.embed_dim = model.backbone.embed_dims = enc.embed_dim
    model.backbone.patch_size = 14
    model.backbone._is_timm_dinov2 = True
    model.backbone._forward_impl = None  # release BackboneCtl bound method holding old DINOv3-H+ (~1.68 GB VRAM!)
    model.backbone_ctl = None
    return model


def prune_decoder_layers(model, dec_layers: int, first: bool = False):
    """Keep a strided subset of identical PromptableDecoder layers (e.g. 3 -> [0, 2, 5]) for faster decoding, or
    with `first` the first `dec_layers` layers: the output is then the teacher's own intermediate prediction after
    that layer (an early exit; no weight is asked to do anything it was not trained for)."""
    n = len(model.decoder.layers)
    if dec_layers is None or dec_layers <= 0 or dec_layers >= n:
        return model
    if first:
        keep = list(range(dec_layers))
    elif dec_layers == 3 and n == 6:
        keep = [0, 2, 5]
    elif dec_layers == 4 and n == 6:
        keep = [0, 2, 4, 5]
    else:
        keep = sorted({int(round(i * (n - 1) / max(1, dec_layers - 1))) for i in range(dec_layers)})
    model.decoder.layers = nn.ModuleList([model.decoder.layers[i] for i in keep])
    return model

# Right and left hand keypoint indices in MHR70 (21 each: wrist + 20 finger joints)
LHAND_SET = list(LHAND)  # [62, 42..61]
RHAND_SET = list(RHAND)  # [41, 21..40]
# Local wrist Euler angles updated by upstream IK fusion in body_pose [B, 260]
WRIST_EULER_IDX = [41, 43, 42, 31, 33, 32]  # [left_wrist(3), right_wrist(3)]


@dataclass
class FoveaConfig:
    mode: str = "fovea_joint"  # body | fovea_decoupled | fovea_joint
    r_body: int = 320  # body crop resolution (multiple of 16; 320 -> 20x20 = 400 tokens)
    r_hand: int = 192  # hand fovea resolution (multiple of 16; 192 -> 12x12 = 144 tokens/hand)
    rope_mode: str = "global"  # global | scale_decomp (high-freq local hand + low-freq global body RoPE)
    fovea_kp_sample: bool = True  # sample hand keypoints from fovea maps in keypoint_token_update_fn
    replace_overlap: bool = False  # if True, drop coarse body tokens whose centers fall inside hand foveas (joint only)
    hand_adapter_dim: int = 256  # bottleneck dim for zero-init residual adapter on foveal hand tokens (0 = off)
    lora_rank: int = 16  # backbone LoRA rank (0 = frozen backbone)
    lora_start: int = 0  # first ViT block receiving LoRA
    train_decoder: bool = True  # unfreeze body decoder layers + keypoint projections + ray_cond_emb
    train_head: bool = True  # unfreeze body MHR head_pose + head_camera
    interm_layers: Optional[str] = None  # None -> upstream {0,1,2}; e.g. "1" or "0,2" or "none"
    skip_blocks: Optional[str] = None  # optional comma-separated ViT block indices to skip (e.g. "3,7,11,15,19,23,27,30")
    backbone_name: str = "dinov3_vith16plus"  # dinov3_vith16plus | dinov2_vitl14 | dinov2_vitb14
    train_backbone: bool = False  # unfreeze full student backbone (for backbone distillation)
    dec_layers: int = 6  # number of PromptableDecoder layers to keep (6 = full; 3 = fast strided [0,2,5])
    dec_first: bool = False  # keep the first dec_layers layers instead of a strided subset (early exit)
    # Body-only (uniform) models use the same DINOv3 encoder path as foveated ones, so depth
    # pruning and fp32 master weights behave identically in both. False reproduces the earlier body-only checkpoints.
    body_via_joint: bool = False
    # Ablations of the single-pass design (defaults = the method):
    #   enc_isolated: the regions do not attend to each other in the encoder (three small passes, same tokens);
    #   rope_mode "local": every region uses its own [0, 1]^2 grid instead of its position in the body-crop frame.
    enc_isolated: bool = False
    # A hand fovea is left empty where the teacher's hand decoder cannot be used (crop of at most
    # 64 px, or no wrist detection); see unibody.data.hand_eligible. Applied where the crops are cut (build_sample).
    fovea_gate: bool = False
    # The output head mirrors the structure of the teacher's output. The teacher's result holds, per
    # hand, either its hand decoder's estimate or its body decoder's, chosen by its fusion. With hand_fusion the
    # student predicts both estimates from the pose token (the body head, and a second head initialised as a copy of
    # it) and the fusion decision (a gate), so each output imitates one deterministic function.
    hand_fusion: bool = False
    # (Needs hand_fusion.) The hand head predicts each hand's global orientation, as the teacher's
    # hand decoder does, and the wrist angles follow from the teacher's closed-form wrist IK against the student's
    # own forearm (see head_pose_fused_forward). Without it the hand head regresses the wrist angles directly; those
    # are the hand's orientation relative to the teacher's forearm estimate, which the student does not reproduce.
    hand_ik: bool = False
    # (With hand_ik.) Where the hand's global rotation is read from. True: from the hand head's own
    # parameter vector by the skeleton's forward kinematics, which is what the teacher does with its hand decoder's
    # output; the hand head starts as a copy of the body head, so at the start the fused output equals the body
    # head's. False: a separate small MLP on the pose token predicts the rotation (6D), starting from the identity.
    hand_rot_fk: bool = False
    # Sparse body crop. k_body > 0: of the body crop's (r_body / 16)^2 tokens only the k_body
    # closest to the detector's skeleton enter the encoder and the decoder (unibody.data.skeleton_keep; indices arrive
    # as batch["keep"]). The kept tokens keep their grid positions (RoPE, decoder position encoding, rays).
    # keep_mode: skeleton (the method) | box | random (controls).
    k_body: int = 0
    keep_mode: str = "skeleton"
    # (Control, body crop only; its ToMe module is not in this release.) Token merging in the encoder: the paper's
    # decreasing schedule from block 0 with tome_r merges per block on average (2 * tome_r in the first block, 0 in
    # the last); the decoder is given the full grid back (every cell gets the feature of the token that holds it).
    # At 512 px, 11 merges cost 76 % of the encoder's FLOPs (as a 448 px crop), 20 cost 57 % (as 384 px).
    tome_r: int = 0
    # (With hand_fusion.) What the fusion decision is read from. False: the pose token only. True:
    # the pose token, each hand's mean fovea token (encoder output) and the hand crop's size in the image (log of
    # side / 64 px): the decision is "can the teacher's hand decoder be trusted on this crop", which is a property
    # of the hand crop.
    gate_fovea: bool = False
    # (With hand_fusion.) Two decoder passes over the same encoder output. The body pass sees the
    # body-crop tokens only, i.e. it is the teacher's body decoder at the student's resolution, undisturbed by the
    # hand tokens; the hand pass sees body + hand tokens and supplies the hands (finger pose, hand orientation,
    # hand scale), which are fused into the body pass's skeleton as the teacher fuses its hand decoder's hands.
    two_stream: bool = False
    # (With hand_fusion.) "learned" = the gate network decides per hand; "eligible" = every hand
    # whose crop is usable (unibody.data.hand_eligible, the teacher's input-side rule) takes the hand estimate.
    gate_mode: str = "learned"
    shared_head: bool = False  # two_stream: the hand pass is read by the body head (no separate hand head)
    # How the crops the model was trained on are down-sampled (unibody.data.crop_square). 0: the
    # default (area average over the source footprint); 1: plain bilinear, exactly upstream's pre-processing.
    # The evaluation cuts its crops the same way (unibody.predict.UniBody).
    max_ss: int = 0
    # ViT-H checkpoint (absolute position embedding for a 32 x 24 grid): the embedding of a crop
    # with a smaller grid. "": resampled bicubically to the crop's grid (upstream's get_abs_pos). "window_h": the
    # hand crops take the centred window of the checkpoint's grid instead, so that neighbouring tokens keep the
    # embedding differences the encoder was trained with (a 2.7x resampling leaves 192 px hand crops unusable
    # without training: EHF hands 11.08 against 10.57). "window": every region. "aa": resampled with
    # anti-aliasing.
    vit_pos: str = ""

    def to_dict(self):
        return asdict(self)

    def parsed_interm_layers(self) -> Optional[set]:
        if self.interm_layers is None:
            return None
        if self.interm_layers.lower() == "none":
            return set()
        return {int(x) for x in self.interm_layers.split(",") if x.strip()}

    def parsed_skip_blocks(self) -> set:
        if not self.skip_blocks:
            return set()
        return {int(x) for x in self.skip_blocks.split(",") if x.strip()}


def compute_hand_boxes_in_body_norm(
    A_body: torch.Tensor,
    S_body: torch.Tensor,
    A_hand: torch.Tensor,
    S_hand: torch.Tensor,
    W_ori: torch.Tensor,
    is_left: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact normalized [0, 1]^2 coordinates of an unmirrored hand crop inside its body crop,
    and its exact corners in original unmirrored image pixels.

    Args:
        A_body: [B, 2, 3] body affine_trans (orig_img -> 512 body crop)
        S_body: [B, 2]    body img_size (512, 512)
        A_hand: [B, 2, 3] hand affine_trans (mirrored orig_img if is_left else orig_img -> 512 hand crop)
        S_hand: [B, 2]    hand img_size (512, 512)
        W_ori:  [B]       original image width in pixels
        is_left: True if A_hand was computed on horizontally mirrored image (x_mir = W_ori - 1 - x_ori)

    Returns:
        box_body_norm: [B, 4] = (u0, v0, u1, v1) normalized in [0, 1] of body crop
        box_ori_px:    [B, 4] = (x0, y0, x1, y1) in original unmirrored image pixels
    """
    A_body = A_body.float()
    S_body = S_body.float()
    A_hand = A_hand.float()
    S_hand = S_hand.float()
    W_ori = W_ori.float()

    x0 = (0.0 - A_hand[:, 0, 2]) / A_hand[:, 0, 0]
    x1 = (S_hand[:, 0] - A_hand[:, 0, 2]) / A_hand[:, 0, 0]
    y0 = (0.0 - A_hand[:, 1, 2]) / A_hand[:, 1, 1]
    y1 = (S_hand[:, 1] - A_hand[:, 1, 2]) / A_hand[:, 1, 1]
    if is_left:
        # Mirroring maps x_ori -> W_ori - 1 - x_ori; unmirror swaps x0 and x1 so x0 < x1
        x0, x1 = W_ori - 1.0 - x1, W_ori - 1.0 - x0

    u0 = (A_body[:, 0, 0] * x0 + A_body[:, 0, 2]) / S_body[:, 0]
    u1 = (A_body[:, 0, 0] * x1 + A_body[:, 0, 2]) / S_body[:, 0]
    v0 = (A_body[:, 1, 1] * y0 + A_body[:, 1, 2]) / S_body[:, 1]
    v1 = (A_body[:, 1, 1] * y1 + A_body[:, 1, 2]) / S_body[:, 1]

    box_body_norm = torch.stack([u0, v0, u1, v1], dim=-1)
    box_ori_px = torch.stack([x0, y0, x1, y1], dim=-1)
    return box_body_norm, box_ori_px


def grid_coords_01(box_norm: torch.Tensor, G) -> torch.Tensor:
    """Center coordinates (u, v) in body-crop [0, 1]^2 for a G x G grid (G = (rows, columns) for a grid that is not
    square) covering box_norm [B, 4] = (u0, v0, u1, v1).
    Returns [B, rows*columns, 2] in (x=u, y=v) order, flattened row-major (H, W)."""
    B = box_norm.shape[0]
    dev = box_norm.device
    Gh, Gw = (G, G) if isinstance(G, int) else (int(G[0]), int(G[1]))
    tu = (torch.arange(Gw, device=dev, dtype=torch.float32) + 0.5) / Gw  # [Gw]
    tv = (torch.arange(Gh, device=dev, dtype=torch.float32) + 0.5) / Gh  # [Gh]
    u = box_norm[:, 0:1] + tu[None, :] * (box_norm[:, 2:3] - box_norm[:, 0:1])  # [B, Gw]
    v = box_norm[:, 1:2] + tv[None, :] * (box_norm[:, 3:4] - box_norm[:, 1:2])  # [B, Gh]
    uu = u[:, None, :].expand(B, Gh, Gw)
    vv = v[:, :, None].expand(B, Gh, Gw)
    return torch.stack([uu, vv], dim=-1).reshape(B, Gh * Gw, 2)  # (x, y)


def cut_sides(box: torch.Tensor, cut: float) -> torch.Tensor:
    """box [B, 4] = (x0, y0, x1, y1) without the fraction `cut` of its width on either side. The ViT-H checkpoint
    looks at the middle 3/4 of every square crop (upstream's data_preprocess(crop_width=True): columns 64..447 of
    512), so a region of that model is the square crop's box cut by 1/8 on the left and on the right."""
    w = box[:, 2] - box[:, 0]
    return torch.stack([box[:, 0] + cut * w, box[:, 1], box[:, 2] - cut * w, box[:, 3]], dim=-1)


def body_grid_coords_01(B: int, G: int, device) -> torch.Tensor:
    """Standard uniform G x G patch centers in [0, 1]^2, (x, y) order, [B, G*G, 2]."""
    t = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / G
    vv, uu = torch.meshgrid(t, t, indexing="ij")
    c = torch.stack([uu, vv], dim=-1).reshape(1, G * G, 2)
    return c.expand(B, -1, -1)


def continuous_rope_from_xy01(
    rope_embed,
    coords_xy01: torch.Tensor,
    local_coords_xy01: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DINOv3 axial 2D RoPE (sin, cos) directly from continuous (x, y) coordinates in [0, 1]^2.

    Matches dinov3.layers.rope_position_encoding.RopePositionEmbedding bit-for-bit on uniform grids:
    DINOv3 uses (y, x) order mapped to [-1, +1]^2.

    When `local_coords_xy01` is provided (Scale-Decomposed Foveal RoPE):
      - Short-wavelength (high-frequency) bands [0 : F//2] use `local_coords_xy01` so foveal hand tokens keep
        100% native DINOv3 angular resolution across fingers.
      - Long-wavelength (low-frequency) bands [F//2 : F] use `coords_xy01` (global body frame) so hand tokens
        remain spatially anchored to the forearm/wrist/body in joint self-attention.
    """
    periods = rope_embed.periods  # [D_head // 4], ascending from shortest to longest wavelength
    dtype = rope_embed.dtype if rope_embed.dtype is not None else periods.dtype
    coords_yx = torch.stack([coords_xy01[..., 1], coords_xy01[..., 0]], dim=-1).to(device=periods.device, dtype=dtype)
    coords_yx = 2.0 * coords_yx - 1.0  # [B, N, 2]
    angles = 2.0 * math.pi * coords_yx[:, :, :, None] / periods[None, None, None, :]  # [B, N, 2, F]
    if local_coords_xy01 is not None:
        split = periods.shape[0] // 2
        loc_yx = torch.stack([local_coords_xy01[..., 1], local_coords_xy01[..., 0]], dim=-1).to(
            device=periods.device, dtype=dtype
        )
        loc_yx = 2.0 * loc_yx - 1.0
        angles_loc = 2.0 * math.pi * loc_yx[:, :, :, None] / periods[None, None, None, :split]
        angles = torch.cat([angles_loc, angles[:, :, :, split:]], dim=-1)
    angles = angles.flatten(2, 3)  # [B, N, D//2]
    angles = angles.repeat(1, 1, 2)  # [B, N, D]
    sin = torch.sin(angles).unsqueeze(1)  # [B, 1, N, D]
    cos = torch.cos(angles).unsqueeze(1)  # [B, 1, N, D]
    return sin, cos


def compute_rays_for_box(box_ori_px: torch.Tensor, cam_int: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Exact camera rays [B, 2, H, W] for an unmirrored crop covering box_ori_px [B, 4] = (x0, y0, x1, y1).
    Matches SAM3DBody.get_ray_condition (pixel centers at integer grid 0..H-1 mapped via affine inverse)."""
    B = box_ori_px.shape[0]
    dev = box_ori_px.device
    # Match get_ray_condition: pixel index k in 0..W-1 -> x_ori = x0 + (k / W) * (x1 - x0)
    kx = torch.arange(W, device=dev, dtype=torch.float32) / W
    ky = torch.arange(H, device=dev, dtype=torch.float32) / H
    x_ori = box_ori_px[:, 0:1] + kx[None, :] * (box_ori_px[:, 2:3] - box_ori_px[:, 0:1])  # [B, W]
    y_ori = box_ori_px[:, 1:2] + ky[None, :] * (box_ori_px[:, 3:4] - box_ori_px[:, 1:2])  # [B, H]
    cx = cam_int[:, 0, 2].float()[:, None]
    cy = cam_int[:, 1, 2].float()[:, None]
    fx = cam_int[:, 0, 0].float()[:, None]
    fy = cam_int[:, 1, 1].float()[:, None]
    rx = ((x_ori - cx) / fx)[:, None, :].expand(B, H, W)
    ry = ((y_ori - cy) / fy)[:, :, None].expand(B, H, W)
    return torch.stack([rx, ry], dim=1)  # [B, 2, H, W]


class ResidualTokenAdapter(nn.Module):
    """Lightweight zero-init residual MLP adapter on foveal hand tokens (identity at init)."""

    def __init__(self, dim: int = 1280, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        h = self.fc2(self.act(self.fc1(self.norm(x.float()))))
        return x + h.to(x.dtype)


class FoveaWholeBody(nn.Module):
    """Foveated Single-Pass Whole-Body wrapper around SAM 3D Body.

    Holds ONLY the lightweight foveation modules (scale embeddings + optional hand token adapter);
    backbone, body decoder, and body MHR head remain on `model` (with optional LoRA / unfrozen params).
    """

    # Separate encoding (cfg.enc_isolated) at inference: the two hand crops go through the encoder as one batch
    # (two encoder calls instead of three, the same arithmetic). Off by default: training runs are unchanged.
    enc_pair_hands = False

    def __init__(self, model, cfg: FoveaConfig):
        super().__init__()
        self.cfg = cfg
        # ViT-H checkpoint: every region is the middle 3/4 of its square crop (0: the DINOv3 checkpoint, square)
        self.side_cut = 0.125 if is_abs_vit(model) else 0.0
        self.vit_dim = model.backbone.embed_dim
        self.dim = model.prompt_encoder.embed_dim  # 1280 (decoder dimension)
        # Zero-init scale/stream embeddings: 0=body, 1=left_hand_fovea, 2=right_hand_fovea
        self.vit_scale_embed = nn.Parameter(torch.zeros(3, self.vit_dim))
        self.dec_scale_embed = nn.Parameter(torch.zeros(3, self.dim))
        self.backbone_proj = (
            nn.Conv2d(self.vit_dim, self.dim, kernel_size=1) if self.vit_dim != self.dim else None
        )
        self.hand_adapter = (
            ResidualTokenAdapter(self.dim, cfg.hand_adapter_dim)
            if (cfg.mode != "body" and cfg.hand_adapter_dim > 0)
            else None
        )
        self.hand_head = self.gate_head = None
        if cfg.hand_fusion:
            import copy

            d_tok = next(model.head_pose.proj.parameters()).shape[-1]
            if cfg.shared_head:  # the hand pass is read by the body head itself: no new module
                assert cfg.two_stream and cfg.gate_mode == "eligible" and (not cfg.hand_ik or cfg.hand_rot_fk), \
                    "shared_head: two_stream, gate_mode eligible, hand rotation by the head's own skeleton"
            else:
                self.hand_head = copy.deepcopy(model.head_pose.proj)  # starts as the body head: both estimates agree
            d_gate = d_tok + (2 * self.dim + 2 if cfg.gate_fovea else 0)
            assert not cfg.gate_fovea or cfg.mode != "body"
            if cfg.gate_mode == "learned":
                self.gate_head = nn.Sequential(nn.Linear(d_gate, 256), nn.GELU(), nn.Linear(256, 2))
                nn.init.zeros_(self.gate_head[2].weight)
                nn.init.constant_(self.gate_head[2].bias, -1.0)  # starts as "reject": the body decoder's hands
        self.rot_head = None
        if cfg.hand_ik and not cfg.hand_rot_fk:
            assert cfg.hand_fusion, "hand_ik is an option of the fused head (hand_fusion)"
            d_tok = next(model.head_pose.proj.parameters()).shape[-1]
            self.rot_head = nn.Sequential(nn.Linear(d_tok, 256), nn.GELU(), nn.Linear(256, 12))  # 6D x (left, right)
            nn.init.zeros_(self.rot_head[2].weight)
            with torch.no_grad():
                self.rot_head[2].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0] * 2))  # identity
        self._slim_mhr = None  # optional SlimMHRKeypoints attached for exact fast intermediate decoder layers
        self.fp32_autocast = False  # DINOv3 weights kept in fp32 (training); blocks run in bf16 autocast
        self._capture_feats = False
        self._last_feats = None

    def _encode_timm_dinov2_joint(
        self,
        model,
        x_body: torch.Tensor,
        x_lh: Optional[torch.Tensor],
        x_rh: Optional[torch.Tensor],
        box_lh_norm: Optional[torch.Tensor],
        box_rh_norm: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single-pass DINOv2 (timm) forward over [cls, reg, body_tokens, (lh_fovea?), (rh_fovea?)]
        using exact continuous 2D bicubic interpolation of pos_embed in the body crop's [-1, +1]^2 frame."""
        enc = model.backbone.encoder
        B = x_body.shape[0]
        p_dt = next(enc.parameters()).dtype
        use_amp = (p_dt == torch.float32) and x_body.is_cuda

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            Hb = Wb = x_body.shape[-1] // 14
            pb = enc.patch_embed(x_body.to(p_dt))
            if pb.ndim == 4:
                pb = pb.flatten(1, 2)
            nb = pb.shape[1]
            spatial_toks = [pb + self.vit_scale_embed[0].to(pb.dtype).view(1, 1, -1)]
            coords_list = [body_grid_coords_01(B, Hb, x_body.device)]

            nl = nr = 0
            Hl = Wl = Hr = Wr = 0
            if x_lh is not None:
                Hl = Wl = x_lh.shape[-1] // 14
                pl = enc.patch_embed(x_lh.to(p_dt))
                if pl.ndim == 4:
                    pl = pl.flatten(1, 2)
                nl = pl.shape[1]
                spatial_toks.append(pl + self.vit_scale_embed[1].to(pl.dtype).view(1, 1, -1))
                coords_list.append(grid_coords_01(box_lh_norm, Hl))
            if x_rh is not None:
                Hr = Wr = x_rh.shape[-1] // 14
                pr = enc.patch_embed(x_rh.to(p_dt))
                if pr.ndim == 4:
                    pr = pr.flatten(1, 2)
                nr = pr.shape[1]
                spatial_toks.append(pr + self.vit_scale_embed[2].to(pr.dtype).view(1, 1, -1))
                coords_list.append(grid_coords_01(box_rh_norm, Hr))

            coords = torch.cat(coords_list, dim=1)  # [B, N_s, 2] in [0, 1]^2
            G0 = int(round(enc.pos_embed.shape[1] ** 0.5))  # 37
            pe_2d = enc.pos_embed.reshape(1, G0, G0, enc.embed_dim).permute(0, 3, 1, 2).float()
            grid = (2.0 * coords - 1.0)[:, :, None, :].float()
            pe = F.grid_sample(pe_2d.expand(B, -1, -1, -1), grid, mode="bicubic", align_corners=False)
            pe = pe.squeeze(3).transpose(1, 2).to(pb.dtype)

            x_sp = torch.cat(spatial_toks, dim=1) + pe
            prefix = [enc.cls_token.expand(B, -1, -1).to(x_sp.dtype)]
            if getattr(enc, "reg_token", None) is not None:
                prefix.append(enc.reg_token.expand(B, -1, -1).to(x_sp.dtype))
            P = sum(t.shape[1] for t in prefix)
            x = enc.pos_drop(torch.cat(prefix + [x_sp], dim=1))
            x = enc.norm_pre(x)

            skip_set = self.cfg.parsed_skip_blocks()
            for bi, blk in enumerate(enc.blocks):
                if bi in skip_set:
                    continue
                x = blk(x)
            x = enc.norm(x)
            x_patches = x[:, P:]

        fb = x_patches[:, :nb].reshape(B, Hb, Wb, -1).permute(0, 3, 1, 2).contiguous()
        off = nb
        fl = None
        if nl > 0:
            fl = x_patches[:, off : off + nl].reshape(B, Hl, Wl, -1).permute(0, 3, 1, 2).contiguous()
            off += nl
        fr = None
        if nr > 0:
            fr = x_patches[:, off : off + nr].reshape(B, Hr, Wr, -1).permute(0, 3, 1, 2).contiguous()
        return fb, fl, fr

    def enable_slim_mhr(self, model):
        from unibody.slim_mhr import SlimMHRKeypoints

        self._slim_mhr = SlimMHRKeypoints(model.head_pose).to(next(model.head_pose.parameters()).device)
        return self._slim_mhr

    def _encode_vit_joint(
        self,
        model,
        x_body: torch.Tensor,
        x_lh: Optional[torch.Tensor],
        x_rh: Optional[torch.Tensor],
        box_lh_norm: Optional[torch.Tensor],
        box_rh_norm: Optional[torch.Tensor],
        keep: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single-pass DINOv3 forward over [prefix, body_tokens, (lhand_fovea?), (rhand_fovea?)]
        with exact continuous 2D RoPE in the body crop's [-1, +1]^2 coordinate frame.
        Supports 0, 1, or 2 hand foveas dynamically (Adaptive Foveation)."""
        enc = model.backbone.encoder
        B = x_body.shape[0]
        dt = model.backbone_dtype
        P = 1 + enc.n_storage_tokens

        # Patchify body and any active unmirrored hands with the shared DINOv3 patch_embed
        tb, (Hb, Wb) = enc.prepare_tokens_with_masks(x_body.to(dt))
        assert Hb == Wb
        prefix = tb[:, :P]
        pb = tb[:, P:] + self.vit_scale_embed[0].to(dt).view(1, 1, -1)
        cb = body_grid_coords_01(B, Hb, x_body.device)
        if keep is not None:  # sparse body crop: only the kept cells of the grid go through the blocks
            pb = pb.gather(1, keep[:, :, None].expand(-1, -1, pb.shape[-1]))
            cb = cb.gather(1, keep[:, :, None].expand(-1, -1, 2))
        nb = pb.shape[1]

        toks = [prefix, pb]
        coords_list = [cb]
        loc_list = [coords_list[0]] if self.cfg.rope_mode == "scale_decomp" else None

        nl = nr = 0
        Hl = Wl = Hr = Wr = 0
        if x_lh is not None:
            tl, (Hl, Wl) = enc.prepare_tokens_with_masks(x_lh.to(dt))
            assert Hl == Wl
            pl = tl[:, P:] + self.vit_scale_embed[1].to(dt).view(1, 1, -1)
            nl = pl.shape[1]
            toks.append(pl)
            coords_list.append(body_grid_coords_01(B, Hl, x_body.device) if self.cfg.rope_mode == "local"
                               else grid_coords_01(box_lh_norm, Hl))
            if loc_list is not None:
                loc_list.append(body_grid_coords_01(B, Hl, x_body.device))
        if x_rh is not None:
            tr, (Hr, Wr) = enc.prepare_tokens_with_masks(x_rh.to(dt))
            assert Hr == Wr
            pr = tr[:, P:] + self.vit_scale_embed[2].to(dt).view(1, 1, -1)
            nr = pr.shape[1]
            toks.append(pr)
            coords_list.append(body_grid_coords_01(B, Hr, x_body.device) if self.cfg.rope_mode == "local"
                               else grid_coords_01(box_rh_norm, Hr))
            if loc_list is not None:
                loc_list.append(body_grid_coords_01(B, Hr, x_body.device))

        trt_encoder = getattr(self, "_trt_encoder", None)
        if trt_encoder is None:
            coords = torch.cat(coords_list, dim=1)
            if loc_list is not None:
                rope = continuous_rope_from_xy01(enc.rope_embed, coords, local_coords_xy01=torch.cat(loc_list, dim=1))
            else:
                rope = continuous_rope_from_xy01(enc.rope_embed, coords)

        skip_set = self.cfg.parsed_skip_blocks()

        def run_blocks(x, rope):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.fp32_autocast and x.is_cuda)):
                for bi, blk in enumerate(enc.blocks):
                    if bi in skip_set:
                        continue
                    x = blk(x, rope)
                if enc.untie_cls_and_patch_norms:
                    return enc.norm(x[:, P:])
                return enc.norm(x)[:, P:]

        if trt_encoder is not None:
            if B != 1 or len(toks) != 4 or nl != nr or keep is not None:
                raise ValueError("TensorRT encoder requires one person and three dense crops")
            body_tokens = torch.cat([prefix, toks[1]], dim=1)
            hand_tokens = torch.cat([prefix.expand(2, -1, -1), torch.cat(toks[2:], dim=0)], dim=1)
            body_rope = continuous_rope_from_xy01(enc.rope_embed, coords_list[0])
            hand_rope = continuous_rope_from_xy01(enc.rope_embed, torch.cat(coords_list[1:], dim=0))
            xb, xh = trt_encoder.encode_pair(body_tokens, body_rope, hand_tokens, hand_rope)
            x_patches = torch.cat([xb, xh[:1], xh[1:]], dim=1)
        elif self.cfg.enc_isolated and len(toks) > 2:
            assert loc_list is None, "enc_isolated is not defined for scale_decomp RoPE"

            def run_body():  # cfg.tome_r: the body crop with token merging (the full grid comes back)
                if self.cfg.tome_r > 0:
                    assert keep is None
                    return self._encode_tome(model, x_body).flatten(2).transpose(1, 2)
                return run_blocks(torch.cat([prefix, toks[1]], dim=1),
                                  continuous_rope_from_xy01(enc.rope_embed, coords_list[0]))

            if self.enc_pair_hands and len(toks) == 4 and nl == nr:
                xb = run_body()
                xh = run_blocks(torch.cat([torch.cat([prefix, prefix], dim=0), torch.cat(toks[2:], dim=0)], dim=1),
                                continuous_rope_from_xy01(enc.rope_embed, torch.cat(coords_list[1:], dim=0)))
                x_patches = torch.cat([xb, xh[:B], xh[B:]], dim=1)
            else:
                x_patches = torch.cat(
                    [run_body()]
                    + [run_blocks(torch.cat([prefix, t], dim=1), continuous_rope_from_xy01(enc.rope_embed, c))
                       for t, c in zip(toks[2:], coords_list[1:])], dim=1)
        else:
            assert self.cfg.tome_r == 0 or len(toks) == 2, "tome_r with hand crops needs enc_isolated"
            x_patches = run_blocks(torch.cat(toks, dim=1), rope)

        tok_b = x_patches[:, :nb]
        if keep is not None:  # back onto the grid (zeros elsewhere); the decoder is given the kept cells only
            tok_b = tok_b.new_zeros(B, Hb * Wb, tok_b.shape[-1]).scatter(
                1, keep[:, :, None].expand(-1, -1, tok_b.shape[-1]), tok_b)
        fb = tok_b.reshape(B, Hb, Wb, -1).permute(0, 3, 1, 2).contiguous()
        off = nb
        fl = None
        if nl > 0:
            fl = x_patches[:, off : off + nl].reshape(B, Hl, Wl, -1).permute(0, 3, 1, 2).contiguous()
            off += nl
        fr = None
        if nr > 0:
            fr = x_patches[:, off : off + nr].reshape(B, Hr, Wr, -1).permute(0, 3, 1, 2).contiguous()
        return fb, fl, fr

    def _encode_vit_abs(self, model, x_body, x_lh=None, x_rh=None):
        """The ViT-H checkpoint (upstream's ViT class: absolute position embedding, no wrapper). Every region goes
        through the encoder on its own, as in the teacher, with the checkpoint's position embedding resampled to
        the region's grid (bicubic, align_corners False, as upstream's get_abs_pos; at the checkpoint's own grid it
        is used as it is, and the forward equals upstream's ViT.forward_features). x_*: crops already cut to the
        middle 3/4 of their width. The two hand crops share one encoder call (the same arithmetic)."""
        bb = model.backbone
        dt = model.backbone_dtype
        H0, W0 = bb.patch_embed.patch_shape

        # env, diagnostics only: UNIBODY_VIT_POS (or FHMR_VIT_POS, the research code's name for it)
        pos_mode = (getattr(self.cfg, "vit_pos", "") or os.environ.get("UNIBODY_VIT_POS")
                    or os.environ.get("FHMR_VIT_POS", ""))
        assert pos_mode in ("", "aa", "window", "window_h"), pos_mode

        def run(x, region, hand=False):  # region [n]: index of each sample's (zero-initialised) region embedding
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.fp32_autocast and x.is_cuda)):
                t, (hp, wp) = bb.patch_embed(x.to(dt))
                grid = bb.pos_embed[:, 1:]
                if (hp, wp) != (H0, W0):
                    grid = grid.float().reshape(1, H0, W0, -1).permute(0, 3, 1, 2)
                    if pos_mode == "window" or (pos_mode == "window_h" and hand):
                        # the centred hp x wp window of the checkpoint's grid: neighbouring tokens keep the
                        # embedding differences the encoder was trained with (native patch scale)
                        t0, l0 = (H0 - hp) // 2, (W0 - wp) // 2
                        grid = grid[:, :, t0:t0 + hp, l0:l0 + wp]
                    else:
                        grid = F.interpolate(grid, size=(hp, wp), mode="bicubic", align_corners=False,
                                             antialias=(pos_mode == "aa"))
                    grid = grid.permute(0, 2, 3, 1).reshape(1, hp * wp, -1)
                t = t + grid.to(t.dtype) + bb.pos_embed[:, :1].to(t.dtype)
                t = t + self.vit_scale_embed[region].to(t.dtype)[:, None, :]
                for blk in bb.blocks:
                    t = blk(t)
                t = bb.last_norm(t)
            return t.permute(0, 2, 1).reshape(x.shape[0], -1, hp, wp).contiguous()

        B = x_body.shape[0]
        idx = torch.zeros(B, dtype=torch.long, device=x_body.device)
        fb = run(x_body, idx)
        fl = fr = None
        if x_lh is not None and x_rh is not None:
            fh = run(torch.cat([x_lh, x_rh], dim=0), torch.cat([idx + 1, idx + 2], dim=0), hand=True)
            fl, fr = fh[:B], fh[B:]
        elif x_lh is not None:
            fl = run(x_lh, idx + 1, hand=True)
        elif x_rh is not None:
            fr = run(x_rh, idx + 2, hand=True)
        return fb, fl, fr

    def _encode_tome(self, model, x_body: torch.Tensor) -> torch.Tensor:
        """The body crop through the encoder with token merging (cfg.tome_r); returns the full [B, C, H, W] map."""
        from unibody.tome import ToMeCtl  # not in this release (see tome_r)

        assert self.cfg.k_body == 0 and not self.cfg.parsed_skip_blocks(), "tome_r: neither k_body nor skip_blocks"
        ctl = getattr(self, "_tome", None)
        if ctl is None:  # a plain object (not a module): the backbone stays registered on `model` only
            ctl = self._tome = ToMeCtl(model.backbone, 0, (int(self.cfg.tome_r), -1.0))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.fp32_autocast and x_body.is_cuda)):
            return ctl.forward(x_body.to(model.backbone_dtype))

    def _encode_vit_decoupled(
        self,
        model,
        x_body: torch.Tensor,
        x_lh: Optional[torch.Tensor],
        x_rh: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Decoupled DINOv3 forward: body at r_body, active hands batched at r_hand (native uniform RoPE)."""
        dt = model.backbone_dtype
        B = x_body.shape[0]
        fb = model.backbone(x_body.to(dt), extra_embed=None)
        if x_lh is not None and x_rh is not None:
            fh = model.backbone(torch.cat([x_lh, x_rh], dim=0).to(dt), extra_embed=None)
            fl, fr = fh[:B], fh[B:]
        elif x_lh is not None:
            fl, fr = model.backbone(x_lh.to(dt), extra_embed=None), None
        elif x_rh is not None:
            fl, fr = None, model.backbone(x_rh.to(dt), extra_embed=None)
        else:
            fl = fr = None
        return fb, fl, fr

    def forward(
        self,
        model,
        batch3: Dict[str, torch.Tensor],
        override_interm_layers: Optional[set] = None,
        return_all: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run foveated single-pass whole-body inference on a 3-crop batch [B, 3, ...]
        where person 0 = body, person 1 = left hand (mirrored, upstream convention), person 2 = right hand."""
        batch_b = {k: (v[:, 0:1] if k != "cam_int" else v) for k, v in batch3.items()}
        batch_lh = {k: (v[:, 1:2] if k != "cam_int" else v) for k, v in batch3.items()}
        batch_rh = {k: (v[:, 2:3] if k != "cam_int" else v) for k, v in batch3.items()}
        return self.forward_split(model, batch_b, batch_lh, batch_rh, override_interm_layers, return_all)

    def forward_split(
        self,
        model,
        batch_b: Dict[str, torch.Tensor],
        batch_lh: Optional[Dict[str, torch.Tensor]] = None,
        batch_rh: Optional[Dict[str, torch.Tensor]] = None,
        override_interm_layers: Optional[set] = None,
        return_all: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run foveated single-pass whole-body inference on separate [B, 1, ...] body / lhand / rhand dicts
        (supports native different resolutions e.g. 512/320 body and 192 hand directly from GPU cropping)."""
        cfg = self.cfg
        B = batch_b["img"].shape[0]
        dev = batch_b["img"].device
        dtype = torch.float32

        img_b = batch_b["img"][:, 0]  # [B, 3, Hb0, Wb0] in [0, 1]
        x_b = model.data_preprocess(img_b, crop_width=False)
        if x_b.shape[-1] != cfg.r_body:
            x_b = F.interpolate(x_b, size=(cfg.r_body, cfg.r_body), mode="bilinear", align_corners=False, antialias=True)
        cut = self.side_cut  # ViT-H checkpoint: the middle 3/4 of every crop's width, as upstream feeds it

        def middle(x, r):  # [n, 3, r, r] -> [n, 3, r, r - 2 * cut * r]
            c = int(round(r * cut))
            return x[..., c : x.shape[-1] - c] if c else x

        x_b = middle(x_b, cfg.r_body)

        A_b = batch_b["affine_trans"][:, 0].float()
        S_b = batch_b["img_size"][:, 0].float()
        W_ori = batch_b["ori_img_size"][:, 0, 0].float()
        cam_int = batch_b["cam_int"].float()  # [B, 3, 3]

        ps = getattr(model.backbone, "patch_size", 16)
        ray_b_sz = (cfg.r_body // ps) * 16
        ray_h_sz = (cfg.r_hand // ps) * 16
        _, box_b_ori = compute_hand_boxes_in_body_norm(A_b, S_b, A_b, S_b, W_ori, is_left=False)
        if cut:
            box_b_ori = cut_sides(box_b_ori, cut)
        ray_b = compute_rays_for_box(box_b_ori, cam_int, ray_b_sz, ray_b_sz - 2 * int(round(ray_b_sz * cut))).to(dtype)
        ray_h_w = ray_h_sz - 2 * int(round(ray_h_sz * cut))

        hand_embeddings = None
        hand_augment = None
        gate_feat = None
        emb_lh = emb_rh = None
        box_lh_norm = box_rh_norm = None

        is_d2 = getattr(model.backbone, "_is_timm_dinov2", False)
        keep = batch_b.get("keep") if cfg.k_body > 0 else None
        assert cfg.k_body == 0 or (keep is not None and not is_d2 and (cfg.mode == "fovea_joint" or cfg.body_via_joint))

        if cfg.mode == "body" or (batch_lh is None and batch_rh is None):
            if cut:
                assert not is_d2 and cfg.tome_r == 0 and cfg.k_body == 0 and not cfg.parsed_skip_blocks()
                emb_b, _, _ = self._encode_vit_abs(model, x_b)
                emb_b = emb_b.to(dtype)
            elif is_d2:
                emb_b, _, _ = self._encode_timm_dinov2_joint(model, x_b, None, None, None, None)
                emb_b = emb_b.to(dtype)
            elif cfg.tome_r > 0:
                emb_b = self._encode_tome(model, x_b).to(dtype)
            elif cfg.mode == "fovea_joint" or cfg.body_via_joint:
                emb_b, _, _ = self._encode_vit_joint(model, x_b, None, None, None, None, keep=keep)
                emb_b = emb_b.to(dtype)
            else:
                emb_b = model.backbone(x_b.to(model.backbone_dtype), extra_embed=None).to(dtype)
            if self.backbone_proj is not None:
                emb_b = self.backbone_proj(emb_b)
            if self._capture_feats:
                self._last_feats = (emb_b, None, None)
            nm = model.prompt_encoder.no_mask_embed.weight.view(1, -1, 1, 1).to(dtype)
            emb_b = emb_b + nm
        else:
            x_lh = x_rh = None
            box_lh_ori = box_rh_ori = None
            if batch_lh is not None:
                # Unmirror left hand crop so BOTH hands are in native unmirrored image coordinates!
                x_lh = model.data_preprocess(batch_lh["img"][:, 0], crop_width=False).flip(-1)
                if x_lh.shape[-1] != cfg.r_hand:
                    x_lh = F.interpolate(x_lh, size=(cfg.r_hand, cfg.r_hand), mode="bilinear", align_corners=False, antialias=True)
                A_lh, S_lh = batch_lh["affine_trans"][:, 0].float(), batch_lh["img_size"][:, 0].float()
                box_lh_norm, box_lh_ori = compute_hand_boxes_in_body_norm(A_b, S_b, A_lh, S_lh, W_ori, is_left=True)
                if cut:
                    x_lh = middle(x_lh, cfg.r_hand)
                    box_lh_norm, box_lh_ori = cut_sides(box_lh_norm, cut), cut_sides(box_lh_ori, cut)
            if batch_rh is not None:
                x_rh = model.data_preprocess(batch_rh["img"][:, 0], crop_width=False)
                if x_rh.shape[-1] != cfg.r_hand:
                    x_rh = F.interpolate(x_rh, size=(cfg.r_hand, cfg.r_hand), mode="bilinear", align_corners=False, antialias=True)
                A_rh, S_rh = batch_rh["affine_trans"][:, 0].float(), batch_rh["img_size"][:, 0].float()
                box_rh_norm, box_rh_ori = compute_hand_boxes_in_body_norm(A_b, S_b, A_rh, S_rh, W_ori, is_left=False)
                if cut:
                    x_rh = middle(x_rh, cfg.r_hand)
                    box_rh_norm, box_rh_ori = cut_sides(box_rh_norm, cut), cut_sides(box_rh_ori, cut)

            if cut:
                assert (cfg.mode == "fovea_joint" and cfg.enc_isolated and not is_d2 and cfg.tome_r == 0
                        and cfg.k_body == 0 and not cfg.parsed_skip_blocks()), \
                    "ViT-H checkpoint: the regions are encoded separately (--enc_isolated 1)"
                emb_b, emb_lh, emb_rh = self._encode_vit_abs(model, x_b, x_lh, x_rh)
            elif is_d2:
                assert cfg.mode == "fovea_joint", f"DINOv2 student uses fovea_joint or body (got {cfg.mode})"
                emb_b, emb_lh, emb_rh = self._encode_timm_dinov2_joint(model, x_b, x_lh, x_rh, box_lh_norm, box_rh_norm)
            elif cfg.mode == "fovea_joint":
                emb_b, emb_lh, emb_rh = self._encode_vit_joint(model, x_b, x_lh, x_rh, box_lh_norm, box_rh_norm,
                                                               keep=keep)
            elif cfg.mode == "fovea_decoupled":
                emb_b, emb_lh, emb_rh = self._encode_vit_decoupled(model, x_b, x_lh, x_rh)
            else:
                raise ValueError(f"Unknown mode: {cfg.mode}")

            emb_b = emb_b.to(dtype)
            if self.backbone_proj is not None:
                emb_b = self.backbone_proj(emb_b)
            cap_b, cap_l, cap_r = emb_b, None, None
            nm = model.prompt_encoder.no_mask_embed.weight.view(1, -1, 1, 1).to(dtype)
            emb_b = emb_b + nm

            t_list, c_list = [], []
            if emb_lh is not None:
                emb_lh = emb_lh.to(dtype)
                if self.backbone_proj is not None:
                    emb_lh = self.backbone_proj(emb_lh)
                cap_l = emb_lh
                emb_lh = emb_lh + nm
                Gh = tuple(emb_lh.shape[-2:])  # (rows, columns)
                ray_lh = compute_rays_for_box(box_lh_ori, cam_int, ray_h_sz, ray_h_w).to(dtype)
                emb_lh = model.ray_cond_emb(emb_lh, ray_lh)
                tl_flat = emb_lh.flatten(2).transpose(1, 2) + self.dec_scale_embed[1].view(1, 1, -1)
                if self.hand_adapter is not None:
                    tl_flat = self.hand_adapter(tl_flat)
                emb_lh = tl_flat.transpose(1, 2).reshape(B, self.dim, *Gh)
                t_list.append(tl_flat)
                c_list.append(grid_coords_01(box_lh_norm, Gh))
            if emb_rh is not None:
                emb_rh = emb_rh.to(dtype)
                if self.backbone_proj is not None:
                    emb_rh = self.backbone_proj(emb_rh)
                cap_r = emb_rh
                emb_rh = emb_rh + nm
                Gh = tuple(emb_rh.shape[-2:])
                ray_rh = compute_rays_for_box(box_rh_ori, cam_int, ray_h_sz, ray_h_w).to(dtype)
                emb_rh = model.ray_cond_emb(emb_rh, ray_rh)
                tr_flat = emb_rh.flatten(2).transpose(1, 2) + self.dec_scale_embed[2].view(1, 1, -1)
                if self.hand_adapter is not None:
                    tr_flat = self.hand_adapter(tr_flat)
                emb_rh = tr_flat.transpose(1, 2).reshape(B, self.dim, *Gh)
                t_list.append(tr_flat)
                c_list.append(grid_coords_01(box_rh_norm, Gh))
            if self._capture_feats:
                self._last_feats = (cap_b, cap_l, cap_r)
            if cfg.gate_fovea:
                gate_feat = torch.cat([cap_l.float().mean(dim=(2, 3)), cap_r.float().mean(dim=(2, 3)),
                                       torch.log(batch_b["hand_px"].float().clamp(min=1.0) / 64.0)], dim=-1)

            hand_embeddings = torch.cat(t_list, dim=1).transpose(1, 2).contiguous()
            c_h = torch.cat(c_list, dim=1)
            pe_h = model.prompt_encoder.pe_layer._pe_encoding(c_h)
            hand_augment = pe_h.transpose(1, 2).contiguous()

        body_batch = {
            "img": batch_b["img"],
            "img_size": batch_b["img_size"],
            "ori_img_size": batch_b["ori_img_size"],
            "bbox_center": batch_b["bbox_center"],
            "bbox_scale": batch_b["bbox_scale"],
            "bbox": batch_b["bbox"],
            "affine_trans": batch_b["affine_trans"],
            "mask": torch.zeros(B, 1, 1, cfg.r_body, cfg.r_body, device=dev),
            "mask_score": torch.zeros(B, 1, device=dev),
            "person_valid": torch.ones(B, 1, device=dev),
            "cam_int": batch_b["cam_int"],
            "ray_cond": ray_b,
        }
        for k in ("hand_ok", "hand_accept"):  # fused head: input-side eligibility / the teacher's decisions (training)
            if k in batch_b:
                body_batch[k] = batch_b[k]
        if keep is not None:
            body_batch["keep"] = keep
        if gate_feat is not None:
            body_batch["gate_feat"] = gate_feat
        model._initialize_batch(body_batch)
        model.body_batch_idx = list(range(B))
        model.hand_batch_idx = []

        if cfg.two_stream and hand_embeddings is not None:
            # hand pass (body + hand tokens): only its final pose token is used, by the hand head of the body pass
            hand_outs = self._run_unified_body_decoder(
                model, emb_b, body_batch, hand_embeddings=hand_embeddings, hand_augment=hand_augment, emb_lh=emb_lh,
                emb_rh=emb_rh, box_lh_norm=box_lh_norm, box_rh_norm=box_rh_norm,
                override_interm_layers=override_interm_layers, return_all=return_all, stream="hand")
            x_hand, self._x_hand = self._x_hand, None
            outs = self._run_unified_body_decoder(
                model, emb_b, body_batch, override_interm_layers=override_interm_layers, return_all=return_all,
                x_hand=x_hand)
            if return_all:  # [body pass: intermediate..., fused final] + the hand pass's intermediate predictions
                outs[-1]["hand_stream"] = hand_outs[:-1]
            return outs
        return self._run_unified_body_decoder(
            model,
            emb_b,
            body_batch,
            hand_embeddings=hand_embeddings,
            hand_augment=hand_augment,
            emb_lh=emb_lh,
            emb_rh=emb_rh,
            box_lh_norm=box_lh_norm,
            box_rh_norm=box_rh_norm,
            override_interm_layers=override_interm_layers,
            return_all=return_all,
        )

    # Adapted from SAM3DBody.forward_decoder in Meta's SAM 3D Body (Copyright (c) Meta Platforms, Inc. and affiliates).
    # This method is under the SAM License (third_party/Fast-SAM-3D-Body/LICENSE-SAM), not the MIT License.
    def _run_unified_body_decoder(
        self,
        model,
        image_embeddings: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        hand_embeddings: Optional[torch.Tensor] = None,
        hand_augment: Optional[torch.Tensor] = None,
        emb_lh: Optional[torch.Tensor] = None,
        emb_rh: Optional[torch.Tensor] = None,
        box_lh_norm: Optional[torch.Tensor] = None,
        box_rh_norm: Optional[torch.Tensor] = None,
        override_interm_layers: Optional[set] = None,
        return_all: bool = False,
        stream: str = "body",
        x_hand: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """stream / x_hand (FoveaConfig.two_stream): the "hand" pass keeps its final pose token in self._x_hand and
        ends with the cheap keypoint-only head; the body pass's fused head reads the hand estimate from x_hand.

        Exact mirror of SAM3DBody.forward_decoder with:
        (1) hand_embeddings + hand_augment passed to PromptableDecoder cross-attention, and
        (2) foveated keypoint_token_update_fn sampling hand keypoints directly from emb_lh / emb_rh."""
        B = image_embeddings.shape[0]
        dev = image_embeddings.device

        condition_info = model._get_decoder_condition(batch)
        keypoints = torch.zeros((B, 1, 3), device=dev, dtype=image_embeddings.dtype)
        keypoints[:, :, -1] = -2

        init_pose = model.init_pose.weight.expand(B, -1).unsqueeze(1)
        init_camera = model.init_camera.weight.expand(B, -1).unsqueeze(1)
        init_estimate = torch.cat([init_pose, init_camera], dim=-1)
        init_input = torch.cat([condition_info.view(B, 1, -1), init_estimate], dim=-1)
        token_embeddings = model.init_to_token_mhr(init_input).view(B, 1, -1)
        prev_embeddings = model.prev_to_token_mhr(init_estimate).view(B, 1, -1)

        if self.side_cut:
            # ViT-H checkpoint: the body tokens cover the middle 3/4 of the square crop; their position code is the
            # square crop's code at their own places (at 512 px: upstream's get_dense_pe((32, 32))[..., 4:-4])
            Hg, Wg = image_embeddings.shape[-2:]
            reg = torch.tensor([[self.side_cut, 0.0, 1.0 - self.side_cut, 1.0]], device=dev)
            image_augment = model.prompt_encoder.pe_layer._pe_encoding(grid_coords_01(reg, (Hg, Wg)))
            image_augment = image_augment.transpose(1, 2).reshape(1, -1, Hg, Wg).expand(B, -1, -1, -1)
        else:
            image_augment = model.prompt_encoder.get_dense_pe(image_embeddings.shape[-2:]).expand(B, -1, -1, -1)
        image_embeddings = model.ray_cond_emb(image_embeddings, batch["ray_cond"])
        image_embeddings = image_embeddings + self.dec_scale_embed[0].view(1, -1, 1, 1)
        keep = batch.get("keep")
        keep_mask = None
        dec_image, dec_augment = image_embeddings, image_augment
        if keep is not None:  # sparse body crop: the decoder attends to the kept cells only
            Hg, Wg = image_embeddings.shape[-2:]
            keep_mask = image_embeddings.new_zeros(B, Hg * Wg).scatter(1, keep, 1.0).view(B, 1, Hg, Wg)
            image_embeddings = image_embeddings * keep_mask
            idx = keep[:, None, :].expand(-1, image_embeddings.shape[1], -1)
            dec_image = image_embeddings.flatten(2).gather(2, idx).unsqueeze(-1)  # [B, C, K, 1]
            dec_augment = image_augment.flatten(2).gather(2, idx).unsqueeze(-1)

        prompt_embeddings, _ = model.prompt_encoder(keypoints=keypoints)
        prompt_embeddings = model.prompt_to_token(prompt_embeddings)

        token_embeddings = torch.cat([token_embeddings, prev_embeddings, prompt_embeddings], dim=1)
        token_augment = torch.zeros_like(token_embeddings)
        token_augment[:, [1]] = prev_embeddings
        token_augment[:, 2:] = prompt_embeddings

        if model.cfg.MODEL.DECODER.get("DO_HAND_DETECT_TOKENS", False):
            token_embeddings = torch.cat(
                [token_embeddings, model.hand_box_embedding.weight[None].repeat(B, 1, 1)], dim=1
            )
            token_augment = torch.cat(
                [token_augment, torch.zeros_like(token_embeddings[:, token_augment.shape[1] :, :])], dim=1
            )

        kps_emb_start_idx = token_embeddings.shape[1]
        token_embeddings = torch.cat(
            [token_embeddings, model.keypoint_embedding.weight[None].repeat(B, 1, 1)], dim=1
        )
        token_augment = torch.cat(
            [token_augment, torch.zeros_like(token_embeddings[:, token_augment.shape[1] :, :])], dim=1
        )

        has_3d = model.cfg.MODEL.DECODER.get("DO_KEYPOINT3D_TOKENS", False)
        kps3d_emb_start_idx = token_embeddings.shape[1]
        if has_3d:
            token_embeddings = torch.cat(
                [token_embeddings, model.keypoint3d_embedding.weight[None].repeat(B, 1, 1)], dim=1
            )
            token_augment = torch.cat(
                [token_augment, torch.zeros_like(token_embeddings[:, token_augment.shape[1] :, :])], dim=1
            )

        _bbox_center = model._flatten_person(batch["bbox_center"])[model.body_batch_idx]
        _bbox_scale = model._flatten_person(batch["bbox_scale"])[model.body_batch_idx, 0]
        _ori_img_size = model._flatten_person(batch["ori_img_size"])[model.body_batch_idx]
        _cam_int = model._flatten_person(
            batch["cam_int"].unsqueeze(1).expand(-1, batch["img"].shape[1], -1, -1).contiguous()
        )[model.body_batch_idx]
        _affine_trans = model._flatten_person(batch["affine_trans"])[model.body_batch_idx]
        _img_size = model._flatten_person(batch["img_size"])[model.body_batch_idx]
        _use_intrin_center = model.cfg.MODEL.DECODER.get("USE_INTRIN_CENTER", False)

        last_dec_layer = len(model.decoder.layers) - 1
        slim_mhr = self._slim_mhr

        def token_to_pose_output_fn(tokens, prev_pose_output, layer_idx):
            pose_token = tokens[:, 0]
            prev_pose = init_pose.view(B, -1)
            prev_camera = init_camera.view(B, -1)
            if stream == "hand" and layer_idx == last_dec_layer:
                self._x_hand = pose_token
            if slim_mhr is not None and (layer_idx < last_dec_layer or stream == "hand"):
                from unibody.slim_mhr import head_pose_slim_forward

                pose_output = head_pose_slim_forward(model.head_pose, slim_mhr, pose_token, prev_pose)
            elif self.cfg.hand_fusion and layer_idx == last_dec_layer and stream == "body":
                hand_head = self.hand_head if self.hand_head is not None else model.head_pose.proj  # shared_head
                pose_output = head_pose_fused_forward(model.head_pose, hand_head, self.gate_head, pose_token,
                                                      prev_pose, batch.get("hand_ok"), batch.get("hand_accept"),
                                                      rot_head=self.rot_head, ik=self.cfg.hand_ik,
                                                      gate_feat=batch.get("gate_feat"), x_hand=x_hand,
                                                      gate_mode=self.cfg.gate_mode)
            else:
                pose_output = model.head_pose(pose_token, prev_pose)
            pred_cam = model.head_camera(pose_token, prev_camera)
            pose_output["pred_cam"] = pred_cam
            cam_out = model.head_camera.perspective_projection(
                pose_output["pred_keypoints_3d"],
                pose_output["pred_cam"],
                _bbox_center,
                _bbox_scale,
                _ori_img_size,
                _cam_int,
                use_intrin_center=_use_intrin_center,
            )
            pose_output.update(cam_out)
            pred_kps = pose_output["pred_keypoints_2d"]
            pred_kps_c = torch.cat([pred_kps, torch.ones_like(pred_kps[:, :, [-1]])], dim=-1)
            pred_kps_c = pred_kps_c @ _affine_trans.to(pred_kps_c).mT
            pred_kps_c = pred_kps_c[..., :2] / _img_size.unsqueeze(1) - 0.5
            pose_output["pred_keypoints_2d_cropped"] = pred_kps_c
            return pose_output

        use_fovea_sample = self.cfg.fovea_kp_sample and (
            (emb_lh is not None and box_lh_norm is not None) or (emb_rh is not None and box_rh_norm is not None)
        )

        def foveated_kp_update(tok_emb, tok_aug, pose_out, layer_idx):
            if layer_idx == len(model.decoder.layers) - 1:
                return tok_emb, tok_aug, pose_out, layer_idx

            tok_emb = tok_emb.clone()
            tok_aug = tok_aug.clone()
            num_kp = model.keypoint_embedding.weight.shape[0]
            pred_kp2d_c = pose_out["pred_keypoints_2d_cropped"][:, model.keypoint_embedding_idxs].clone()
            pred_kp2d_d = pose_out["pred_keypoints_2d_depth"][:, model.keypoint_embedding_idxs].clone()
            kp01 = pred_kp2d_c + 0.5  # [B, 70, 2] in [0, 1] of body crop

            invalid = (
                (kp01[:, :, 0] < 0)
                | (kp01[:, :, 0] > 1)
                | (kp01[:, :, 1] < 0)
                | (kp01[:, :, 1] > 1)
                | (pred_kp2d_d < 1e-5)
            )
            tok_aug[:, kps_emb_start_idx : kps_emb_start_idx + num_kp, :] = (
                model.keypoint_posemb_linear(pred_kp2d_c) * (~invalid[:, :, None])
            )

            # Base features sampled from body feature map
            pts_body = pred_kp2d_c * 2.0  # [-1, 1]
            if self.side_cut:  # the feature map covers the middle 3/4 of the crop's width (upstream: x / 12 * 16)
                pts_body = torch.cat([pts_body[..., :1] / (1.0 - 2.0 * self.side_cut), pts_body[..., 1:]], dim=-1)
            feats = (
                F.grid_sample(
                    image_embeddings,
                    pts_body[:, :, None, :],
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                .squeeze(3)
                .permute(0, 2, 1)
            )  # [B, 70, C]
            if keep_mask is not None:  # bilinear sample over the kept cells only
                wgt = F.grid_sample(keep_mask, pts_body[:, :, None, :], mode="bilinear", padding_mode="zeros",
                                    align_corners=False).squeeze(3).permute(0, 2, 1)
                feats = feats / wgt.clamp(min=0.25)

            # Foveated sampling: replace left/right hand keypoint features with high-res hand fovea samples!
            if use_fovea_sample:
                for ids, fmap, box in ((LHAND_SET, emb_lh, box_lh_norm), (RHAND_SET, emb_rh, box_rh_norm)):
                    if fmap is None or box is None:
                        continue
                    uv = kp01[:, ids, :]  # [B, 21, 2] in body [0, 1]
                    u0, v0, u1, v1 = box[:, 0:1], box[:, 1:2], box[:, 2:3], box[:, 3:4]
                    gx = 2.0 * (uv[:, :, 0] - u0) / (u1 - u0).clamp(min=1e-5) - 1.0
                    gy = 2.0 * (uv[:, :, 1] - v0) / (v1 - v0).clamp(min=1e-5) - 1.0
                    in_fovea = (gx.abs() <= 1.0) & (gy.abs() <= 1.0)  # [B, 21]
                    grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]  # [B, 21, 1, 2]
                    f_h = (
                        F.grid_sample(fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                        .squeeze(3)
                        .permute(0, 2, 1)
                    )  # [B, 21, C]
                    feats[:, ids, :] = torch.where(in_fovea[:, :, None], f_h, feats[:, ids, :])

            feats = feats * (~invalid[:, :, None])
            tok_emb[:, kps_emb_start_idx : kps_emb_start_idx + num_kp, :] = (
                tok_emb[:, kps_emb_start_idx : kps_emb_start_idx + num_kp, :] + model.keypoint_feat_linear(feats)
            )

            if has_3d and model.keypoint3d_token_update_fn is not None:
                tok_emb, tok_aug, pose_out, layer_idx = model.keypoint3d_token_update_fn(
                    kps3d_emb_start_idx, tok_emb, tok_aug, pose_out, layer_idx
                )
            return tok_emb, tok_aug, pose_out, layer_idx

        if override_interm_layers is None:
            override_interm_layers = self.cfg.parsed_interm_layers()
        _, pose_output = model.decoder(
            token_embeddings,
            dec_image,
            token_augment,
            dec_augment,
            None,
            token_to_pose_output_fn=token_to_pose_output_fn,
            keypoint_token_update_fn=foveated_kp_update,
            hand_embeddings=hand_embeddings,
            hand_augment=hand_augment,
            decoder_name="body_decoder",
            override_interm_layers=override_interm_layers,
        )
        if return_all:
            return pose_output if isinstance(pose_output, list) else [pose_output]
        if isinstance(pose_output, list):
            pose_output = pose_output[-1]
        return pose_output


WRIST_EULER_LR = [41, 43, 42, 31, 33, 32]  # body_pose entries of the left / right wrist (the order upstream's fusion writes)


LOWARM_LR, WRIST_TWIST_LR, WRIST_LR = [76, 40], [77, 41], [78, 42]  # skeleton joints (left, right), as upstream's IK


def skeleton_rotations(head_pose, global_rot, body_pose, hand, scale):
    """Global rotations [B, 127, 3, 3] of the body model's skeleton joints for a set of parameters: the joint
    rotations MHRHead.mhr_forward returns, computed by the skeleton's forward kinematics alone (no blend shapes,
    no skinning), so it is cheap."""
    from sam_3d_body.models.heads.mhr_head import _fast_quat_to_rotmat

    ct = head_pose.mhr.character_torch
    scales = head_pose.scale_mean[None, :] + scale.float() @ head_pose.scale_comps
    full = torch.cat([torch.zeros_like(global_rot), global_rot, body_pose[..., :130]], dim=1).float()
    full = head_pose.replace_hands_in_pose(full, hand.float())
    mp = torch.cat([full, scales], dim=1)
    jp = ct.model_parameters_to_joint_parameters(torch.cat([mp, mp.new_zeros(mp.shape[0], head_pose.num_shape_comps)], 1))
    return _fast_quat_to_rotmat(ct.joint_parameters_to_skeleton_state(jp)[..., 3:7])


def wrist_ik(head_pose, joint_rots, hand_rot):
    """Upstream's wrist IK (sam3d_body.py, "Doing IK"): the wrist Euler angles [B, 6] (WRIST_EULER_LR order) that
    give the hands the global rotations hand_rot [B, 2, 3, 3] (left, right) on a skeleton whose lower arms have the
    global rotations in joint_rots [B, 127, 3, 3]."""
    from sam_3d_body.models.modules.mhr_utils import fix_wrist_euler, rotmat_to_euler_XZY

    zero = joint_rots[:, LOWARM_LR] @ head_pose.joint_rotation[WRIST_TWIST_LR].to(joint_rots)
    local = torch.einsum("kabc,kabd->kadc", hand_rot, zero)
    return fix_wrist_euler(rotmat_to_euler_XZY(local)).flatten(1)


def head_pose_fused_forward(head_pose, hand_head, gate_head, x, init_estimate=None, hand_ok=None, hand_accept=None,
                            rot_head=None, ik=False, gate_feat=None, x_hand=None, gate_mode="learned"):
    """Final-layer pose head with the structure of the teacher's fusion (replaces MHRHead.forward on the last layer).

    Two parameter vectors are read from the pose token: the body head's (imitates the teacher's body decoder) and
    the hand head's (imitates the teacher's hand decoder; only its hand entries are used). Per hand, a gate decides
    which one supplies the finger pose, the wrist rotation and the hand scale; the shared hand scale / shape entries
    come from the hand head if either hand is accepted. This is what upstream's fusion does with its two decoders.
      hand_accept [B, 2] (left, right): the teacher's decisions, given during training (teacher forcing);
                                        None -> the student's own gate decides.
      hand_ok     [B, 2]: hands whose crop the teacher's hand decoder can use (unibody.data.hand_eligible); the
                          others are never accepted, exactly as in the teacher (its size criterion).
      ik          : the hand head does not supply wrist angles but each hand's global rotation, which is what the
                    teacher takes from its hand decoder; the wrist angles are then solved against the body head's
                    own forearm with the teacher's IK (wrist_ik). The hand's global orientation is thereby
                    independent of errors in the arm chain, as in the teacher. The rotation is read from the hand
                    head's own parameter vector by forward kinematics (rot_head None; at the start the hand head
                    is a copy of the body head and the IK returns the body head's wrist), or predicted by rot_head.
    One body-model forward, as in the plain head (plus the skeleton's forward kinematics with ik)."""
    from sam_3d_body.models.modules import rot6d_to_rotmat
    from sam_3d_body.models.modules.mhr_utils import (
        compact_cont_to_model_params_body_fast,
        mhr_param_hand_idxs,
        rotmat_to_euler_ZYX,
    )

    B = x.shape[0]
    n0 = 6 + head_pose.body_cont_dim
    n1 = n0 + head_pose.num_shape_comps
    n2 = n1 + head_pose.num_scale_comps
    n3 = n2 + head_pose.num_hand_comps * 2

    def decode(pred):
        euler = compact_cont_to_model_params_body_fast(pred[:, 6:n0])
        euler[:, mhr_param_hand_idxs] = 0
        euler[:, -3:] = 0
        return euler, pred[:, n0:n1], pred[:, n1:n2], pred[:, n2:n3]

    # x_hand: the pose token of the hand pass (two_stream); otherwise both heads read the same token
    pred_b, pred_h = head_pose.proj(x), hand_head(x if x_hand is None else x_hand.to(x.dtype))
    if init_estimate is not None:
        pred_b, pred_h = pred_b + init_estimate, pred_h + init_estimate
    global_rot_6d, pred_pose_cont = pred_b[:, :6], pred_b[:, 6:n0]
    global_rot_euler = rotmat_to_euler_ZYX(rot6d_to_rotmat(global_rot_6d))
    euler_b, shape_b, scale_b, hand_b = decode(pred_b)
    euler_h, shape_h, scale_h, hand_h = decode(pred_h)
    pred_face = pred_b[:, n3 : n3 + head_pose.num_face_comps] * 0

    # [B, 2] left, right; gate_feat: the hands' mean fovea tokens and crop sizes (FoveaConfig.gate_fovea)
    gate_logit = None
    if gate_head is not None:
        gate_logit = gate_head(x if gate_feat is None else torch.cat([x, gate_feat.to(x.dtype)], dim=-1)).float()
    if hand_accept is not None:
        acc = hand_accept > 0.5
    elif gate_mode == "eligible":
        assert hand_ok is not None, "gate_mode eligible needs batch['hand_ok']"
        acc = hand_ok > 0.5
    else:
        acc = gate_logit > 0
    if hand_ok is not None:
        acc = acc & (hand_ok > 0.5)
    al, ar = acc[:, 0:1], acc[:, 1:2]
    either = al | ar
    nh = head_pose.num_hand_comps
    hand = torch.cat([torch.where(al, hand_h[:, :nh], hand_b[:, :nh]), torch.where(ar, hand_h[:, nh:], hand_b[:, nh:])], 1)
    lw, rw = WRIST_EULER_LR[:3], WRIST_EULER_LR[3:]
    euler = euler_b.clone()
    hand_rot = None
    if ik or rot_head is not None:
        with torch.autocast("cuda", enabled=False):
            if rot_head is not None:
                hand_rot = rot6d_to_rotmat(rot_head(x).float().reshape(B * 2, 6)).reshape(B, 2, 3, 3)
                jr = skeleton_rotations(head_pose, global_rot_euler.float(), euler_b.float(), hand_b, scale_b)
            else:  # both heads' skeletons in one call: the body head's forearms, the hand head's hands
                g_h = rotmat_to_euler_ZYX(rot6d_to_rotmat(pred_h[:, :6]))
                jr2 = skeleton_rotations(head_pose, torch.cat([global_rot_euler, g_h]).float(),
                                         torch.cat([euler_b, euler_h]).float(), torch.cat([hand_b, hand_h]),
                                         torch.cat([scale_b, scale_h]))
                jr, hand_rot = jr2[:B], jr2[B:, WRIST_LR]
            wrist_h = wrist_ik(head_pose, jr, hand_rot).to(euler_b.dtype)
        euler[:, lw] = torch.where(al, wrist_h[:, :3], euler_b[:, lw])
        euler[:, rw] = torch.where(ar, wrist_h[:, 3:], euler_b[:, rw])
    else:
        euler[:, lw] = torch.where(al, euler_h[:, lw], euler_b[:, lw])
        euler[:, rw] = torch.where(ar, euler_h[:, rw], euler_b[:, rw])
    scale = scale_b.clone()
    scale[:, 9] = torch.where(al[:, 0], scale_h[:, 9], scale_b[:, 9])
    scale[:, 8] = torch.where(ar[:, 0], scale_h[:, 8], scale_b[:, 8])
    scale[:, 18:] = torch.where(either, scale_h[:, 18:], scale_b[:, 18:])
    shape = shape_b.clone()
    shape[:, 40:] = torch.where(either, shape_h[:, 40:], shape_b[:, 40:])

    verts, j3d, jcoords, mhr_model_params, joint_global_rots = head_pose.mhr_forward(
        global_trans=torch.zeros_like(global_rot_euler), global_rot=global_rot_euler, body_pose_params=euler,
        hand_pose_params=hand, scale_params=scale, shape_params=shape, expr_params=pred_face, do_pcblend=True,
        return_keypoints=True, return_joint_coords=True, return_model_params=True, return_joint_rotations=True,
    )
    j3d = j3d[:, :70]
    if verts is not None:
        verts[..., [1, 2]] *= -1  # camera system difference, as upstream
    j3d[..., [1, 2]] *= -1
    if jcoords is not None:
        jcoords[..., [1, 2]] *= -1
    return {
        "pred_pose_raw": torch.cat([global_rot_6d, pred_pose_cont], dim=1),
        "pred_pose_rotmat": None,
        "global_rot": global_rot_euler,
        "body_pose": euler,
        "shape": shape,
        "scale": scale,
        "hand": hand,
        "face": pred_face,
        "pred_keypoints_3d": j3d.reshape(B, -1, 3),
        "pred_vertices": verts.reshape(B, -1, 3) if verts is not None else None,
        "pred_joint_coords": jcoords.reshape(B, -1, 3) if jcoords is not None else None,
        "faces": head_pose._get_faces_numpy(),
        "joint_global_rots": joint_global_rots,
        "mhr_model_params": mhr_model_params,
        # for the training loss: the gate, the decisions used, and the body head's own hand estimate
        "gate_logit": gate_logit,
        "hand_acc": acc,
        "hand_b": hand_b,
        "wrist_b": euler_b[:, WRIST_EULER_LR],
        "hand_rot": hand_rot,  # the hand head's global wrist rotations (rot_head only)
    }


def setup_trainable(model, fovea: FoveaWholeBody, cfg: FoveaConfig):
    """Configure trainable parameters on `model` and `fovea`. Returns (loras_dict, param_groups)."""
    for p in model.parameters():
        p.requires_grad_(False)

    loras = {}
    bb_params = []
    if cfg.train_backbone:
        for p in encoder_of(model).parameters():
            p.requires_grad_(True)
            bb_params.append(p)
    elif cfg.lora_rank > 0:
        assert not is_abs_vit(model), "LoRA: DINOv3 checkpoint only"
        n_blk = len(model.backbone.encoder.blocks)
        prefixes = [f"backbone.encoder.blocks.{i}." for i in range(cfg.lora_start, n_blk)]
        loras = add_lora(model, prefixes, r=cfg.lora_rank)

    dec_params = []
    if cfg.train_decoder:
        for mod in (
            model.decoder,
            model.ray_cond_emb,
            model.keypoint_embedding,
            model.keypoint_posemb_linear,
            model.keypoint_feat_linear,
            model.init_to_token_mhr,
            model.prev_to_token_mhr,
        ):
            for p in mod.parameters():
                p.requires_grad_(True)
                dec_params.append(p)
        if hasattr(model, "keypoint3d_embedding"):
            for p in model.keypoint3d_embedding.parameters():
                p.requires_grad_(True)
                dec_params.append(p)
        if hasattr(model, "keypoint3d_posemb_linear"):
            for p in model.keypoint3d_posemb_linear.parameters():
                p.requires_grad_(True)
                dec_params.append(p)

    head_params = []
    if cfg.train_head:
        for mod in (model.head_pose.proj, model.head_camera):
            for p in mod.parameters():
                p.requires_grad_(True)
                head_params.append(p)

    lora_params = [p for lo in loras.values() for p in (lo.A, lo.B)]
    hand_head_params = list(fovea.hand_head.parameters()) if getattr(fovea, "hand_head", None) is not None else []
    for p in hand_head_params:  # a copy of the pretrained body head: trained like a head, not like a new embedding
        p.requires_grad_(True)
    head_params = head_params + hand_head_params
    hh_ids = {id(p) for p in hand_head_params}
    fovea_params = [p for p in fovea.parameters() if p.requires_grad and id(p) not in hh_ids]

    return loras, {
        "backbone": bb_params,
        "lora": lora_params,
        "decoder": dec_params,
        "head": head_params,
        "fovea": fovea_params,
    }


def merge_loras_inplace(model, loras: Dict[str, LoRA]):
    """Fold trained LoRA weights into base nn.Linear weights (zero inference overhead)."""
    for n, lo in list(loras.items()):
        base = lo.base
        with torch.no_grad():
            dW = (lo.B.float() @ lo.A.float()) * lo.scale
            base.weight.data.copy_((base.weight.data.float() + dW).to(base.weight.dtype))
        parent, _, leaf = n.rpartition(".")
        setattr(model.get_submodule(parent), leaf, base)
    loras.clear()


def save_fovea_ckpt(path: str, model, fovea: FoveaWholeBody, loras: Dict[str, LoRA], cfg: FoveaConfig, extra: dict = None):
    """Save only modified weights (fovea + backbone LoRA + unfrozen decoder/head modules)."""
    fovea_sd = {k: v.detach().cpu() for k, v in fovea.state_dict().items() if not k.startswith("_slim_mhr.")}
    state = {
        "cfg": cfg.to_dict(),
        "fovea": fovea_sd,
        "lora": {n: {"A": lo.A.detach().cpu(), "B": lo.B.detach().cpu(), "scale": lo.scale} for n, lo in loras.items()},
    }
    if cfg.train_backbone or cfg.backbone_name != "dinov3_vith16plus":
        state["backbone_sd"] = {
            k: v.detach().to(torch.bfloat16).cpu() for k, v in encoder_of(model).state_dict().items()
        }
    if cfg.train_decoder:
        dec_mods = [
            "decoder",
            "ray_cond_emb",
            "keypoint_embedding",
            "keypoint_posemb_linear",
            "keypoint_feat_linear",
            "init_to_token_mhr",
            "prev_to_token_mhr",
            "keypoint3d_embedding",
            "keypoint3d_posemb_linear",
        ]
        state["decoder_mods"] = {
            k: {pk: pv.detach().cpu() for pk, pv in getattr(model, k).state_dict().items()}
            for k in dec_mods
            if hasattr(model, k)
        }
    if cfg.train_head:
        state["head_mods"] = {
            "head_pose.proj": {pk: pv.detach().cpu() for pk, pv in model.head_pose.proj.state_dict().items()},
            "head_camera": {pk: pv.detach().cpu() for pk, pv in model.head_camera.state_dict().items()},
        }
    if extra:
        state.update(extra)
    tmp = f"{path}.tmp"  # atomic: a job preempted during the save must not leave a truncated checkpoint behind
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_fovea_ckpt(model, path: str, device: str = "cuda", merge_lora: bool = False) -> Tuple[FoveaWholeBody, Dict[str, LoRA], FoveaConfig]:
    """Load a saved fovea checkpoint into a freshly loaded SAM 3D Body model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = FoveaConfig(**ck["cfg"])
    if cfg.backbone_name in STUDENT_BACKBONES:
        swap_student_backbone(model, cfg.backbone_name, device=device, load_pretrained=False, cast_bf16=True)
    else:  # this code loads one SAM 3D Body checkpoint (unibody.BACKBONE)
        assert cfg.backbone_name == unibody.BACKBONE, (
            f"{path} was trained from the {cfg.backbone_name} checkpoint; this code loads {unibody.BACKBONE} only")
    if cfg.dec_layers < len(model.decoder.layers):
        prune_decoder_layers(model, cfg.dec_layers, first=cfg.dec_first)
    if "backbone_sd" in ck:
        bb_dt = model.backbone_dtype
        encoder_of(model).load_state_dict({k: v.to(device=device, dtype=bb_dt) for k, v in ck["backbone_sd"].items()}, strict=True)
    fovea = FoveaWholeBody(model, cfg).to(device)
    fovea_sd = {k: v for k, v in ck["fovea"].items() if not k.startswith("_slim_mhr.")}
    fovea.load_state_dict(fovea_sd)
    fovea.eval()

    loras = {}
    for n, d in ck.get("lora", {}).items():
        parent, _, leaf = n.rpartition(".")
        par = model.get_submodule(parent)
        lo = LoRA(getattr(par, leaf), r=d["A"].shape[0])
        lo.A.data.copy_(d["A"].to(device))
        lo.B.data.copy_(d["B"].to(device))
        lo.scale = float(d["scale"])
        lo.A.requires_grad_(False)
        lo.B.requires_grad_(False)
        setattr(par, leaf, lo)
        loras[n] = lo

    for k, sd in ck.get("decoder_mods", {}).items():
        if hasattr(model, k):
            getattr(model, k).load_state_dict({pk: pv.to(device) for pk, pv in sd.items()})
    for k, sd in ck.get("head_mods", {}).items():
        model.get_submodule(k).load_state_dict({pk: pv.to(device) for pk, pv in sd.items()})

    if merge_lora and loras:
        merge_loras_inplace(model, loras)
    model.eval()
    return fovea, loras, cfg

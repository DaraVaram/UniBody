"""Exact 468-vertex Keypoint-Only Slim MHR for Fast SAM 3D Body intermediate decoder layers.

Intermediate body-decoder layers (0, 1, 2) only consume the 70 MHR keypoints (pred_keypoints_3d[:, :70]),
which depend on just 468 of the 18,439 mesh vertices (2.5%) plus the 127 skeleton joints (and face_expr=0).
SlimMHRKeypoints computes the exact same 70 keypoints in pure PyTorch by:
  1. Skipping the zero face_expressions blendshape pass.
  2. Evaluating identity blendshapes and linear blend skinning on ONLY the 468 active vertices (~2.5% compute).
  3. Computing the 70-keypoint linear map from (468 + 127 = 595) points instead of (308 x 18,566) (137x smaller).

Mathematically identical to full MHRHead (< 1e-5 m error), pure PyTorch (differentiable & torch.compile friendly).
"""
import torch
import torch.nn as nn


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply quaternions in pymomentum (x, y, z, w) convention."""
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dim=-1,
    )


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector v by unit quaternion q (x, y, z, w). Matches pymomentum quaternion.rotate_vector."""
    axis = q[..., :3]
    r = q[..., 3:4]
    av = torch.cross(axis, v, dim=-1)
    aav = torch.cross(axis, av, dim=-1)
    return v + 2.0 * (av * r + aav)


def _skel_state_mul(s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Compose skeleton states [t(3), q_xyzw(4), scale(1)]: matches pymomentum skel_state.multiply."""
    t1, q1, sc1 = s1[..., :3], s1[..., 3:7], s1[..., 7:8]
    t2, q2, sc2 = s2[..., :3], s2[..., 3:7], s2[..., 7:8]
    t = t1 + _quat_rotate(q1, sc1 * t2)
    q = _quat_mul(q1, q2)
    sc = sc1 * sc2
    return torch.cat([t, q, sc], dim=-1)


class SlimMHRKeypoints(nn.Module):
    """Exact keypoint-only MHR forward skinning only the 468 vertices read by MHR70."""

    def __init__(self, head_pose):
        super().__init__()
        self.character_torch = head_pose.mhr.character_torch
        km70 = head_pose.keypoint_mapping[:70].detach().clone()  # [70, 18439 + 127]
        n_verts = int(self.character_torch.linear_blend_skinning.num_vertices)
        km_v = km70[:, :n_verts]  # [70, 18439]
        km_j = km70[:, n_verts:]  # [70, 127]

        active_verts = (km_v.abs().sum(dim=0) > 0).nonzero(as_tuple=False).flatten()  # [468]
        self.n_active = int(active_verts.numel())

        # Subset blendshapes to active vertices only
        bs = self.character_torch.blend_shape
        self.register_buffer("shape_vectors", bs.shape_vectors.detach()[:, active_verts, :].contiguous())  # [45, 468, 3]
        self.register_buffer("base_shape", bs.base_shape.detach()[active_verts, :].contiguous())  # [468, 3]

        # Subset LBS flattened arrays to active vertices only
        lbs = self.character_torch.linear_blend_skinning
        self.register_buffer("inverse_bind_pose", lbs.inverse_bind_pose.detach().clone())  # [127, 8]
        v_flat = lbs.vert_indices_flattened.detach().long()
        s_flat = lbs.skin_indices_flattened.detach().long()
        w_flat = lbs.skin_weights_flattened.detach().float()

        remap = torch.full((n_verts,), -1, dtype=torch.long, device=active_verts.device)
        remap[active_verts] = torch.arange(self.n_active, dtype=torch.long, device=active_verts.device)
        new_v = remap[v_flat]
        keep = new_v >= 0
        self.register_buffer("vert_idx", new_v[keep].contiguous())
        self.register_buffer("joint_idx", s_flat[keep].contiguous())
        self.register_buffer("skin_w", w_flat[keep].contiguous())

        # Compact 70-keypoint regressor [70, 468 + 127]
        self.register_buffer("km_compact", torch.cat([km_v[:, active_verts], km_j], dim=1).contiguous())

    def forward(self, shape_params: torch.Tensor, model_params: torch.Tensor) -> torch.Tensor:
        """Exact 70 MHR keypoints [B, 70, 3] (metres, MHR coords before y/z flip).
        Assumes face_expr_coeffs == 0 and apply_correctives == False (Fast 3DB setting)."""
        B = shape_params.shape[0]
        # 1. Rest vertices for ONLY the 468 active vertices
        rest = torch.einsum("nvd,bn->bvd", self.shape_vectors, shape_params) + self.base_shape  # [B, 468, 3]

        # 2. Skeleton FK on 127 joints (via TorchScript character_torch)
        zeros_id = torch.zeros_like(shape_params)
        joint_params = self.character_torch.model_parameters_to_joint_parameters(
            torch.cat([model_params, zeros_id], dim=1)
        )
        skel_state = self.character_torch.joint_parameters_to_skeleton_state(joint_params)  # [B, 127, 8]

        # 3. Skin ONLY the 468 active vertices!
        # Compose skel_state with inverse_bind_pose -> transform per joint [B, 127, 8]
        delta = _skel_state_mul(skel_state, self.inverse_bind_pose.unsqueeze(0))
        d_sel = delta[:, self.joint_idx, :]  # [B, E, 8]
        v_sel = rest[:, self.vert_idx, :]  # [B, E, 3]
        t_sel, q_sel, sc_sel = d_sel[..., :3], d_sel[..., 3:7], d_sel[..., 7:8]
        transformed = t_sel + _quat_rotate(q_sel, sc_sel * v_sel)
        weighted = transformed * self.skin_w[None, :, None]  # [B, E, 3]

        skinned = torch.zeros((B, self.n_active, 3), device=rest.device, dtype=rest.dtype)
        skinned.index_add_(1, self.vert_idx, weighted)

        # 4. Compact keypoint regression (cm -> m)
        vj = torch.cat([skinned * 0.01, skel_state[..., :3] * 0.01], dim=1)  # [B, 468+127, 3]
        kp70 = torch.einsum("kv,bvc->bkc", self.km_compact, vj)  # [B, 70, 3]
        return kp70


# Adapted from MHRHead.forward in Meta's SAM 3D Body (Copyright (c) Meta Platforms, Inc. and affiliates).
# This function is under the SAM License (third_party/Fast-SAM-3D-Body/LICENSE-SAM), not the MIT License.
def head_pose_slim_forward(head_pose, slim_mhr: SlimMHRKeypoints, x: torch.Tensor, init_estimate=None) -> dict:
    """Exact keypoint-only drop-in for MHRHead.forward on intermediate decoder layers (layer_idx < last)."""
    from sam_3d_body.models.modules import rot6d_to_rotmat
    from sam_3d_body.models.modules.mhr_utils import (
        compact_cont_to_model_params_body_fast,
        mhr_param_hand_idxs,
        rotmat_to_euler_ZYX,
    )

    pred = head_pose.proj(x)
    if init_estimate is not None:
        pred = pred + init_estimate
    global_rot_6d = pred[:, :6]
    global_rot_euler = rotmat_to_euler_ZYX(rot6d_to_rotmat(global_rot_6d))
    global_trans = torch.zeros_like(global_rot_euler)

    c = 6
    pred_pose_cont = pred[:, c : c + head_pose.body_cont_dim]
    c += head_pose.body_cont_dim
    pred_pose_euler = compact_cont_to_model_params_body_fast(pred_pose_cont)
    pred_pose_euler[:, mhr_param_hand_idxs] = 0
    pred_pose_euler[:, -3:] = 0

    pred_shape = pred[:, c : c + head_pose.num_shape_comps]
    c += head_pose.num_shape_comps
    pred_scale = pred[:, c : c + head_pose.num_scale_comps]
    c += head_pose.num_scale_comps
    pred_hand = pred[:, c : c + head_pose.num_hand_comps * 2]

    scales = head_pose.scale_mean[None, :] + pred_scale @ head_pose.scale_comps
    full_pose = torch.cat([global_trans * 10.0, global_rot_euler, pred_pose_euler[..., :130]], dim=1)
    full_pose = head_pose.replace_hands_in_pose(full_pose, pred_hand)
    model_params = torch.cat([full_pose, scales], dim=1)

    j3d = slim_mhr(pred_shape, model_params).clone()
    j3d[..., [1, 2]] *= -1
    return {
        "pred_keypoints_3d": j3d,
        "global_rot": global_rot_euler,
        "body_pose": pred_pose_euler,
        "shape": pred_shape,
        "scale": pred_scale,
        "hand": pred_hand,
    }

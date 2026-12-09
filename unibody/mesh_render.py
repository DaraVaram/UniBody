"""Pure NumPy + OpenCV Studio-Quality 3D Shaded Mesh Renderer (Zero OpenGL/EGL deps).

Renders high-resolution MHR (18.4k verts) and SMPL-X (10.5k verts) meshes with:
  - Smooth area-weighted vertex normals averaged across each face
  - Three-point studio Blinn-Phong lighting (key + cool fill + soft Fresnel rim)
  - Exact pinhole camera projection (fx, fy, cx, cy) supporting arbitrary ROI crops
    (renders hand close-ups natively at high resolution with zero pixel blur!)
  - 2x supersampled anti-aliasing (SSAA) for smooth silhouettes and crisp fingers
  - Optional rotated studio side-view around mesh centroid
"""
from typing import Optional, Tuple

import cv2
import numpy as np


def compute_smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted unit vertex normals in camera space."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted face normals [F, 3]
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norm = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(norm, 1e-8)
    return vn.astype(np.float32)


def shade_faces_studio(
    verts_cam: np.ndarray,
    faces: np.ndarray,
    base_color: Tuple[float, float, float] = (0.45, 0.72, 0.92),
    ambient: float = 0.24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute studio 3-point Blinn-Phong + Fresnel rim RGB [F, 3] in [0, 255] and front-facing mask."""
    v0 = verts_cam[faces[:, 0]]
    v1 = verts_cam[faces[:, 1]]
    v2 = verts_cam[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0  # [F, 3]

    # Geometric face normal for winding orientation check
    gn = np.cross(v1 - v0, v2 - v0)
    gn_norm = np.linalg.norm(gn, axis=1, keepdims=True)
    gn = gn / np.maximum(gn_norm, 1e-8)

    # View vector from surface toward camera at origin (0, 0, 0)
    view_dir = -centers
    view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)

    # Auto-orient normals so closed mesh outer surface faces camera (+dot with view_dir)
    # Check median dot product of outward radial vector vs gn
    centroid = verts_cam.mean(axis=0, keepdims=True)
    radial = centers - centroid
    if np.median(np.sum(gn * radial, axis=1)) < 0:
        gn = -gn
        vn = -compute_smooth_vertex_normals(verts_cam, faces)
    else:
        vn = compute_smooth_vertex_normals(verts_cam, faces)

    # Smooth face normal = average of 3 smooth vertex normals
    n = vn[faces[:, 0]] + vn[faces[:, 1]] + vn[faces[:, 2]]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)

    # Front-facing mask (small margin -0.05 prevents hairline gaps at grazing silhouettes)
    ndotv_geo = np.sum(gn * view_dir, axis=1)
    front_mask = (ndotv_geo > -0.08) & (v0[:, 2] > 0.1) & (v1[:, 2] > 0.1) & (v2[:, 2] > 0.1)

    # Three-point studio lighting in OpenCV camera coordinates (+x right, +y down, +z forward):
    # Camera sits at origin looking +z, so light directions point FROM surface TOWARD light:
    l_key = np.array([0.42, -0.58, -0.70], dtype=np.float32)  # warm top-right-front key
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([-0.68, -0.18, -0.71], dtype=np.float32)  # cool left-front fill
    l_fill /= np.linalg.norm(l_fill)
    l_rim = np.array([0.0, -0.82, 0.57], dtype=np.float32)  # crisp top-back rim
    l_rim /= np.linalg.norm(l_rim)

    base = np.array(base_color, dtype=np.float32)[None, :]  # [1, 3] RGB in [0, 1]

    # Diffuse (wrapped half-Lambert for soft sculptural falloff)
    diff_key = np.clip(np.sum(n * l_key, axis=1, keepdims=True), 0.0, 1.0)
    diff_fill = np.clip(np.sum(n * l_fill, axis=1, keepdims=True) * 0.5 + 0.5, 0.0, 1.0) ** 1.4
    diff_rim = np.clip(np.sum(n * l_rim, axis=1, keepdims=True), 0.0, 1.0)

    # Specular (soft clay Blinn-Phong)
    h_key = l_key[None, :] + view_dir
    h_key /= np.maximum(np.linalg.norm(h_key, axis=1, keepdims=True), 1e-8)
    spec_key = np.clip(np.sum(n * h_key, axis=1, keepdims=True), 0.0, 1.0) ** 28.0

    # Fresnel rim glow (makes fingers and limbs pop cleanly)
    ndotv = np.clip(np.sum(n * view_dir, axis=1, keepdims=True), 0.0, 1.0)
    fresnel = (1.0 - ndotv) ** 2.6

    key_tint = np.array([1.03, 1.01, 0.97], dtype=np.float32)[None, :]
    fill_tint = np.array([0.86, 0.93, 1.04], dtype=np.float32)[None, :]
    rim_tint = np.array([0.96, 0.98, 1.02], dtype=np.float32)[None, :]

    rgb = (
        ambient * base
        + 0.68 * diff_key * base * key_tint
        + 0.28 * diff_fill * base * fill_tint
        + 0.14 * spec_key * key_tint
        + (0.16 * fresnel + 0.10 * diff_rim) * rim_tint
    )
    rgb = np.clip(rgb, 0.0, 1.0)
    # Subtle gamma polish for publication print contrast
    rgb = np.power(rgb, 0.96)
    return (rgb * 255.0).astype(np.uint8), front_mask


def render_mesh_overlay(
    img_rgb: np.ndarray,
    verts_cam: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    out_size: Optional[Tuple[int, int]] = None,
    base_color: Tuple[float, float, float] = (0.38, 0.68, 0.92),
    alpha: float = 0.92,
    ssaa: int = 2,
    bg_color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Render a 3D mesh projected via K onto an image crop (or solid studio bg_color).

    Args:
        img_rgb: [H, W, 3] uint8 RGB image (ignored if bg_color is set and crop_box is given).
        verts_cam: [V, 3] float32 vertices in OpenCV camera coordinates (+x right, +y down, +z fwd).
        faces: [F, 3] int32 triangle indices.
        K: [3, 3] pinhole intrinsics matrix (fx, fy, cx, cy) for full image.
        crop_box: optional (x0, y0, x1, y1) ROI in full-image pixels to render directly at high res.
        out_size: optional (out_w, out_h) target output pixel size.
        base_color: RGB float tuple in [0, 1] for clay mesh material.
        alpha: mesh opacity over background image (1.0 for opaque studio render).
        ssaa: supersampling factor (2 gives smooth anti-aliased silhouettes).
        bg_color: optional RGB uint8 tuple for solid studio background instead of img_rgb.

    Returns:
        [out_h, out_w, 3] uint8 RGB rendered image.
    """
    H_img, W_img = img_rgb.shape[:2]
    if crop_box is None:
        x0, y0, x1, y1 = 0, 0, W_img, H_img
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in crop_box]

    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    if out_size is None:
        out_w, out_h = cw, ch
    else:
        out_w, out_h = int(out_size[0]), int(out_size[1])

    # Prepare background canvas
    if bg_color is not None:
        bg = np.full((out_h, out_w, 3), bg_color, dtype=np.uint8)
    else:
        # Safe padded crop (handles boxes extending slightly outside image border)
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - W_img)
        pad_b = max(0, y1 - H_img)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(W_img, x1), min(H_img, y1)
        patch = img_rgb[sy0:sy1, sx0:sx1]
        if pad_l or pad_t or pad_r or pad_b:
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(245, 246, 248))
        bg = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA if out_w < cw else cv2.INTER_CUBIC)

    # Project vertices to output pixel coordinates
    sx = (out_w * ssaa) / float(cw)
    sy = (out_h * ssaa) / float(ch)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    z = np.maximum(verts_cam[:, 2], 1e-4)
    u = (fx * (verts_cam[:, 0] / z) + cx - x0) * sx
    v = (fy * (verts_cam[:, 1] / z) + cy - y0) * sy
    pts2d = np.stack([u, v], axis=1)  # [V, 2]

    # Compute studio lighting + front-facing mask
    face_rgb, front_mask = shade_faces_studio(verts_cam, faces, base_color=base_color)

    # Cull faces completely outside viewport
    H_hi, W_hi = out_h * ssaa, out_w * ssaa
    tri2d = pts2d[faces]  # [F, 3, 2]
    in_view = (
        front_mask
        & (tri2d[:, :, 0].max(axis=1) >= -4)
        & (tri2d[:, :, 0].min(axis=1) <= W_hi + 4)
        & (tri2d[:, :, 1].max(axis=1) >= -4)
        & (tri2d[:, :, 1].min(axis=1) <= H_hi + 4)
    )
    idx = np.nonzero(in_view)[0]
    if len(idx) == 0:
        return bg

    # Sort back-to-front by mean face depth (Painter's algorithm)
    z_mean = verts_cam[faces[idx], 2].mean(axis=1)
    order = idx[np.argsort(-z_mean)]

    canvas = np.zeros((H_hi, W_hi, 3), dtype=np.uint8)
    mask_hi = np.zeros((H_hi, W_hi), dtype=np.uint8)

    tri_int = np.round(tri2d[order]).astype(np.int32)
    cols = face_rgb[order]

    # Rasterize triangles cleanly into supersampled buffer
    for i in range(len(order)):
        poly = tri_int[i]
        c = (int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2]))
        cv2.fillConvexPoly(canvas, poly, c, lineType=cv2.LINE_AA if ssaa == 1 else cv2.LINE_8)
        cv2.fillConvexPoly(mask_hi, poly, 255, lineType=cv2.LINE_8)

    if ssaa > 1:
        render_rgb = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(mask_hi, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
    else:
        render_rgb = canvas
        mask = (mask_hi.astype(np.float32) / 255.0)[..., None]

    # Subtle edge-preserving bilateral smooth removes flat-triangle facets while keeping crisp finger edges
    render_rgb = cv2.bilateralFilter(render_rgb, d=5, sigmaColor=22, sigmaSpace=3).astype(np.float32)

    a = mask * alpha
    out = render_rgb * a + bg.astype(np.float32) * (1.0 - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate_mesh_y(verts_cam: np.ndarray, angle_deg: float = 40.0) -> np.ndarray:
    """Rotate camera-space mesh around its centroid about the vertical Y axis for a 3/4 side view."""
    c = verts_cam.mean(axis=0, keepdims=True)
    th = np.radians(angle_deg)
    R = np.array([
        [np.cos(th), 0.0, np.sin(th)],
        [0.0, 1.0, 0.0],
        [-np.sin(th), 0.0, np.cos(th)],
    ], dtype=np.float32)
    return (verts_cam - c) @ R.T + c


def render_side_view(
    verts_cam: np.ndarray,
    faces: np.ndarray,
    out_size: Tuple[int, int] = (420, 560),
    angle_deg: float = 45.0,
    base_color: Tuple[float, float, float] = (0.38, 0.68, 0.92),
    bg_color: Tuple[int, int, int] = (248, 249, 251),
    ssaa: int = 2,
    level_upright: bool = True,
) -> np.ndarray:
    """Render a clean centered studio 3/4 rotated view of the 3D mesh."""
    v = verts_cam.copy()
    if level_upright:
        # Align the mesh's principal vertical axis (head-to-feet) upright to +Y so overhead dome cameras stand straight
        c = v.mean(axis=0, keepdims=True)
        vc = v - c
        _, _, vt = np.linalg.svd(vc, full_matrices=False)
        axis = vt[0]  # longest body axis
        if axis[1] < 0:
            axis = -axis
        target = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cross = np.cross(axis, target)
        sin_a = float(np.linalg.norm(cross))
        cos_a = float(np.dot(axis, target))
        if sin_a > 1e-4:
            k = cross / sin_a
            Kmat = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float32)
            R_up = np.eye(3, dtype=np.float32) + sin_a * Kmat + (1.0 - cos_a) * (Kmat @ Kmat)
            v = vc @ R_up.T + c
    vr = rotate_mesh_y(v, angle_deg=angle_deg)
    # Center mesh in front of a synthetic studio camera
    vmin, vmax = vr.min(axis=0), vr.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = np.maximum(vmax - vmin, 1e-4)
    vr_centered = vr - center[None, :]
    w, h = out_size
    f = max(w, h) * 2.2
    dist = max(extent[0] / (w * 0.78), extent[1] / (h * 0.84)) * f + 0.5 * extent[2]
    vr_centered[:, 2] += dist
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    dummy = np.zeros((h, w, 3), dtype=np.uint8)
    return render_mesh_overlay(
        dummy, vr_centered, faces, K,
        out_size=out_size, base_color=base_color, alpha=1.0, ssaa=ssaa, bg_color=bg_color,
    )

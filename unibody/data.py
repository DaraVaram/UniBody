"""The inputs UniBody sees: one body crop and two hand crops per person, cut from the photo.

One crop function is used everywhere (training and every evaluation): `crop_square`. It follows the upstream
pixel convention (crop pixel k samples source x = cx + (k - r/2) * s / r, exactly cv2.warpAffine with the upstream
warp matrix) and averages over the source footprint when the crop is a down-sampling (s > r), so a 1500 px person
and a 300 px person give equally clean 256 px inputs. Up-sampling is plain bilinear, as upstream.

Geometry (identical to the Fast SAM 3D Body pipeline, so the student gets exactly the baseline's inputs):
  body crop : square, side 1.25 * max(h, w / 0.75) around the person box            (GetBBoxCenterScale + TopdownAffine)
  hand crops: square, side 1.2 * (w + h) / 6 around the detector's wrist keypoint   (_get_hand_box_from_yolo_pose +
              padding 0.9 + aspect fix); if the wrist confidence is <= 0.3 the box sits at the person-box centre,
              as upstream. The left crop is cut from the mirrored image (upstream convention).
"""
import math
import os

import cv2
import numpy as np

L_WRIST, R_WRIST = 9, 10  # COCO-17


# ----------------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------------
def body_square(box):
    """(cx, cy, side) of the upstream body crop for a person box (x1, y1, x2, y2)."""
    w, h = float(box[2] - box[0]), float(box[3] - box[1])
    return 0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3]), 1.25 * max(h, w / 0.75)


def hand_squares(box, kps17, min_wrist_conf=0.3, hand_box_scale=3.0):
    """[(cx, cy, side), (cx, cy, side)] of the upstream left / right hand crops (unmirrored image coordinates)."""
    w, h = float(box[2] - box[0]), float(box[3] - box[1])
    side = 1.2 * (w + h) / 2.0 / hand_box_scale
    bcx, bcy = 0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3])
    out = []
    for j in (L_WRIST, R_WRIST):
        if float(kps17[j, 2]) > min_wrist_conf:
            out.append((float(kps17[j, 0]), float(kps17[j, 1]), side))
        else:
            out.append((bcx, bcy, side))
    return out


def hand_eligible(box, kps17, min_wrist_conf=0.3, min_side=64.0):
    """(left, right): can the teacher's hand decoder be used for this hand at all? Its crop must be larger than
    64 px (the size criterion of the teacher's fusion; smaller hands always keep the body decoder's estimate) and
    the wrist must have been detected (otherwise upstream centres the hand crop on the body, not on a hand).
    Both are known before any network runs."""
    w, h = float(box[2] - box[0]), float(box[3] - box[1])
    big = 1.2 * (w + h) / 2.0 / 3.0 > min_side
    return tuple(bool(big and float(kps17[j, 2]) > min_wrist_conf) for j in (L_WRIST, R_WRIST))


LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))  # COCO-17 arms and legs
TORSO = (5, 6, 12, 11)  # shoulders and hips, in polygon order


def skeleton_keep(kps17, box, cx, cy, s, G, K, min_conf=0.3, ss=4, mode="skeleton", g=None):
    """Which K cells of the G x G token grid over the body square (cx, cy, s) to keep: the K cells closest to the
    detector's skeleton (limb segments, torso polygon, face keypoints; keypoints with confidence <= min_conf are
    ignored). If the detector gave no usable keypoint the person box's vertical axis stands in for the skeleton.
    Returns ascending row-major indices [K] (int64). Controls: mode "random" (K random cells; needs g) and "box"
    (the K cells closest to the box's vertical axis)."""
    if K >= G * G:
        return np.arange(G * G, dtype=np.int64)
    if mode == "random":
        return np.sort(g.permutation(G * G)[:K]).astype(np.int64)
    n = G * ss
    a = n / s
    pts = (np.asarray(kps17[:, :2], np.float64) - np.array([cx - s / 2.0, cy - s / 2.0])) * a - 0.5
    ok = np.asarray(kps17[:, 2]) > min_conf
    canvas = np.zeros((n, n), np.uint8)
    P = [(int(round(float(x))), int(round(float(y)))) for x, y in np.clip(pts, -4 * n, 4 * n)]
    if mode == "skeleton":
        for i, j in LIMBS:
            if ok[i] and ok[j]:
                cv2.line(canvas, P[i], P[j], 1, 1)
        t = [P[k] for k in TORSO if ok[k]]
        if len(t) >= 3:
            cv2.fillConvexPoly(canvas, np.array(t, np.int32), 1)
        elif len(t) == 2:
            cv2.line(canvas, t[0], t[1], 1, 1)
        if ok[0] and ok[5] and ok[6]:  # neck: nose to the middle of the shoulders
            cv2.line(canvas, P[0], ((P[5][0] + P[6][0]) // 2, (P[5][1] + P[6][1]) // 2), 1, 1)
        for k in range(17):
            if ok[k]:
                cv2.circle(canvas, P[k], 0, 1, -1)
    if not canvas.any():
        x = int(round((0.5 * (box[0] + box[2]) - (cx - s / 2.0)) * a - 0.5))
        y0 = int(round((box[1] - (cy - s / 2.0)) * a - 0.5))
        y1 = int(round((box[3] - (cy - s / 2.0)) * a - 0.5))
        cv2.line(canvas, (x, y0), (x, y1), 1, 1)
        if not canvas.any():
            canvas[n // 2, n // 2] = 1
    dist = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, 3)
    cell = dist.reshape(G, ss, G, ss).mean(axis=(1, 3)).ravel()
    return np.sort(np.argsort(cell, kind="stable")[:K]).astype(np.int64)


# UNIBODY_MAX_SS=1 (environment; FHMR_MAX_SS, the research code's name for it, still works): plain bilinear
# down-sampling, exactly as upstream's pre-processing does it, instead of the area average. A test switch; UniBody
# was trained with the default.
MAX_SS = int(os.environ.get("UNIBODY_MAX_SS") or os.environ.get("FHMR_MAX_SS", "8"))


def crop_square(img, cx, cy, s, r, mirror=False, max_ss=None):
    """r x r crop (uint8 HxWx3 in, r x r x 3 out) of the square of side s centred at (cx, cy).

    mirror=True returns the crop of the horizontally mirrored image around the mirrored centre (W - 1 - cx),
    i.e. exactly what upstream feeds for a left hand, without materialising the mirrored image."""
    m = int(min(MAX_SS if max_ss is None else max_ss, max(1, math.ceil(s / r - 1e-6))))  # integer super-sampling factor
    R = r * m
    a = R / s
    c0 = (r / 2.0 + 0.5) * m - 0.5
    if mirror:
        M = np.array([[-a, 0.0, c0 + cx * a], [0.0, a, c0 - cy * a]], dtype=np.float64)
    else:
        M = np.array([[a, 0.0, c0 - cx * a], [0.0, a, c0 - cy * a]], dtype=np.float64)
    out = cv2.warpAffine(img, M, (R, R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if m > 1:
        out = cv2.resize(out, (r, r), interpolation=cv2.INTER_AREA)
    return out


def affine_for(cx, cy, s, r):
    """Upstream `affine_trans` (image px -> crop px) of that crop."""
    a = r / s
    return np.array([[a, 0.0, r / 2.0 - cx * a], [0.0, a, r / 2.0 - cy * a]], dtype=np.float32)


def color_jitter(crops, g, amp):
    """Same brightness / contrast / saturation change for all crops of one sample (uint8 in/out)."""
    b = 1.0 + g.uniform(-amp, amp)
    c = 1.0 + g.uniform(-amp, amp)
    sat = 1.0 + g.uniform(-amp, amp)
    out = []
    for x in crops:
        x = x.astype(np.float32) * b
        mean = x.mean()
        x = (x - mean) * c + mean
        gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        x = (x - gray[..., None]) * sat + gray[..., None]
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out


def build_sample(img_rgb, box, kps17, r_body, r_hand, g=None, aug=None, fovea_gate=False, teacher_res=0,
                 teacher_hands=False, k_body=0, keep_mode="skeleton", max_ss=None):
    """Crops + batch fields for one person. `g` (numpy Generator) and `aug` (dict) switch augmentation on.
    fovea_gate: a hand whose crop the teacher's hand decoder cannot use (hand_eligible) gets an empty fovea.
    teacher_res > 0 (feature distillation): also the same squares at the teacher's resolution, with the same
    augmentation: tb_img (body) and, with teacher_hands, tl_img / tr_img (hands; left mirrored, like lh_img).
    k_body > 0: only k_body of the body crop's (r_body / 16)^2 tokens are used, see skeleton_keep (b_keep).
    max_ss: crop_square's down-sampling (None: the default, area average; 1: plain bilinear, as upstream).
    Returns a dict of numpy arrays; images are uint8 CHW."""
    H, W = img_rgb.shape[:2]
    cx, cy, s = body_square(box)
    hands = hand_squares(box, kps17)
    ok = hand_eligible(box, kps17)
    if g is not None and aug:
        ds = math.exp(g.uniform(-aug["box_scale"], aug["box_scale"]))
        cx += s * g.uniform(-aug["box_shift"], aug["box_shift"])
        cy += s * g.uniform(-aug["box_shift"], aug["box_shift"])
        s *= ds
        hj = []
        for (hx, hy, hs) in hands:
            hs2 = hs * math.exp(g.uniform(-aug["hand_scale"], aug["hand_scale"]))
            hj.append((hx + hs * g.uniform(-aug["hand_shift"], aug["hand_shift"]),
                       hy + hs * g.uniform(-aug["hand_shift"], aug["hand_shift"]), hs2))
        hands = hj
    crops = [crop_square(img_rgb, cx, cy, s, r_body, max_ss=max_ss)]
    out = {
        "b_affine_trans": affine_for(cx, cy, s, r_body),
        "b_img_size": np.array([r_body, r_body], np.float32),
        "b_ori_img_size": np.array([W, H], np.float32),
        "b_bbox_center": np.array([cx, cy], np.float32),
        "b_bbox_scale": np.array([s, s], np.float32),
        "b_bbox": np.array([cx - s / 2.5, cy - s / 2.5, cx + s / 2.5, cy + s / 2.5], np.float32),
    }
    if k_body > 0:
        out["b_keep"] = skeleton_keep(kps17, box, cx, cy, s, r_body // 16, k_body, mode=keep_mode,
                                      g=g if g is not None else np.random.default_rng(0))
    if r_hand > 0:
        (lx, ly, ls), (rx, ry, rs) = hands
        crops.append(crop_square(img_rgb, lx, ly, ls, r_hand, mirror=True, max_ss=max_ss))
        crops.append(crop_square(img_rgb, rx, ry, rs, r_hand, max_ss=max_ss))
        out["lh_affine_trans"] = affine_for(W - 1.0 - lx, ly, ls, r_hand)  # on the mirrored image, as upstream
        out["rh_affine_trans"] = affine_for(rx, ry, rs, r_hand)
        out["lh_img_size"] = out["rh_img_size"] = np.array([r_hand, r_hand], np.float32)
    n_student = len(crops)
    if teacher_res > 0:
        crops.append(crop_square(img_rgb, cx, cy, s, teacher_res))
        if teacher_hands and r_hand > 0:
            crops.append(crop_square(img_rgb, lx, ly, ls, teacher_res, mirror=True))
            crops.append(crop_square(img_rgb, rx, ry, rs, teacher_res))
    if g is not None and aug and aug.get("color", 0) > 0:
        crops = color_jitter(crops, g, aug["color"])
    for key, c in zip(("tb_img", "tl_img", "tr_img"), crops[n_student:]):
        out[key] = np.ascontiguousarray(c.transpose(2, 0, 1))
    out["b_img"] = np.ascontiguousarray(crops[0].transpose(2, 0, 1))
    if r_hand > 0:
        if fovea_gate:
            crops[1] = crops[1] if ok[0] else np.zeros_like(crops[1])
            crops[2] = crops[2] if ok[1] else np.zeros_like(crops[2])
        out["lh_img"] = np.ascontiguousarray(crops[1].transpose(2, 0, 1))
        out["rh_img"] = np.ascontiguousarray(crops[2].transpose(2, 0, 1))
    out["hand_ok"] = np.array(ok, np.float32)
    side = hand_squares(box, kps17)[0][2]  # the un-jittered hand crop's side in image pixels (both hands)
    out["hand_px"] = np.array([side, side], np.float32)
    return out


def pack(b, pref, dev):
    """Collated sample fields with prefix `pref` -> the [B, 1, ...] dict FoveaWholeBody.forward_split expects."""
    d = {
        "img": b[f"{pref}_img"].to(dev, non_blocking=True).float().div_(255.0).unsqueeze(1),
        "affine_trans": b[f"{pref}_affine_trans"].to(dev, non_blocking=True).unsqueeze(1),
        "img_size": b[f"{pref}_img_size"].to(dev, non_blocking=True).unsqueeze(1),
        "cam_int": b["cam_int"].to(dev, non_blocking=True),
    }
    if pref == "b":
        for k in ("ori_img_size", "bbox_center", "bbox_scale", "bbox"):
            d[k] = b[f"b_{k}"].to(dev, non_blocking=True).unsqueeze(1)
        if "b_keep" in b:
            d["keep"] = b["b_keep"].to(dev, non_blocking=True)
        if "hand_px" in b:
            d["hand_px"] = b["hand_px"].to(dev, non_blocking=True)
    else:  # only img / affine_trans / img_size are read for the hand crops; the rest mirrors the body fields
        for k in ("ori_img_size", "bbox_center", "bbox_scale", "bbox"):
            d[k] = b[f"b_{k}"].to(dev, non_blocking=True).unsqueeze(1)
    return d

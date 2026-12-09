"""UniBody on one photo: find the people, recover a 3D body mesh with hands for each, save the meshes and an overlay.

    python demo.py --image assets/examples/skateboard.jpg

Writes <out>/<name>_unibody.npz (meshes in camera space, keypoints, camera) and <name>_overlay.jpg, and prints the
time per call. See README.md for the checkpoints it needs.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def cpu_mode():
    """The upstream code asks for "cuda" in a few places. Map every such request to the CPU (slow; for checks only).
    fp32 on the CPU instead of bf16 on a GPU changes the meshes by float noise."""
    os.environ["GPU_HAND_PREP"] = "0"
    torch.cuda.synchronize = lambda *a, **k: None
    torch.Tensor.cuda = lambda self, *a, **k: self
    to = torch.Tensor.to

    def cpu(x):
        cuda = (isinstance(x, str) and x.startswith("cuda")) or (isinstance(x, torch.device) and x.type == "cuda")
        return "cpu" if cuda else x

    def to_cpu(self, *a, **k):
        a = tuple(cpu(x) for x in a)
        if "device" in k:
            k["device"] = cpu(k["device"])
        return to(self, *a, **k)

    torch.Tensor.to = to_cpu


def detect(img_bgr, yolo_path, conf, device):
    """Person boxes [N, 4] (x1, y1, x2, y2) and COCO-17 keypoints [N, 17, 3] (x, y, confidence), largest first."""
    from ultralytics import YOLO

    r = YOLO(yolo_path).predict(img_bgr, verbose=False, conf=conf, device=device)[0]
    if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
        return np.zeros((0, 4), np.float32), np.zeros((0, 17, 3), np.float32)
    boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
    kps = r.keypoints.data.cpu().numpy().astype(np.float32)
    order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return boxes[order], kps[order]


def people(n):
    return f"{n} person" if n == 1 else f"{n} people"


def default_K(W, H):
    """Pinhole camera with focal length = image diagonal and the principal point at the centre (no EXIF needed)."""
    f = float(np.sqrt(W * W + H * H))
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]], np.float32)


def overlay(img_rgb, verts, faces, K):
    """All meshes drawn over the photo, next to the photo."""
    from kac.mesh_render import render_mesh_overlay

    n, v = verts.shape[:2]
    allf = np.concatenate([faces + i * v for i in range(n)])
    H, W = img_rgb.shape[:2]
    over = render_mesh_overlay(img_rgb, verts.reshape(-1, 3), allf, K, crop_box=(0, 0, W, H), out_size=(W, H))
    return np.concatenate([img_rgb, over], 1)


def compile_fast(st):
    """The paper's benchmark mode: torch.compile on the encoder pass, the body decoder (bf16) and the slim MHR."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    st.fovea._encode_vit_joint = torch.compile(st.fovea._encode_vit_joint, mode="default", dynamic=False)
    st.model.decoder.apply_compile(mode="default", dtype=torch.bfloat16)
    st.fovea._slim_mhr = torch.compile(st.fovea._slim_mhr, mode="default")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--unibody", default=f"{ROOT}/checkpoints/unibody.pt", help="UniBody checkpoint (.pt)")
    ap.add_argument("--sam3db", default=None,
                    help="SAM 3D Body checkpoint folder (model.ckpt, assets/mhr_model.pt); "
                         "default $UNIBODY_SAM3DB or checkpoints/sam-3d-body-dinov3")
    ap.add_argument("--yolo", default=f"{ROOT}/checkpoints/yolo11m-pose.pt", help="YOLO11 pose detector")
    ap.add_argument("--out", default=f"{ROOT}/outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--conf", type=float, default=0.5, help="person detection threshold")
    ap.add_argument("--max-people", type=int, default=16)
    ap.add_argument("--runs", type=int, default=20, help="timed calls after warm-up (GPU only)")
    ap.add_argument("--fast", action="store_true", help="torch.compile + bf16 decoder, as in the paper's timings")
    ap.add_argument("--verbose", action="store_true", help="keep the upstream loaders' warnings")
    a = ap.parse_args()

    if not a.verbose:  # SAM 3D Body's loader lists the MHR buffers it loads from a separate file; DINOv3 an unused kwarg
        import logging
        for name in ("sam_3d_body", "dinov3"):
            logging.getLogger(name).setLevel(logging.ERROR)

    if a.sam3db:
        os.environ["UNIBODY_SAM3DB"] = os.path.abspath(a.sam3db)
    if a.device == "cpu":
        cpu_mode()
    import kac  # sets the inference flags and puts the bundled sam_3d_body on the path; before any sam_3d_body import
    for path, what in ((a.unibody, "UniBody checkpoint"), (a.yolo, "YOLO11 pose checkpoint"),
                       (f"{kac.CKPT}/model.ckpt", "SAM 3D Body checkpoint"),
                       (f"{kac.CKPT}/assets/mhr_model.pt", "MHR body model")):
        if not os.path.isfile(path):
            sys.exit(f"missing {what}: {path} (see README.md)")

    img_bgr = cv2.imread(a.image)
    if img_bgr is None:
        sys.exit(f"cannot read {a.image}")
    img_rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    H, W = img_rgb.shape[:2]
    boxes, kps = detect(img_bgr, a.yolo, a.conf, a.device)
    boxes, kps = boxes[:a.max_people], kps[:a.max_people]
    print(f"{a.image}: {W}x{H}, {people(len(boxes))}")
    if not len(boxes):
        return
    K = default_K(W, H)

    from fhmr.predict import Student

    t = time.time()
    st = Student(a.unibody, dev=a.device, pair_hands=True)
    if a.fast:
        compile_fast(st)
    print(f"model loaded in {time.time() - t:.1f} s on {a.device}")

    t = time.perf_counter()
    ss = [st.sample(img_rgb, boxes[i], kps[i], K) for i in range(len(boxes))]
    batch = {k: torch.from_numpy(np.stack([s[k] for s in ss])) for k in ss[0]}
    crop_ms = (time.perf_counter() - t) * 1000
    with torch.inference_mode():
        out = st.forward(batch)
        if a.device != "cpu":
            for _ in range(3):  # warm-up (compilation with --fast)
                st.forward(batch)
            ms = []
            for _ in range(a.runs):
                torch.cuda.synchronize()
                t = time.perf_counter()
                st.forward(batch)
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t) * 1000)
            print(f"network: {np.median(ms):.1f} ms per call for {people(len(boxes))} (median of {a.runs}, "
                  f"{torch.cuda.get_device_name()}{', --fast' if a.fast else ''}); crops on the CPU: {crop_ms:.1f} ms")

    f32 = lambda x: x.detach().float().cpu().numpy()  # noqa: E731
    verts = f32(out["pred_vertices"]) + f32(out["pred_cam_t"])[:, None]
    faces = st.model.head_pose.faces.detach().cpu().numpy().astype(np.int32)
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.image))[0]
    np.savez_compressed(f"{a.out}/{name}_unibody.npz", verts=verts, faces=faces, cam_t=f32(out["pred_cam_t"]),
                        keypoints_3d=f32(out["pred_keypoints_3d"]), keypoints_2d=f32(out["pred_keypoints_2d"]),
                        boxes=boxes, kps17=kps, K=K)
    cv2.imwrite(f"{a.out}/{name}_overlay.jpg", overlay(img_rgb, verts, faces, K)[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"saved {a.out}/{name}_unibody.npz ({people(verts.shape[0])}, {verts.shape[1]} vertices each) "
          f"and {a.out}/{name}_overlay.jpg")


if __name__ == "__main__":
    main()

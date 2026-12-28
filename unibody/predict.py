"""The public API: the people in a photo (detect_people), a default camera (default_K) and UniBody itself."""
import os

import numpy as np
import torch

from unibody.data import build_sample, pack


def _no_compile():
    os.environ["USE_COMPILE"] = "0"
    os.environ["USE_COMPILE_BACKBONE"] = "0"


def detect_people(img_bgr, yolo_path, conf=0.5, device="cuda"):
    """Person boxes [N, 4] (x1, y1, x2, y2) and COCO-17 keypoints [N, 17, 3] (x, y, confidence), largest first,
    from the YOLO11 pose checkpoint at `yolo_path`. img_bgr: the photo as cv2.imread returns it."""
    from ultralytics import YOLO

    r = YOLO(yolo_path).predict(img_bgr, verbose=False, conf=conf, device=device)[0]
    if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
        return np.zeros((0, 4), np.float32), np.zeros((0, 17, 3), np.float32)
    boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
    kps = r.keypoints.data.cpu().numpy().astype(np.float32)
    order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return boxes[order], kps[order]


def default_K(W, H):
    """Pinhole camera with focal length = image diagonal and the principal point at the centre (no EXIF needed)."""
    f = float(np.sqrt(W * W + H * H))
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]], np.float32)


class UniBody:
    """UniBody: one pass of the shared encoder and the body decoder over a body crop and two hand crops per person.
    Inputs are cut with unibody.data.build_sample, the function UniBody was trained with. `pair_hands` encodes both
    hand crops in one encoder call (the same arithmetic, faster); the paper's timings use it.
    `trt_encoder` enables a locally built TensorRT plan for single-person CUDA inference with paired hands."""

    def __init__(self, ckpt, dev="cuda", exit_after=0, pair_hands=False, *, trt_encoder=None):
        if trt_encoder is not None:
            from unibody.accelerate import tensorrt, use_tensorrt_encoder

            if torch.device(dev).type != "cuda" or not pair_hands:
                raise ValueError("TensorRT requires CUDA and pair_hands=True")
            tensorrt()

        from unibody.fovea import load_fovea_ckpt, prune_decoder_layers
        from unibody.model import load_model

        _no_compile()
        model, _ = load_model(dev)
        fovea, _, cfg = load_fovea_ckpt(model, ckpt, device=dev, merge_lora=True)
        if exit_after:
            # The same weights, left after the first `exit_after` decoder layers. With 3 this is the prediction after
            # layer 2, one of the intermediate predictions UniBody was trained to make (no retraining).
            assert 0 < exit_after < len(model.decoder.layers), "exit_after: fewer layers than the checkpoint has"
            interm = cfg.parsed_interm_layers()
            interm = {0, 1, 2} if interm is None else interm  # None is upstream's default
            prune_decoder_layers(model, exit_after, first=True)
            cfg.dec_layers, cfg.dec_first = exit_after, True
            cfg.interm_layers = ",".join(str(i) for i in sorted(interm) if i < exit_after - 1) or "none"
        model.decoder_hand = model.head_pose_hand = model.head_camera_hand = model.ray_cond_emb_hand = None
        fovea.enable_slim_mhr(model)
        fovea.eval()
        fovea.enc_pair_hands = bool(pair_hands)
        self.model, self.fovea, self.cfg, self.dev = model, fovea, cfg, dev
        self.r_body, self.r_hand = cfg.r_body, (cfg.r_hand if cfg.mode != "body" else 0)
        self.tag = (os.path.splitext(os.path.basename(ckpt))[0] + (f"_exit{exit_after}" if exit_after else "")
                    + ("_pair" if pair_hands else ""))
        if trt_encoder is not None:
            use_tensorrt_encoder(self, trt_encoder, ckpt)

    def sample(self, img_rgb, box, kps17, K):
        """numpy fields of one person (run in data-loader workers)."""
        s = build_sample(img_rgb, np.asarray(box, np.float32), np.asarray(kps17, np.float32), self.r_body, self.r_hand,
                         fovea_gate=getattr(self.cfg, "fovea_gate", False), k_body=getattr(self.cfg, "k_body", 0),
                         keep_mode=getattr(self.cfg, "keep_mode", "skeleton"),
                         max_ss=(getattr(self.cfg, "max_ss", 0) or None))
        s["cam_int"] = np.asarray(K, np.float32).reshape(3, 3)
        return s

    @torch.no_grad()
    def forward(self, b):
        """b: collated `sample` dicts -> output dict for the batch."""
        if getattr(self.fovea, "_trt_encoder", None) is not None and b["b_img"].shape[0] != 1:
            raise ValueError("TensorRT encoder requires a single person")
        bb = pack(b, "b", self.dev)
        bl = pack(b, "lh", self.dev) if self.r_hand else None
        br = pack(b, "rh", self.dev) if self.r_hand else None
        if getattr(self.cfg, "hand_fusion", False) and "hand_ok" in b:
            bb["hand_ok"] = b["hand_ok"].to(self.dev)  # hands whose crop is too small are never accepted (input-side rule)
        return self.fovea.forward_split(self.model, bb, bl, br)

    def __call__(self, img_rgb, boxes, kps, K):
        boxes, kps = np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(kps, np.float32).reshape(-1, 17, 3)
        ss = [self.sample(img_rgb, boxes[i], kps[i], K) for i in range(len(boxes))]
        return self.forward({k: torch.from_numpy(np.stack([s[k] for s in ss])) for k in ss[0]})


Student = UniBody  # the class's name in the research code

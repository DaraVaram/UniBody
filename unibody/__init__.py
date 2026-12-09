"""UniBody: whole-body 3D human mesh recovery (body and hands) with one decoder, distilled from Fast SAM 3D Body.

    from unibody import UniBody, default_K, detect_people

Importing the package sets the Fast SAM 3D Body inference flags (the "Fast 3DB" setting of the paper's
run_demo.sh) and puts the bundled upstream code on sys.path. Import it before anything from `sam_3d_body`.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = f"{ROOT}/third_party/Fast-SAM-3D-Body"
# The released SAM 3D Body checkpoint (DINOv3-H+), downloaded separately (README): a folder holding model.ckpt and
# assets/mhr_model.pt. UniBody's checkpoint replaces most of its weights but loads on top of it.
BASE, BACKBONE = "dinov3", "dinov3_vith16plus"
CKPT = os.environ.get("UNIBODY_SAM3DB") or f"{ROOT}/checkpoints/sam-3d-body-dinov3"

# Fast 3DB inference setting (run_demo.sh): no 2nd keypoint-prompt pass, interm. predictions only at body
# decoder layers 0,1,2 (+ last), MHR pose correctives off, 512x512 crops, fp32 decoder, no
# torch.compile. MOMENTUM_ENABLED=0 -> the TorchScript MHR model (no pymomentum).
FAST3DB_ENV = dict(
    MOMENTUM_ENABLED="0",
    MHR_NO_CORRECTIVES="1",
    SKIP_KEYPOINT_PROMPT="1",
    BODY_INTERM_PRED_LAYERS="0,1,2",
    HAND_INTERM_PRED_LAYERS="0,1",
    KEYPOINT_PROMPT_INTERM_INTERVAL="999",
    IMG_SIZE="512",
    LAYER_DTYPE="fp32",
    GPU_HAND_PREP="1",
    DEBUG_NAN="0",
    USE_COMPILE="0",
    USE_COMPILE_BACKBONE="0",
    MHR_USE_CUDA_GRAPH="0",
    PYTHONWARNINGS="ignore",
)
for _k, _v in FAST3DB_ENV.items():
    os.environ.setdefault(_k, _v)

# Containers often report every host CPU: cap the BLAS threads (override with UNIBODY_THREADS; KAC_THREADS, the
# research code's name for it, still works).
_nthreads = os.environ.get("UNIBODY_THREADS") or os.environ.get("KAC_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, _nthreads)

if REPO not in sys.path:
    sys.path.insert(0, REPO)

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

# The public API. Imported after the flags above; nothing from sam_3d_body is imported until a model is built.
from unibody.predict import UniBody, default_K, detect_people  # noqa: E402

__all__ = ["UniBody", "default_K", "detect_people"]

# UniBody: inference code (private, pre-release)

Code to run UniBody, from *One Decoder Is Enough: Label-Free Acceleration of SAM 3D Body*: a whole-body 3D human
mesh (body and hands) for every person in a photo, from one pass of a single encoder and one decoder.

This repository holds code only. No model weights are in it, and none should be committed: `.gitignore` blocks
`checkpoints/` and every `*.pt` / `*.ckpt` file.

## Setup

Python 3.12 and a CUDA GPU (CPU works too, slowly, for checks).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # the build for your CUDA, see pytorch.org
pip install -r requirements.txt
```

On a server without a display, `import cv2` then fails with `libGL.so.1: cannot open shared object file`: the
detector package pulls in OpenCV's desktop build. Nothing here opens a window, so swap it for the headless build of
the same version:

```bash
V=$(pip show opencv-python | sed -n 's/^Version: //p')
pip uninstall -y opencv-python && pip install "opencv-python-headless==$V"
```

## Checkpoints

Three files go into `checkpoints/` (or pass their paths with the flags shown):

| What | Where it comes from | Flag |
|---|---|---|
| `unibody.pt`, UniBody (1.9 GB) | not public yet | `--unibody` |
| `sam-3d-body-dinov3/` (`model.ckpt`, `assets/mhr_model.pt`, `model_config.yaml`) | Meta's SAM 3D Body on Hugging Face, gated: accept the licence on [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3), then `hf auth login` and `hf download facebook/sam-3d-body-dinov3 --local-dir checkpoints/sam-3d-body-dinov3` | `--sam3db` or `UNIBODY_SAM3DB` |
| `yolo11m-pose.pt`, person detector with keypoints | `wget -P checkpoints https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt` | `--yolo` |

UniBody's checkpoint holds every weight it changed. It is loaded on top of SAM 3D Body, which still supplies the MHR
body model and the unchanged modules. The DINOv3 model code (not its weights) comes through `torch.hub` from
GitHub on first use, or from `~/.cache/torch/hub/facebookresearch_dinov3_main` if present.

## Run

```bash
python demo.py --image photo.jpg
```

It detects the people (YOLO11 pose: boxes and wrist keypoints, which place the hand crops), runs UniBody on all of
them in one batch, and writes to `outputs/`:

- `<name>_unibody.npz`: `verts` [people, 18439, 3] in camera space (metres), `faces`, `cam_t`, `keypoints_3d`,
  `keypoints_2d`, the detections and the camera `K` (focal length = image diagonal, principal point at the centre);
- `<name>_overlay.jpg`: the photo and the meshes drawn over it.

On a GPU it also prints the network time per call. `--fast` adds `torch.compile` and the bf16 decoder, the setting
of the paper's timings (the first calls then take a minute to compile). `--device cpu` runs without a GPU.

## Layout

- `demo.py`: the entry point above.
- `fhmr/`: the crops UniBody sees (`data.py`) and the model wrapper (`predict.py`, class `Student`).
- `kac/`: loading SAM 3D Body and applying UniBody's weights (`fovea.py`), the single-pass whole-body model
  (`fovea.py`, `wholebody.py`), the slimmed MHR head (`slim_mhr.py`), the mesh renderer (`mesh_render.py`).
  `kac/__init__.py` sets the inference flags of Fast SAM 3D Body before anything from `sam_3d_body` is imported.
- `third_party/Fast-SAM-3D-Body/`: the `sam_3d_body` package from Fast SAM 3D Body, unchanged.

The code in `kac/` and `fhmr/` is the research code the paper's results come from, trimmed to what inference uses.
It still carries options that only training used.

## Licences (to settle before going public)

- `third_party/Fast-SAM-3D-Body/sam_3d_body/`: Meta's SAM 3D Body code (every file carries Meta's copyright; SAM
  License, copy in `LICENSE-SAM`) with Fast SAM 3D Body's changes (MIT, `LICENSE`).
- `kac/`, `fhmr/`, `demo.py`: ours; licence not chosen yet.
- UniBody's weights derive from SAM 3D Body's and will be released under the SAM License.
- YOLO11 (ultralytics) is AGPL-3.0; it is installed by the user, not shipped here.

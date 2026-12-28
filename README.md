# UniBody

### One Decoder Is Enough for Label-Free Acceleration of SAM 3D Body

[Dara Varam](https://daravaram.github.io/), Taraneh Aminosharieh Najafi, David Atienza

[Embedded Systems Laboratory (ESL)](https://www.epfl.ch/labs/esl/), École Polytechnique Fédérale de Lausanne (EPFL), Switzerland

<p align="center">
  <a href="https://arxiv.org/abs/2612.24195"><img src="https://img.shields.io/badge/arXiv-2612.24195-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv: 2612.24195"></a>
  &nbsp;
  <a href="https://daravaram.github.io/UniBody">
    <img src="https://img.shields.io/badge/🌐_Project-Page-6A1B9A?style=for-the-badge" alt="Project Page">
  </a>
  &nbsp;
  <a href="https://huggingface.co/DaraV/UniBody">
    <img src="https://img.shields.io/badge/Model-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white" alt="Model on Hugging Face">
  </a>
</p>

<p align="center">
  <img src="assets/teaser.gif" width="100%" alt="The same photo processed by SMPLer-X-B, SAM 3D Body, Fast SAM 3D Body and UniBody: a time bar fills at each method's speed, then each 3D body and hand reconstruction appears. UniBody takes 58 ms per person, against 106 ms for Fast SAM 3D Body and 490 ms for SAM 3D Body.">
</p>

> **One photo, four pipelines.** Each method's time per person on one A100 GPU, as released, and its hand error over
> the whole COCO-WholeBody benchmark. UniBody takes 58 ms per person, against 106 ms for its teacher, Fast SAM 3D
> Body, and 490 ms for SAM 3D Body, with a lower hand error than both. SMPLer-X-B is faster, at more than twice the
> hand error. Replayed 16× slower than real time.

## Abstract

Whole-body 3D human mesh recovery pipelines such as SAM 3D Body have set a strong standard for accurate 3D
reconstruction from a single image. Their accelerated successors have aimed at speeding up this reconstruction without
sacrificing accuracy. However, they remain architecturally bottlenecked: by decoupling body and hand estimation, these
methods encode two high-resolution hand crops per person, decode them separately, and then combine their outputs
through heuristic functions. This per-person branching limits not only the throughput, but also the scaling to
multi-person scenes. We present **UniBody**, a unified, single-decoder design that discards the separate hand decoder
and heuristic fusion, feeding tokens from one body crop and two low-resolution hand crops directly into the body
decoder. UniBody is distilled from Fast SAM 3D Body on unlabeled images and reads around a third of the vision tokens,
while outperforming or matching its teacher within a small pre-defined margin on all metrics and benchmarks. We
demonstrate that single-decoder unification enables aggressive token reductions: UniBody runs **1.8×** faster than
Fast SAM 3D Body for one person and **3.1×** for 16 (**8.9×** and **7.5×** faster than SAM 3D Body). It also needs
**2.3×** less GPU energy per frame than its teacher for one person and **3.3×** for 16, exceeding the corresponding
speedups, and it processes four people for about the energy that its teacher spends on one. No baseline we evaluate is
both more energy-efficient and more accurate.

<p align="center">
  <img src="assets/method.png" width="100%" alt="(a) Fast SAM 3D Body: three 512 px crops, 3,072 vision tokens, a body decoder, a hand decoder and a wrist-fusion step. (b) UniBody: a 448 px body crop and two 160 px hand crops, 984 tokens, one decoder, trained by self-distillation on unlabeled images. (c) Latency and accuracy against throughput.">
</p>

> **(a)** Fast SAM 3D Body encodes a 512² body crop and two 512² hand crops (3,072 tokens), running separate decoders
> for the body and hands and merging their outputs with a heuristic wrist-fusion step. **(b)** Our model encodes a 448²
> body crop and two 160² hand crops (984 tokens). We keep only the body decoder to predict the whole body, including
> the hands, training through self-distillation from **(a)** on unlabeled images. **(c)** On an A100, UniBody is 1.8×
> faster than Fast SAM 3D Body for one person and 3.1× for 16 (top). At about the same error on the EHF dataset, it
> reaches a higher throughput than the pipeline at any crop size, and than the two-decoder pipeline given UniBody's
> crops, before or after the same fine-tuning (bottom).

## Results

All numbers are from the paper, with SAM 3D Body's DINOv3 checkpoint. Times are on one A100 GPU.

| Benchmark | Metric | Fast SAM 3D Body | UniBody |
|---|---|---:|---:|
| EHF | PA-PVE, whole body (mm) ↓ | **29.61** | 29.86 |
| EHF | PA-PVE, hands (mm) ↓ | 10.86 | **10.65** |
| 3DPW | PA-MPJPE (mm) ↓ | 35.95 | **35.85** |
| EMDB | MPJPE (mm) ↓ | **62.38** | 63.03 |
| EMDB | Acceleration error (m/s²) ↓ | 14.08 | **13.08** |
| CMU Panoptic | Hand PA-MPJPE (mm) ↓ | **8.28** | 8.46 |
| COCO-WholeBody | Hand NME (%) ↓ | 31.89 | **29.33** |
| COCO-WholeBody | Body PCK@0.05 (%) ↑ | 82.27 | **82.59** |

On all 20 metrics of the paper, UniBody beats its teacher or matches it within a margin fixed before the evaluation:
the paired 95% bootstrap interval of the difference contains zero, or the difference is below 1 mm for 3D errors,
0.5 points for 2D metrics or 0.5 m/s² for acceleration.

| Cost | SAM 3D Body | Fast SAM 3D Body | UniBody |
|---|---:|---:|---:|
| Vision tokens per person | 3,072 | 3,072 | **984** |
| TFLOPs per person | 5.85 | 5.81 | **1.82** |
| Time, 1 person (ms) | 507 | 101 | **57** |
| Time, 4 people (ms) | 718 | 217 | **89** |
| Time, 16 people (ms) | 1,578 | 675 | **209** |
| Time, 64 people (ms) | 4,983 | 2,521 | **705** |
| Peak memory, 64 people (GB) | 10.1 | 12.5 | **5.8** |

SAM 3D Body runs as released, the other two compiled in bf16 (for UniBody, the demo's `--fast`). These are the paper's
Table II times: one image, with all its people in one call. The per-person times of the animation at the top (490, 106
and 58 ms) come from its comparison of every method as released (Table III).

<p align="center">
  <img src="assets/crowd.gif" width="100%" alt="A rugby line-out photo with 1, then 4, then 16 people, reconstructed by SAM 3D Body, Fast SAM 3D Body and UniBody, with the time per image. At 16 people, UniBody takes 209 ms against 675 ms for Fast SAM 3D Body and 1,578 ms for SAM 3D Body, at the same average error.">
</p>

> **The bigger the crowd, the bigger the gain.** A rugby line-out with 1, 4 and 16 people, everyone in one call. The
> times are the paper's benchmark for that many people (Table II: one A100 GPU, person detection not included),
> replayed 8× slower. The average error is the 2D body keypoint error, in percent of each person's box, over the people
> COCO-WholeBody annotates in this photo. UniBody's stays within 0.2 points of the other two at every crowd size, while
> its lead in time grows with the crowd.

<p align="center">
  <img src="assets/tradeoff.gif" width="100%" alt="Error against time per person on an A100, each method as released, where every point is that method's own 3D reconstruction of the same photo, first the body on EMDB, then the hands on EHF. The region both faster and more accurate than UniBody is empty.">
</p>

> **Against other whole-body methods.** Error against time per person on one A100, each method as released. Every
> point carries that method's own 3D reconstruction of the same photo: the whole body against its error on EMDB, then
> the hand against its error on EHF. The corner that is both faster and more accurate than UniBody stays empty.

Where UniBody trails: the original SAM 3D Body is still more accurate on 3D hands, by 2.3 to 2.6 mm on EHF and
Panoptic. UniBody inherits this from its teacher, which centers each hand crop on the detected wrist rather than on
the hand (see the paper).

## Getting Started

### Installation

Python 3.12 and a CUDA GPU (a CPU works too, slowly). Tested with PyTorch 2.7 to 2.15.

```bash
git clone https://github.com/DaraVaram/UniBody.git
cd UniBody
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # the build for your CUDA, see https://pytorch.org
pip install -r requirements.txt
```

<details>
<summary><code>import cv2</code> fails with <code>libGL.so.1: cannot open shared object file</code> (servers without a display)</summary>

The person detector pulls in OpenCV's desktop build. Nothing here opens a window, so swap it for the headless build
of the same version:

```bash
V=$(pip show opencv-python | sed -n 's/^Version: //p')
pip uninstall -y opencv-python && pip install "opencv-python-headless==$V"
```

</details>

### Checkpoints

UniBody's checkpoint holds every weight it changed and loads on top of Meta's SAM 3D Body, which still supplies the
body model and the unchanged modules, so both are needed. Meta's checkpoint is gated: request access on
[facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) first.

```bash
hf auth login
hf download DaraV/UniBody unibody.pt --local-dir checkpoints
hf download facebook/sam-3d-body-dinov3 --local-dir checkpoints/sam-3d-body-dinov3
wget -P checkpoints https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt
```

```
checkpoints/
├── unibody.pt                # UniBody (1.9 GB)
├── sam-3d-body-dinov3/       # Meta's SAM 3D Body (gated)
│   ├── model.ckpt
│   ├── model_config.yaml
│   └── assets/
│       └── mhr_model.pt      # the Momentum Human Rig body model
└── yolo11m-pose.pt           # YOLO11 pose detector: finds the people and their wrists
```

To keep them elsewhere, pass `--unibody`, `--sam3db` (or set `UNIBODY_SAM3DB`) and `--yolo`. The DINOv3 model code
(not its weights) is fetched from GitHub by `torch.hub` on first use.

### Demo

```bash
python demo.py --image assets/examples/skateboard.jpg
python demo.py --image assets/examples/rugby.jpg --conf 0.3      # 16 people, in one batch
```

The demo finds the people (YOLO11 pose: a box and the wrists for each), runs UniBody on all of them in one batch, and
writes to `outputs/`:

- `<name>_unibody.npz`: a mesh for everyone in the photo (`verts`, [people, 18439, 3], in meters, in camera space),
  the `faces`, the 3D and 2D keypoints, the detections and the camera `K` (focal length = image diagonal, principal
  point at the center);
- `<name>_overlay.jpg`: the photo with the meshes drawn over it.

<p align="center">
  <img src="assets/demo_output.jpg" width="100%" alt="The rugby photo and, next to it, the same photo with a 3D body mesh drawn over each of the 16 players.">
</p>

On a GPU, the demo also prints the network time per call. `--fast` compiles the model and runs the decoder in bf16,
the setting of the paper's timings (the first calls then take about a minute). `--device cpu` runs without a GPU.
`python demo.py --help` lists the other options.

### Optional TensorRT encoder

The released 448/160 DINOv3 H+ checkpoint supports a single-person FP16 TensorRT encoder with TensorRT 10.16.
It combines the linear projections for the body and both hand crops while keeping their attention separate.
The original crop geometry, decoder and outputs are used. With `--fast`, PyTorch still compiles the decoder and slim MHR.

Install the TensorRT 10.16 Python bindings and CUDA runtime for your GPU (tested with TensorRT 10.16.1.11,
PyTorch 2.10.0+cu128 and an RTX 4060 Laptop GPU). Build locally from the UniBody checkpoint:

```bash
python -m unibody.build_trt_encoder checkpoints/unibody.pt checkpoints/encoder-fp16.plan
python demo.py --image assets/examples/skateboard.jpg --max-people 1 --fast \
    --trt-encoder checkpoints/encoder-fp16.plan
```

The plan was about 1.57 GiB on the tested GPU. Keep its adjacent `.plan.json` file with it. The loader checks the
plan, checkpoint, crop layout and TensorRT version. Rebuild after changing the checkpoint, TensorRT version or
target GPU. Only load plans you built or trust. The Python API uses
`UniBody(checkpoint, dev="cuda", pair_hands=True, trt_encoder=plan_path)`. Run one person at a time on the CUDA
stream that created the model. The original PyTorch path remains the default for CPU and batches of people.

### Python

Run from the repository root. Any person detector works: UniBody needs a box and the COCO-17 keypoints for each
person, and uses the wrists to place the hand crops. Here `detect_people`, the demo's YOLO11, provides them:

```python
import cv2
import torch

from unibody import UniBody, default_K, detect_people  # sets SAM 3D Body's inference flags: import before sam_3d_body

img_bgr = cv2.imread("assets/examples/skateboard.jpg")
img_rgb = img_bgr[:, :, ::-1].copy()
boxes, kps17 = detect_people(img_bgr, "checkpoints/yolo11m-pose.pt", conf=0.5, device="cuda")  # [N, 4], [N, 17, 3]

model = UniBody("checkpoints/unibody.pt", dev="cuda", pair_hands=True)
with torch.inference_mode():
    out = model(img_rgb, boxes, kps17, default_K(img_rgb.shape[1], img_rgb.shape[0]))
verts = out["pred_vertices"] + out["pred_cam_t"][:, None]  # [N, 18439, 3], camera space, meters
faces = model.model.head_pose.faces                         # MHR triangles
```

`default_K` assumes a focal length equal to the image diagonal. Pass your own intrinsics if you know them.

### Repository Layout

```
LICENSE                         # MIT, for demo.py and unibody/ (see License below)
demo.py                         # the demo above
unibody/                        # the package: from unibody import UniBody, default_K, detect_people
├── predict.py                  #   UniBody (the model wrapper), detect_people (YOLO11 pose) and default_K
├── data.py                     #   the crops UniBody reads: a body crop and two hand crops per person
├── fovea.py                    #   the single-decoder model and the loader of UniBody's weights
├── model.py                    #   loading SAM 3D Body, on top of which UniBody's weights load
├── slim_mhr.py                 #   the MHR body model reduced to its 70 keypoints, for the intermediate layers
├── wholebody.py                #   hand keypoint indices and LoRA layers
└── mesh_render.py              #   the mesh renderer of the demo's overlay
third_party/Fast-SAM-3D-Body/   # the sam_3d_body package of Fast SAM 3D Body, unchanged
assets/                         # the figures of this page and two example photos
```

`unibody/` is the research code the paper's results come from, trimmed to inference. Some options in it were only
used in training and ablations.

## Citation

If you use UniBody, please cite the paper:

```bibtex
@misc{varam2026unibody,
  title         = {{UniBody}: One Decoder Is Enough for Label-Free Acceleration of {SAM} {3D} {Body}},
  author        = {Varam, Dara and Aminosharieh Najafi, Taraneh and Atienza, David},
  year          = {2026},
  eprint        = {2612.24195},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.24195}
}
```

<details>
<summary>SAM 3D Body and Fast SAM 3D Body, on which UniBody is built</summary>

```bibtex
@inproceedings{yang2026sam,
  title     = {{SAM 3D Body}: Robust Full-Body Human Mesh Recovery},
  author    = {Yang, Xitong and Kukreja, Devansh and Pinkus, Don and Sagar, Anushka and Fan, Taosha and Park, Jinhyung and Shin, Soyong and Cao, Jinkun and Liu, Jiawei and Ugrinovic, Nicol{\'a}s and others},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7209--7219},
  year      = {2026}
}

@inproceedings{yang2026fast,
  title        = {Fast {SAM 3D Body}: Accelerating {SAM 3D Body} for Real-Time Full-Body Human Mesh Recovery},
  author       = {Yang, Timing and He, Sicheng and Jing, Hongyi and Yang, Jiawei and Liu, Zhijian and Zou, Chuhang and Wang, Yue},
  booktitle    = {European Conference on Computer Vision},
  pages        = {262--279},
  year         = {2026},
  organization = {Springer}
}
```

</details>

## License

- **Code.** `demo.py` and `unibody/` are under the [MIT License](LICENSE), except two functions adapted from Meta's
  SAM 3D Body code, which stay under the SAM License and are marked in the code: `_run_unified_body_decoder` in
  `unibody/fovea.py` and `head_pose_slim_forward` in `unibody/slim_mhr.py`. The MIT License covers neither the
  weights nor `third_party/`.
- **Weights.** UniBody's weights are fine-tuned from Meta's SAM 3D Body checkpoint, whose encoder derives from Meta's
  DINOv3. They are released on [Hugging Face](https://huggingface.co/DaraV/UniBody) under the same
  [SAM License](third_party/Fast-SAM-3D-Body/LICENSE-SAM) and, for that reason, the
  [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), with a copy of each. Anyone who
  redistributes them, or a model derived from them, must do so under both licenses with a copy of each. Section 1.b.v
  of both applies to every use: "You agree not to use, or permit others to use, SAM Materials for any activities
  subject to the International Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including
  those related to military or warfare purposes, nuclear industries or applications, espionage, or the development or
  use of guns or illegal weapons." (The DINOv3 License says "DINO Materials".)
- **`third_party/Fast-SAM-3D-Body/`.** The `sam_3d_body` package of
  [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body), copied unchanged (commit `d72aa36`): Meta's SAM
  3D Body code, under the SAM License (`LICENSE-SAM`), with Fast SAM 3D Body's changes under the MIT License
  (`LICENSE`).
- **Used at run time, under their own licenses.** The [DINOv3](https://github.com/facebookresearch/dinov3) model code
  that `torch.hub` fetches (DINOv3 License) and the [YOLO11](https://github.com/ultralytics/ultralytics) person
  detector (`ultralytics`, AGPL-3.0), which you install yourself: this repository neither includes nor modifies it.
  Check Ultralytics' terms before using it in a product or service; any detector that gives a box and the COCO-17
  keypoints per person can replace it.
- **Photos.** From COCO val2017 (Lin et al., 2014), each under the Flickr license COCO records for it. The figures
  and animations in `assets/` draw our reconstructions over them.
  - `examples/skateboard.jpg` and the photo in `method.png`: image 199055,
    ["Marty McFly from Back to the Future"](https://www.flickr.com/photos/popculturegeek/5134639056/) by Doug Kline
    ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).
  - `examples/rugby.jpg`, `crowd.gif` and `demo_output.jpg`: image 142238,
    ["Line-Out"](https://www.flickr.com/photos/russellede/5079131149/) by Russell Ede
    ([CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)).
  - `teaser.gif` and `tradeoff.gif`: image 437351, ["AJ Woodworth"](https://www.flickr.com/photos/kk/2243101628/) by
    Kris Krug ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)). As the photo's license requires, these
    two animations are under CC BY-SA 2.0 as well.

## Acknowledgements

UniBody builds on [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) and
[Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body), and reconstructs people with the
[Momentum Human Rig](https://github.com/facebookresearch/MHR). We thank their authors for releasing their models and
code, the Integrated Computing Platform (ICP) at EPFL for its service infrastructure, and the AIT Lab team at ETH Zürich
for providing the EMDB dataset.

This work has received funding from the Swiss State Secretariat for Education, Research and Innovation (SERI) under
contract No. 24.00259, as part of STELEC (Sustainable Textile Electronics), which has received funding from the
European Union's Horizon Europe research and innovation programme under grant agreement No. 101162257.

# LSTAM

Official supplementary code release for the paper **"Unleashing the Spatiotemporal Potential of Event Cameras for Anti-UAV Small Object Perception"**.

This repository contains the cleaned research code for:

- `LSTAM`: Long-Short Term Semantic Alternation Perception Module
- `MLSP`: Multi-Level Sparse Perception branch
- `STSAA`: Spatiotemporal Selective Aggregation module
- `MS-SSTC`: Multi-Scale Separable Spatio-Temporal Consistency loss

This release focuses on the paper model and the transfer pipeline used in our experiments. Historical baseline adapters and one-off figure scripts were intentionally removed to keep the repository readable.

<p align="center">
  <img src="imgs/result.png" width="100%" alt="Qualitative results"/>
</p>

<p align="center">
  <img src="imgs/LSTAM.png" width="32%" alt="LSTAM"/>
  <img src="imgs/MLSP.png" width="32%" alt="MLSP"/>
  <img src="imgs/ms-sstc.png" width="32%" alt="MS-SSTC"/>
</p>

## Highlights

- Event-based anti-UAV small-object perception on the `EV-UAV` benchmark.
- Transfer experiments on `NeRDD` using offline event clips on the EV-UAV grid.
- A cleaned training/evaluation pipeline centered on `LSTAM + MS-SSTC`.

## Repository Layout

```text
LSTAM/
|-- configs/                      Experiment configs
|-- dataset/                      EV-UAV and NeRDD dataset loaders
|-- imgs/                         Figures used in this release
|-- lib/hais_ops/                 Custom CUDA/C++ ops
|-- model/                        LSTAM, STSAA, MLSP, and shared blocks
|-- tools/                        NeRDD preprocessing and video visualization tools
|-- utils/                        Evaluation, visualization, and loss code
|-- vis/                          Visualization outputs
|-- train.py                      Train LSTAM on EV-UAV
|-- test.py                       Evaluate LSTAM on EV-UAV
|-- train_nerdd.py                Train LSTAM on NeRDD offline clips
|-- test_nerdd.py                 Evaluate LSTAM on NeRDD offline clips
|-- profile_model.py              Optional model profiling utility
|-- requirements.txt              Environment snapshot used in our runs
```

## Environment

The environment used in our runs was built and verified on Linux with NVIDIA GPUs.

Validated stack:

- Python `3.10`
- PyTorch `2.3.0+cu118`
- torchvision `0.18.0+cu118`
- torchaudio `2.3.0+cu118`
- spconv `2.3.8`
- mamba-ssm `2.2.2`
- causal-conv1d `1.4.0`

Recommended setup:

```bash
conda create -n lstam python=3.10 -y
conda activate lstam
python -m pip install --upgrade pip

pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
  torch==2.3.0+cu118 torchvision==0.18.0+cu118 torchaudio==2.3.0+cu118 triton==2.3.0

pip install \
  spconv-cu118==2.3.8 cumm-cu118==0.7.11 ccimport==0.4.4 pccm==0.4.16 pybind11==3.0.0 \
  numpy==2.2.6 scipy==1.15.3 einops==0.8.1 transformers==4.55.0 ninja==1.11.1.4 packaging==25.0 \
  mlflow tqdm pyyaml pillow opencv-python

pip install causal-conv1d==1.4.0
pip install mamba-ssm==2.2.2

cd lib/hais_ops
python setup.py build_ext develop
cd ../..
```

Quick sanity check:

```bash
python -c "import torch, spconv, mlflow, yaml, cv2; import causal_conv1d_cuda; import mamba_ssm; print(torch.__version__)"
```

Notes:

- `requirements.txt` records the environment snapshot we used. It is a version reference, not a substitute for the installation order above.
- In our internal environment we used prebuilt Linux `cp310` wheels for `causal-conv1d` and `mamba-ssm` compiled against `torch 2.3 + cu118`. These large binaries are not tracked in this Git branch.
- The custom ops under `lib/hais_ops` must be compiled after the PyTorch and CUDA stack is ready.

## Data Preparation

We do not redistribute the raw datasets in this repository.

### 1. EV-UAV

Official EV-UAV dataset/repository:

- https://github.com/ChenYichen9527/Ev-UAV

The EV-UAV loader expects:

```text
LSTAM/
|-- EV-UAV/
|   |-- train/*.npz
|   |-- val/*.npz
|   `-- test/*.npz
```

If you keep this layout, the default `configs/evuav.yaml` works without modification because it uses:

```yaml
DATA:
  root: EV-UAV
```

### 2. NeRDD

Official NeRDD dataset page:

- https://github.com/MagriniGabriele/NeRDD

The NeRDD repository links the raw dataset download in its README. Place the raw data and split files as:

```text
LSTAM/
|-- NeRDD/
|   |-- DATA/
|   |   `-- Archive_*/... raw event files and ev_rgb_coordinates.txt
|   |-- train.txt
|   |-- val.txt
|   `-- test.txt
```

Then generate offline clips for this project with:

```bash
python tools/convert_all_npz_seamless_bg_midpoint.py \
  --data_root ./NeRDD/DATA \
  --splits_root ./NeRDD \
  --out_root ./NeRDD/LSTAM
```

After conversion, the expected layout becomes:

```text
LSTAM/
|-- NeRDD/
|   |-- DATA/
|   |-- train.txt
|   |-- val.txt
|   |-- test.txt
|   `-- LSTAM/
|       |-- train/*.npz
|       |-- val/*.npz
|       `-- test/*.npz
```

If you follow this layout, the default `configs/nerdd.yaml` also works without modification because it uses:

```yaml
DATA:
  root: NeRDD/LSTAM
```

## Running Experiments

### EV-UAV

Train on EV-UAV:

```bash
python train.py --config configs/evuav.yaml
```

Evaluate on EV-UAV:

```bash
python test.py --config configs/evuav.yaml
```

Outputs:

- checkpoints: `log/LSTAM/`
- evaluation curves and triplets: `results/LSTAM/`

### NeRDD transfer

Train on NeRDD offline clips:

```bash
python train_nerdd.py --config configs/nerdd.yaml
```

Evaluate on NeRDD offline clips:

```bash
python test_nerdd.py --config configs/nerdd.yaml
```

Outputs:

- checkpoints: `log/LSTAM_NeRDD/`
- evaluation curves and visualizations: `results/LSTAM_NeRDD/`

## Tools

### NeRDD offline conversion

`tools/convert_all_npz_seamless_bg_midpoint.py`

Purpose:

- converts raw NeRDD event streams into offline `npz` clips
- uses midpoint interval assignment for bbox supervision
- writes `train/val/test` clip folders under the target output root

Example:

```bash
python tools/convert_all_npz_seamless_bg_midpoint.py \
  --data_root ./NeRDD/DATA \
  --splits_root ./NeRDD \
  --out_root ./NeRDD/LSTAM \
  --max_events 700000
```

### NeRDD full-sequence prediction video

`tools/vis_pred_gt_fullseq_mp4.py`

Purpose:

- runs LSTAM on a raw NeRDD sequence clip-by-clip
- renders prediction/ground-truth overlays over the full sequence
- exports an `mp4` for qualitative analysis

Example:

```bash
python tools/vis_pred_gt_fullseq_mp4.py \
  --config ./configs/nerdd.yaml \
  --data_root ./NeRDD/DATA \
  --archive Archive_23 \
  --seq 12 \
  --t1 96.0 \
  --model_path ./log/LSTAM_NeRDD/best_iou_seed37.pt \
  --out_dir ./vis/NeRDD_event_pred_bbox_mp4_fullseq
```

If `ffmpeg` is not on your `PATH`, pass it explicitly with `--ffmpeg /path/to/ffmpeg`.

## Notes

- `test.py` evaluates EV-UAV using the fixed threshold `eval_tau` and also exports threshold sweeps.
- `test_nerdd.py` evaluates NeRDD offline clips and supports qualitative visualization through `utils/vis_nerdd.py`.
- This cleaned release focuses on the paper model (`LSTAM`) rather than preserving every historical baseline entry point.

## Acknowledgement

This codebase builds on the following open-source projects:

- `HAIS` for custom sparse point/voxel operators used in `lib/hais_ops`
- `spconv` for sparse 3D convolution and sparse tensor infrastructure

We thank the authors and maintainers of these projects for making their implementations publicly available.

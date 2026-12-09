# LSTAM

Official supplementary code release for the paper **"Unleashing the Spatiotemporal Potential of Event Cameras for Anti-UAV Small Object Perception"**.

Event-based anti-UAV perception is difficult because UAVs often occupy very few pixels, move rapidly, and appear under severe illumination changes. Event cameras provide high temporal resolution and high dynamic range, but the resulting event stream is also semantically sparse and noisy. This repository contains the cleaned research code for our `LSTAM` framework and the `MS-SSTC` loss, which together aim to better exploit long-range temporal cues and suppress clutter-like responses in event-based small-object perception.

Our method follows two core ideas from the paper:

- `LSTAM` partitions long event streams into consecutive time bins, strengthens multi-scale semantics within each bin, and then performs spatiotemporal modeling over the whole stream.
- `MS-SSTC` is a time-priority, multi-scale supervision scheme that favors temporally continuous trajectories while suppressing spatially connected clutter.

Reported event-only results are **74.59% IoU / 77.35% Acc** on EV-UAV, **85.54% / 92.32%** on NeRDD (full training), and **81.73% / 92.98%** on the held-out FRED test split. Acc here is foreground-event accuracy, not overall pixel accuracy.

This release has two branches: `main` (reference implementation) and `efficient` (alternative inference execution). Both support all three datasets.

## Pretrained checkpoints

Two EV-UAV checkpoints (seed 37) are available in the [Google Drive folder](https://drive.google.com/drive/folders/1JbfF-s39TDC9F64vtqHHAweiRShEGVQI?usp=drive_link). The paper reports five-seed averages for our EV-UAV models; each download is a single run.

| Model | Git branch | `STRUCTURE.width` | Checkpoint |
| --- | --- | ---: | --- |
| Standard | `main` | 12 | [LSTAM_EV-UAV_Standard_width12_seed37.pt](https://drive.google.com/file/d/1gMIsxrS9RV8rB2kCDhfmBYdDQvLPMCfI/view) |
| Efficient | `efficient` | 8 | [LSTAM_EV-UAV_Efficient_width8_seed37.pt](https://drive.google.com/file/d/1JySepZM7cFVVX-ztm0i-74jSU9H-Ibga/view) |

To evaluate a checkpoint, switch to its branch and copy `configs/evuav.yaml` to `configs/evuav_checkpoint.yaml`. In that copy, set `STRUCTURE.width` to the value above (both branches default to 8), `TEST.model_path` to the downloaded `.pt` file, and `DATA.root` to your EV-UAV directory. From the repository root, run:

```bash
python test.py --config configs/evuav_checkpoint.yaml
```

## Method Overview

### Overall pipeline

`LSTAM` adopts a divide-and-conquer, unify-in-harmony strategy for event-based anti-UAV perception. Long event sequences are first split into short temporal bins to stabilize sparse event representations, and then integrated again through spatiotemporal modeling to capture motion continuity and long-range dynamics.

<p align="center">
  <img src="imgs/LSTAM.png" width="92%" alt="Overall LSTAM framework"/>
</p>

### Multi-Level Sparse Perception (MLSP)

`MLSP` enhances multi-scale semantic representations inside each temporal bin. This stage is designed to mitigate the sparsity and discreteness of event data before the long-range temporal modeling stage.

<p align="center">
  <img src="imgs/MLSP.png" width="82%" alt="MLSP module"/>
</p>

### Multi-Scale Separable Spatio-Temporal Consistency (MS-SSTC)

`MS-SSTC` decouples temporal continuity from spatial connectivity. The loss gives higher supervision weight to trajectory-like events that remain temporally consistent, while reducing the influence of clutter that is only spatially connected.

<p align="center">
  <img src="imgs/ms-sstc.png" width="82%" alt="MS-SSTC loss"/>
</p>

### Qualitative results

The figure below shows representative results on event-based small-object perception benchmarks. The goal of this release is to provide the cleaned code path used for these experiments rather than preserve every historical branch or temporary script.

<p align="center">
  <img src="imgs/result.png" width="96%" alt="Qualitative results"/>
</p>

## Repository Layout

```text
LSTAM/
|-- configs/                      Experiment configs
|-- dataset/                      EV-UAV, NeRDD and FRED dataset loaders
|-- imgs/                         Figures used in this release
|-- lib/                          Native operators and event decoding
|-- model/                        LSTAM, STSAA, MLSP, and shared blocks
|-- tools/                        NeRDD/FRED conversion and visualization
|-- utils/                        Evaluation, visualization, and loss code
|-- vis/                          Visualization outputs
|-- train.py                      Train LSTAM on EV-UAV
|-- test.py                       Evaluate LSTAM on EV-UAV
|-- train_nerdd.py                Train LSTAM on NeRDD offline clips
|-- test_nerdd.py                 Evaluate LSTAM on NeRDD offline clips
|-- train_fred.py                 Train LSTAM on FRED offline clips (one GPU or DDP)
|-- test_fred.py                  Evaluate four FRED metrics at a fixed threshold
|-- requirements.txt              Environment snapshot used in our runs
```

## Environment

The environment below matches the stack used in our Linux GPU runs.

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

# CUDA 11.8 compile toolchain for lib/hais_ops
conda install -y -c nvidia/label/cuda-11.8.0 -c defaults \
  cuda-nvcc=11.8.89 cuda-cudart=11.8.89 cuda-cudart-dev=11.8.89 cuda-command-line-tools=11.8.0

pip install --extra-index-url https://download.pytorch.org/whl/cu118 \
  torch==2.3.0+cu118 torchvision==0.18.0+cu118 torchaudio==2.3.0+cu118 triton==2.3.0

pip install \
  spconv-cu118==2.3.8 cumm-cu118==0.7.11 ccimport==0.4.4 pccm==0.4.16 pybind11==3.0.0 \
  numpy==2.2.6 scipy==1.15.3 einops==0.8.1 transformers==4.55.0 ninja==1.11.1.4 packaging==25.0 \
  mlflow tqdm pyyaml pillow opencv-python causal-conv1d==1.4.0 mamba-ssm==2.2.2

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib:${LD_LIBRARY_PATH}

cd lib/hais_ops
python setup.py build_ext develop
cd ../..
```

Quick sanity check:

```bash
nvcc --version
python -c "import torch, spconv, mlflow, yaml, cv2; import mamba_ssm; print(torch.__version__, torch.version.cuda)"
```

Notes:

- `requirements.txt` is kept as an environment reference rather than a strict one-command installer.
- Build `lib/hais_ops` only after the PyTorch and CUDA stack is ready.
- `lib/hais_ops` requires CUDA 11.8 compiler tools and matching CUDA development headers visible under `CUDA_HOME`.
- If your environment is missing headers such as `cusparse.h` or `cublas_v2.h`, install the matching CUDA 11.8 development packages or use a full CUDA 11.8 toolkit.
- If your platform cannot install `mamba-ssm` or `causal-conv1d` directly from PyPI, use a compatible prebuilt wheel for your Python, CUDA, and PyTorch versions.

## Data Preparation

We do not redistribute the raw datasets in this repository.

### EV-UAV

Official EV-UAV dataset download:

- Baidu Netdisk: https://pan.baidu.com/s/15pAlu3KP1uXych-c3SC5qA?pwd=sbr2
- Google Drive: https://drive.google.com/drive/folders/1VIkBFx5Po0KPIFBYOL_appLVie5wgdyi
- Project repository: https://github.com/ChenYichen9527/Ev-UAV

Expected layout:

```text
LSTAM/
|-- EV-UAV/
|   |-- train/*.npz
|   |-- val/*.npz
|   `-- test/*.npz
```

The default `configs/evuav.yaml` uses:

```yaml
DATA:
  root: EV-UAV
```

### NeRDD

Official NeRDD dataset download and project page:

- Google Drive: https://drive.google.com/file/d/1LbNW8zaCA6rqaGNA54IeqgjovY_aLSeU/view?usp=sharing
- Project repository: https://github.com/MagriniGabriele/NeRDD

Place the raw NeRDD data and split files as:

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

The default `configs/nerdd.yaml` uses:

```yaml
DATA:
  root: NeRDD/LSTAM
```

### FRED

Leave the [FRED sequence ZIPs](https://huggingface.co/datasets/GabrieleMagrini/FRED) in `data/FRED/train/` and `data/FRED/test/`. The converter takes validation sequences from the training set (seed 37) and keeps the official test set. Run from the repository root on Linux:

```bash
python -m pip install 'h5py>=3.8,<4'
c++ -std=c++17 -O2 -fPIC -shared lib/ecf/*.cpp -o lib/ecf/libecf_decode.so
python tools/convert_fred_to_lstam.py --data-root data/FRED --out-root FRED/LSTAM_frame_aligned_v1
```

## Running Experiments

### Efficient inference configuration

This branch keeps all LSTAM/STSAA components enabled and exposes the efficient
inference path used for the width-8 model. The default EV-UAV evaluation
enables:

- one vectorized mask-aware long-window Mamba call instead of per-length
  compaction and scattering;
- direct execution of sparse blocks when gradients are disabled;
- cached input-independent FFT tensors and synchronization-free inference
  diagnostics;
- cuDNN autotuning for the fixed-shape evaluation workload.

Run the efficient path with the standard commands:

```bash
python train.py --config configs/evuav.yaml
python test.py --config configs/evuav.yaml
```

Training retains `STSAA_MAMBA_EXECUTION: compact`; `test.py` switches to the
vectorized path through `inference_stsaa_mamba_execution: direct_masked`. Set
that inference option to `compact` to recover the original execution path. The
two paths use the same learned parameters, although their different GPU
reduction/order patterns can produce small floating-point differences.

### EV-UAV

Train on EV-UAV with one GPU:

```bash
python train.py --config configs/evuav.yaml
```

Train with multiple GPUs on one machine:

```bash
python train.py --config configs/evuav.yaml --gpus 2
```

Evaluate on EV-UAV:

```bash
python test.py --config configs/evuav.yaml
```

Outputs:

- checkpoints: `log/LSTAM/`
- evaluation results: `results/LSTAM/`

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
- evaluation results: `results/LSTAM_NeRDD/`

### FRED (event-only)

```bash
python train_fred.py --config configs/fred_lstam.yaml --gpus 2
python test_fred.py --config configs/fred_lstam.yaml
```

Set `TEST.model_path` to the FRED checkpoint selected by validation IoU. At `tau=0.90`, the archived reference run matches the paper on IoU and Acc; its Pd (82.55%) and Fa (24.36 × 10⁻⁴) differ from the paper.

## Tools

### `tools/convert_all_npz_seamless_bg_midpoint.py`

Converts raw NeRDD event streams into offline `npz` clips with midpoint-based supervision assignment.

```bash
python tools/convert_all_npz_seamless_bg_midpoint.py \
  --data_root ./NeRDD/DATA \
  --splits_root ./NeRDD \
  --out_root ./NeRDD/LSTAM \
  --max_events 700000
```

### `tools/vis_pred_gt_fullseq_mp4.py`

Runs LSTAM on a raw NeRDD sequence and exports full-sequence prediction/ground-truth visualization videos.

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

## License

The original LSTAM code is available for **non-commercial research only** under
the [LSTAM Non-Commercial Research License](LICENSE). Commercial use requires
a separate written license; please contact the corresponding author. This
license does not cover datasets, pretrained weights, or paper figures.

Third-party code retains its original terms: [HAIS](lib/hais_ops/LICENSE.HAIS),
[PointGroup](lib/hais_ops/LICENSE.PointGroup), and [Prophesee's ECF codec](lib/ecf/LICENSE).
For portions adapted from [EV-UAV / EV-SpSegNet](https://github.com/ChenYichen9527/EV-UAV),
see the upstream README's license section regarding permission for modification
and commercial use.

## Acknowledgement

This codebase builds on the following open-source projects:

- [`HAIS`](https://github.com/hustvl/HAIS) for custom sparse point/voxel operators used in `lib/hais_ops`
- [`spconv`](https://github.com/traveller59/spconv) for sparse 3D convolution and sparse tensor infrastructure

We thank the authors and maintainers of these projects for making their implementations publicly available.



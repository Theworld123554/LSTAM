# FRED: event-only segmentation protocol

[FRED](https://miccunifi.github.io/FRED/) is the Florence RGB-Event Drone dataset. This is the paper's adaptation of its boxes to binary event segmentation, **not** the official RGB/event tracking or forecasting task. Obtain the source sequences from the [dataset publisher](https://huggingface.co/datasets/GabrieleMagrini/FRED); no data or pretrained FRED checkpoint is included.

## Prepare the clips

Run at the repository root on Linux. Place the original per-sequence ZIPs under `data/FRED/train/<id>.zip` and `data/FRED/test/<id>.zip`. The converter reads `coordinates.txt`, the `Event/Frames/` timestamps and `Event/events.hdf5` directly from these archives. It does not use RGB images.

```bash
python -m pip install 'h5py>=3.8,<4'
c++ -std=c++17 -O2 -fPIC -shared tools/fred_ecf/ecf_codec.cpp \
    tools/fred_ecf/ecf_decode_c.cpp -o tools/fred_ecf/libecf_decode.so
python tools/convert_fred_to_lstam.py --data-root data/FRED \
    --out-root FRED/LSTAM_frame_aligned_v1
python tools/validate_fred_output.py FRED/LSTAM_frame_aligned_v1
```

Use a new output directory, separate from the downloads. The full processed split is about 80 GB (decimal), plus temporary HDF5 extraction space. The converter resumes only under the same recorded protocol and decoder build. A preconverted dataset in the layout below needs neither raw archives nor the decoder:

```text
FRED/LSTAM_frame_aligned_v1/{train,val,test}/*.npz
FRED/LSTAM_frame_aligned_v1/_meta/{protocol,split_manifest}.json
```

| Split | Sequences | Clips |
|---|---:|---:|
| Train | 166 | 4,537 |
| Validation | 18 | 487 |
| Test | 47 | 1,244 |

The official test split is untouched. The validation set is sampled by **sequence**, with seed 37, from the official training sequences. Compare the generated manifest against the [exact reference IDs](fred_split_manifest.json).

- Annotation timestamps in `coordinates.txt` are in seconds; event-frame filename timestamps are in microseconds. The converter first aligns these clocks, then assigns each event to its nearest event frame by adjacent-frame midpoints. An event inside any box on its assigned frame is foreground; a timeline frame without a box is background. Events outside time coverage have `valid_mask=0` and are excluded from supervision and scoring. Positive object IDs are retained for detection metrics.
- Clips are nonoverlapping, half-open four-second intervals. The voxel grid is 346×260 with 8,000 time bins (**not** an eight-second FRED clip). Up to 700,000 events are retained by deterministic time-ordered sampling. Training keeps target clips and a deterministic subset of empty clips; validation and test retain all full clips, including negatives.
- NPZ fields: `ev_loc[N,3]` (x, y, time bin), `evs_norm[N,6]` (normalized x/y/time, polarity, binary label, object ID), `valid_mask[N]`, `sequence_id`, `clip_start_us`, `clip_end_us`.

## Train and evaluate

```bash
python train_fred.py --config configs/fred_lstam.yaml --gpus 2  # or --gpus 1
python test_fred.py --config configs/fred_lstam.yaml
```

The archived recipe uses width 8, seed 37, batch size 1 per GPU, and a configured budget of 50 epochs. Validation IoU is checked every five epochs. The default path is `log/LSTAM_FRED/best_iou_seed37.pt`; change `TEST.model_path` if your plain state dict is elsewhere. Do not substitute an EV-UAV or NeRDD checkpoint for the FRED-trained model. On `efficient`, keep the default `inference_stsaa_mamba_execution: compact` for this comparison.

## Reading the four metrics

IoU, positive-event accuracy (Acc) and detection probability (Pd) are shown as percentages; table Fa is the raw false-alarm rate multiplied by 10,000. The fixed-threshold evaluator reports both raw and table units. Batch size is one clip, with `eval_tau=0.90`, `pd_detT=50` and `correct_thresh=0.0001`.

| Source | IoU (%) | Acc (%) | Pd (%) | Fa (×10⁻⁴) |
|---|---:|---:|---:|---:|
| Manuscript, FRED comparison | 81.73 | 92.98 | 83.82 | 14.36 |
| Archived seed-37 test (epoch-5 validation-selected checkpoint, 1,244 clips) | 81.73 | 92.98 | 82.55 | 24.36 |

The archived log reports raw IoU 0.817316, Acc 0.929819, Pd 0.825520 and Fa 0.002435781. The two segmentation metrics agree, but **we have not verified a run reproducing the manuscript's Pd and Fa**. Do not attribute all four manuscript values to this checkpoint. The SHA-256 of the archived state dict is `aabe2a53a178d071657aa8205a273f7b49c9e8db829fe6dc05bef482acd6117a`; a retrained checkpoint need not be identical.

STRUCTURE:
  model_name: evspsegnet
  width: 12
  input_channel: 4

DATA:
  root: NeRDD/offline_npz_clip4s_max700k_bg_mb_midpoint
  whole_t: 8000
  res: [346, 260]
  num_classes: 2

TRAIN:
  seed: 37
  epochs: 50
  batch_size: 1
  val_interval: 5
  optim: AdamW
  lr: 0.001
  max_events_num: 700000
  model_save_root: log/NeRDD_evspsegnet_w12_mb_midpoint

  # MS-SSTC
  k: 3
  t: 5
  gamma: 2.0
  ms_sstc_dir_alpha: 0.60
  ms_sstc_dir_beta: 2.0
  ms_sstc_tv2_lambda: 0.01
  ms_sstc_dir_warmup: 5
  ms_sstc_tv2_warmup: 5

TEST:
  vis: true
  vis_dir: results/NeRDD_evspsegnet_w12_mb_midpoint/vis
  vis_backend: nerdd2d
  vis_mode: gray_black
  vis_q: 99.5
  vis_gamma: 0.6
  vis_blur: 3
  vis_min_pos_events: 50
  vis_bbox_mode: cc
  vis_cc_topk: 3
  vis_cc_min_area: 30
  vis_cc_dilate_ksize: 3

  eval: true
  roc: true
  pd_detT: 50
  correct_thresh: 0.0001
  save: true
  curves_dir: results/NeRDD_evspsegnet_w12_mb_midpoint
  test_split: val
  sweep_start: 0.55
  sweep_stop:  1.00
  sweep_step:  0.001
  model_path: log/NeRDD_evspsegnet_w12_mb_midpoint/best_iou_seed37.pt
  eval_tau: 0.9


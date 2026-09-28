import os

import torch
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.lstam.unet import LSTAM
from utils.eval import evalute
from utils.vis import save_prediction_triplet
import tqdm

if __name__ == '__main__':
    device = "cuda:0"
    torch.backends.cudnn.benchmark = bool(getattr(cfg, "cudnn_benchmark", False))

    net = LSTAM(cfg).eval()
    net.cuda()

    inference_execution = str(
        getattr(cfg, "inference_stsaa_mamba_execution", "compact")
    ).strip().lower()
    if inference_execution not in {"compact", "direct_masked"}:
        raise ValueError(
            "inference_stsaa_mamba_execution must be 'compact' or "
            f"'direct_masked', got {inference_execution!r}"
        )
    net.encoder.stsaa_mamba_execution = inference_execution
    net.decoder.dec_stsaa_mamba_execution = inference_execution

    test_split = getattr(cfg, "test_split", "test")
    dataset = EvUAV(cfg, mode=test_split)

    test_dataloader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size,collate_fn=dataset.custom_collate)

    print(f"Evaluating split: '{test_split}' with {len(dataset)} samples")

    net.load_state_dict(torch.load(cfg.model_path))
    print('dict load: ',cfg.model_path)


    pbar = tqdm.tqdm(total=len(test_dataloader), desc='video', unit='video',unit_scale=True,position=0, leave=True)

    evaluter = evalute(cfg)

    triplet_paths = []
    eval_tau = float(getattr(cfg, "eval_tau", 0.9))
    triplet_root = os.path.join(getattr(cfg, "curves_dir", "."), "triplet_vis")
    model_prefix = os.path.splitext(os.path.basename(getattr(cfg, "model_path", "model.pt")))[0]

    split_name = str(test_split).lower()
    if split_name == 'val':
        special_bg_low = list(getattr(cfg, 'vis_special_samples_val', []))
    else:
        special_bg_low = list(getattr(cfg, 'vis_special_samples_test', [8, 22, 23]))

    for sample,ev in enumerate(test_dataloader):
        with torch.inference_mode():
            x = ev['voxel_ev']
            label = ev['seg_label'].float().cuda()
            label_cpu = label.detach().cpu()
            p2v_map = ev['p2v_map'].long().cuda()
            ev_locs = ev['locs'].float().requires_grad_()
            idx = ev['idx_label']
            ts = ev_locs[:,3]

            preds, voxel = net(x)
            preds = preds[p2v_map].squeeze().cpu()

            if cfg.eval:
                evaluter.matches[str(sample)] = {}
                evaluter.matches[str(sample)]['seg_pred']= preds
                evaluter.matches[str(sample)]['seg_gt'] = label_cpu
                if cfg.roc:
                    evaluter.roc_update(ts,preds,idx,label_cpu,ev_locs)

            if getattr(cfg, "save", False):
                file_names = ev.get('file_name')
                if file_names:
                    npz_stem = os.path.splitext(os.path.basename(file_names[0]))[0]
                    save_name = f"{model_prefix}_sample{sample:04d}_{npz_stem}"
                else:
                    save_name = f"{model_prefix}_sample{sample:04d}"
                save_path = os.path.join(triplet_root, f"{save_name}.png")
                saved = save_prediction_triplet(
                    coords=ev_locs[:, 1:4],
                    preds=preds,
                    labels=label_cpu,
                    save_path=save_path,
                    thresh=eval_tau,
                    res=getattr(cfg, "res", None),
                    whole_t=getattr(cfg, "whole_t", None),
                    special_bg_low=special_bg_low,
                )
                if saved is not None:
                    triplet_paths.append(saved)

        pbar.update(1)

    if cfg.eval:
        eval_tau = float(getattr(cfg, "eval_tau", 0.9))
        iou = evaluter.evaluate_semantic_segmantation_miou(thresh=eval_tau)
        seg_acc = evaluter.evaluate_semantic_segmantation_accuracy(thresh=eval_tau)

        pd = fa = None
        if cfg.roc:
            pd, fa = evaluter.cal_roc()

        sweep_start = float(getattr(cfg, "sweep_start", 0.70))
        sweep_stop  = float(getattr(cfg, "sweep_stop",  1.00))
        sweep_step  = float(getattr(cfg, "sweep_step",  0.01))
        taus = torch.arange(sweep_start, sweep_stop + 1e-9, sweep_step).tolist()

        save_dir = getattr(cfg, "curves_dir", ".")
        prefix = os.path.splitext(os.path.basename(getattr(cfg, "model_path", "model.pt")))[0]

        sweep = evaluter.sweep_iou_acc(taus, save_dir=save_dir, prefix=prefix)

        print(
            f"[Fixed-tau] tau={eval_tau:.2f} -> IoU={float(iou):.6f}, Acc={float(seg_acc):.6f}"
            + ("" if pd is None else f", Pd={float(pd):.6f}, Fa={float(fa):.6e}")
        )

        print(
            f"[Sweep] best IoU={sweep['best_iou']:.6f} @ tau={sweep['best_iou_tau']:.3f} | "
            f"best Acc={sweep['best_acc']:.6f} @ tau={sweep['best_acc_tau']:.3f}"
        )
        saved_artifacts = [
            sweep["iou_png"],
            sweep["acc_png"],
            sweep.get("pd_fa_png"),
            sweep.get("csv_path"),
            sweep.get("json_path"),
        ]
        saved_artifacts = [p for p in saved_artifacts if p]
        print(f"[Saved] {', '.join(saved_artifacts)}")

    if getattr(cfg, "save", False) and triplet_paths:
        print(f"[Triplet-Vis] saved {len(triplet_paths)} figures to {triplet_root}")






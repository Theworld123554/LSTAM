import torch
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
import tqdm

if __name__ == '__main__':
    device = "cuda:0"

    net = evspsegnet(cfg).eval()
    net.cuda()

    dataset = EvUAV(cfg, mode='test')

    test_dataloader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size,collate_fn=dataset.custom_collate)

    net.load_state_dict(torch.load(cfg.model_path))
    print('dict load: ',cfg.model_path)


    pbar = tqdm.tqdm(total=len(test_dataloader), desc='video', unit='video',unit_scale=True,position=0, leave=True)

    evaluter = evalute(cfg)

    for sample,ev in enumerate(test_dataloader):
        with torch.no_grad():
            x = ev['voxel_ev']
            label = ev['seg_label'].float().cuda()
            p2v_map = ev['p2v_map'].long().cuda()
            ev_locs = ev['locs'].float().requires_grad_()
            idx = ev['idx_label']
            ts = ev_locs[:,3]

            preds, voxel = net(x)
            preds = preds[p2v_map].squeeze().cpu()

            if cfg.eval:
                evaluter.matches[str(sample)] = {}
                evaluter.matches[str(sample)]['seg_pred']= preds
                evaluter.matches[str(sample)]['seg_gt'] = label
                if cfg.roc:
                    evaluter.roc_update(ts,preds,idx,label.cpu(),ev_locs)

        pbar.update(1)

    if cfg.eval:
        # 1) 固定阈值（保持验证/官方一致，默认 0.9）
        eval_tau = float(getattr(cfg, "eval_tau", 0.9))
        iou = evaluter.evaluate_semantic_segmantation_miou(thresh=eval_tau)
        seg_acc = evaluter.evaluate_semantic_segmantation_accuracy(thresh=eval_tau)

        pd = fa = None
        if cfg.roc:
            # 你在 test 循环中已用默认 0.9 调了 roc_update；此处直接汇总
            pd, fa = evaluter.cal_roc()

        # 2) 扫阈值：只画 IoU/Acc 两条曲线（不动 ROC）
        sweep_start = float(getattr(cfg, "sweep_start", 0.70))
        sweep_stop  = float(getattr(cfg, "sweep_stop",  1.00))
        sweep_step  = float(getattr(cfg, "sweep_step",  0.01))
        taus = torch.arange(sweep_start, sweep_stop + 1e-9, sweep_step).tolist()

        save_dir = getattr(cfg, "curves_dir", ".")
        # 用模型文件名当前缀，区分多次实验
        import os
        prefix = os.path.splitext(os.path.basename(getattr(cfg, "model_path", "model.pt")))[0]

        sweep = evaluter.sweep_iou_acc(taus, save_dir=save_dir, prefix=prefix)

        # 3) 终端打印汇总
        print(f"[Fixed-τ] τ={eval_tau:.2f} -> IoU={float(iou):.6f}, Acc={float(seg_acc):.6f}"
            + ("" if pd is None else f", Pd={float(pd):.6f}, Fa={float(fa):.6e}"))

        print(f"[Sweep] best IoU={sweep['best_iou']:.6f} @ τ={sweep['best_iou_tau']:.3f} | "
            f"best Acc={sweep['best_acc']:.6f} @ τ={sweep['best_acc_tau']:.3f}")
        print(f"[Saved] {sweep['iou_png']}, {sweep['acc_png']}")







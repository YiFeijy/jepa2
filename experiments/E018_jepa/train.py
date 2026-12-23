"""阅读顺序：fit → pretrain → finetune。直接运行 python train.py --smoke 可检查流程。"""
import argparse
import copy
import logging
import sys
import time
from logging import info
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def pretrain(data, cfg, device, run, artifacts):
    from data import pretrain_batches
    from model import Encoder, Predictor

    info("[预训练] 初始化学生、EMA 教师和预测器")
    student = Encoder().to(device)
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    predictor = Predictor().to(device)
    params = list(student.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    batches = pretrain_batches(data, cfg["batch_size"], cfg["steps"], rng)
    all_ids = torch.arange(978, device=device)
    losses = []

    for step, batch in enumerate(batches, 1):
        fp, dose, y = (x.to(device) for x in batch)
        ids = torch.randperm(978, device=device)
        hidden, visible = ids[:cfg["mask_count"]], ids[cfg["mask_count"]:]

        # 学生看条件和部分表达，预测被遮挡基因的表征。
        context = student(fp, dose, y, visible)              # [B, 493, 128]
        pred = predictor(context, hidden)                    # [B, 489, 128]

        # 教师只读完整表达。先编码全部基因，再按相同的隐藏编号取目标。
        with torch.no_grad():
            full = teacher.layers(teacher.genes(y, all_ids))
            target = F.layer_norm(full, (128,))[:, hidden]

        loss = F.smooth_l1_loss(pred, target)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()

        # 教师不走反向传播，每步向更新后的学生移动 1 - ema。
        with torch.no_grad():
            for t, s in zip(teacher.parameters(), student.parameters()):
                t.lerp_(s, 1 - cfg["ema"])

        losses.append(loss.item())
        if step in (1, cfg["steps"]) or step % 100 == 0:
            info("[预训练] step=%d/%d  loss=%.5f", step, cfg["steps"], losses[-1])
        if step in cfg["save_steps"] or step == cfg["steps"]:
            name = f"ema_{step}"
            artifacts[name] = run.save_checkpoint(teacher.state_dict(), name + ".pt")

            info("[保存] %s.pt", name)
    run.write_meta("pretrain_loss.json", losses)
    return teacher.requires_grad_(True)


def dose_mean(train, val):
    pred = torch.empty_like(val["y"])
    for d in val["dose"].unique():
        rows = train["dose"] == d
        w = train["weight"][rows].double()
        pred[val["dose"] == d] = (w @ train["y"][rows].double() / w.sum()).float()
    return pred


def rmse(pred, val):
    mse = (pred.double() - val["y"]).square().mean(dim=1)
    w = val["weight"].double()
    return ((w @ mse) / w.sum()).sqrt().item()


def finetune(encoder, train, val, cfg, device):
    from data import group_batches
    from model import ResponseModel

    info("[微调] 加载 EMA 编码器，早停耐心=%d 轮", cfg["patience"])
    model = ResponseModel(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    best = float("inf")
    history = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_error = total_weight = 0.0
        for idx in group_batches(train["group"], cfg["batch_size"], rng):
            fp, dose, y, w = (train[k][idx].to(device) for k in ("fp", "dose", "y", "weight"))
            pred = model(fp, dose)                          # [B, 978]
            mse = (pred - y).square().mean(dim=1)
            loss = (w @ mse) / w.sum()
            total_error += w @ mse.detach()
            total_weight += w.sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(val["fp"].to(device), val["dose"].to(device)).cpu()
        score = rmse(pred, val)
        if not np.isfinite(score):
            raise ValueError("验证误差异常")
        history.append(score)
        if score < best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            best_pred = pred
        info("[微调] epoch=%d/%d  train_MSE=%.6f  val_RMSE=%.6f  best=%.6f (第 %d 轮)",
             epoch, cfg["epochs"], float(total_error / total_weight), score, best, best_epoch)
        if epoch - best_epoch >= cfg["patience"]:
            info("[早停] 连续 %d 轮未改善", epoch - best_epoch)
            break
    return best_state, best_pred, best_epoch, history


def fit(run, root, platform):
    from data import load_data

    cfg = run.config
    torch.manual_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    info("[配置] device=%s  seed=%d  batch=%d  mask=%d/978  steps=%d  epochs=%d  lr=%g",
         device, cfg["seed"], cfg["batch_size"], cfg["mask_count"], cfg["steps"], cfg["epochs"], cfg["lr"])
    pre, train, val, genes = load_data(root, cfg, platform)
    info(f"[数据] 预训练 {len(pre[0])} 对，微调 {len(train['y'])} 行，验证 {len(val['y'])} 行")
    baseline = dose_mean(train, val)
    info(f"[基线] Dose Mean RMSE={rmse(baseline, val):.6f}")

    artifacts = {}
    encoder = pretrain(pre, cfg, device, run, artifacts)
    state, pred, epoch, history = finetune(encoder, train, val, cfg, device)
    artifacts["model"] = run.save_checkpoint(state, "best.pt")
    artifacts["validation"] = run.save_checkpoint(
        dict(pred=pred, dose_mean=baseline, y=val["y"], dose=val["dose"],
             group=val["group"].tolist(), drug=val["drug"].tolist(), genes=genes.tolist()),
        "validation.pt")
    run.write_meta("val_rmse.json", history)
    scores = dict(best_epoch=epoch, jepa=rmse(pred, val), dose_mean=rmse(baseline, val))
    info("[保存] best.pt 和 validation.pt 已写入 %s", run.artifact_dir)
    info("[汇总] 最佳轮次=%d  JEPA_RMSE=%.6f  Dose_Mean_RMSE=%.6f  用时=%.1fs",
         epoch, scores["jepa"], scores["dose_mean"], time.time() - run.start_time)
    run.mark_completed(scores, artifacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="只跑 2 步预训练和 1 轮微调")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sys.path.insert(0, str(root))
    from core import record

    cfg = yaml.safe_load((here / "config.yaml").read_text())
    cfg["device"] = args.device
    if args.smoke:
        cfg.update(steps=2, epochs=1)
    if not 0 < cfg["mask_count"] < 978:
        parser.error("mask_count 必须介于 1 和 977 之间")

    # 启动后只从本次快照加载训练代码，后续编辑不会影响运行。
    files = [here / f for f in ("train.py", "model.py", "data.py", "config.yaml")]
    files += [root / "core" / f for f in ("data.py", "record.py")]
    run = record.create_run(here.name, "smoke" if args.smoke else "fit", cfg, snapshot_files=files)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(run.run_dir / "run.log", encoding="utf-8")])
    info("[启动] %s", run.run_dir)
    sys.path.insert(0, str(run.run_dir / "snapshot"))
    import core__data as platform  # 快照中同名的 core/data.py 自动加了目录前缀
    import train
    try:
        train.fit(run, root, platform)
    except Exception:
        logging.exception("[失败] 训练中断")
        raise

"""Entrena una U-Net (u otra arquitectura de segmentation_models_pytorch) con encoder preentrenado.

Usa los conjuntos del pipeline (data/processed/sets/train y val, escala 0.5) y evalúa con el MISMO
protocolo que la línea base (máscaras originales a escala 0.25, métricas de myotubes.metrics).

Requisitos:  pip install torch segmentation-models-pytorch
(con GPU NVIDIA instala torch con CUDA desde https://pytorch.org/get-started/locally/)

Ejemplos (desde la raíz del repositorio):
  python scripts/train_unet.py                                   # U-Net + ResNet34 (ImageNet)
  python scripts/train_unet.py --epochs 2 --steps-per-epoch 5    # prueba rápida
  python scripts/train_unet.py --arch UnetPlusPlus --encoder efficientnet-b2
  python scripts/train_unet.py --cldice-weight 0.5               # añade clDice (estructuras tubulares)
  python scripts/train_unet.py --eval-only runs/unet/Unet_resnet34/best.pt
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from myotubes import load_config  # noqa: E402
from myotubes.io import find_root  # noqa: E402
from myotubes.metrics import evaluate, per_image  # noqa: E402
from myotubes.baseline import best_f1_threshold  # noqa: E402
from myotubes.unet_data import (load_set, norm_stats, normalize, make_batch,  # noqa: E402
                                pad_to_multiple, baseline_eval_items)


# ------------------------------------------------------------------ argumentos
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "vt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "unet")
    p.add_argument("--arch", default="Unet", help="Unet, UnetPlusPlus, DeepLabV3Plus, FPN, ...")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--encoder-weights", default="imagenet", help="'imagenet' o 'none'")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps-per-epoch", type=int, default=100)
    p.add_argument("--patch", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--p-fg", type=float, default=0.6, help="Prob. de centrar el parche en un miotubo")
    p.add_argument("--pos-weight", type=float, default=10.0, help="pos_weight de BCE (teórico ~56)")
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--cldice-weight", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=15, help="Early stopping (épocas sin mejorar PR-AUC)")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", type=Path, default=None, help="Checkpoint a evaluar sin entrenar")
    return p.parse_args()


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def amp_ctx(device, use_amp):
    return torch.autocast(device_type=device.type) if use_amp else contextlib.nullcontext()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch, encoder, weights):
    import segmentation_models_pytorch as smp
    w = None if str(weights).lower() == "none" else weights
    # in_channels=1: smp adapta los pesos de la primera capa del encoder a 1 canal
    return getattr(smp, arch)(encoder_name=encoder, encoder_weights=w, in_channels=1, classes=1)


# ------------------------------------------------------------------ pérdidas
def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def _soft_erode(x):
    return -F.max_pool2d(-x, (3, 3), 1, 1)


def _soft_dilate(x):
    return F.max_pool2d(x, (3, 3), 1, 1)


def soft_skeleton(x, iters=10):
    skel = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iters):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(logits, target, iters=10, eps=1.0):
    """clDice (Shit et al., CVPR 2021): favorece conservar la continuidad de estructuras tubulares."""
    p = torch.sigmoid(logits)
    sp, st = soft_skeleton(p, iters), soft_skeleton(target, iters)
    tprec = ((sp * target).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * p).sum() + eps) / (st.sum() + eps)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


class SegLoss(nn.Module):
    def __init__(self, pos_weight, dice_w, cldice_w):
        super().__init__()
        self.register_buffer("pw", torch.tensor([pos_weight]))
        self.dice_w, self.cldice_w = dice_w, cldice_w

    def forward(self, logits, target):
        loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pw)
        if self.dice_w:
            loss = loss + self.dice_w * soft_dice_loss(logits, target)
        if self.cldice_w:
            loss = loss + self.cldice_w * soft_cldice_loss(logits, target)
        return loss


# ------------------------------------------------------------------ inferencia
@torch.no_grad()
def predict(model, items, mean, std, device, use_amp):
    """Probabilidades por imagen completa (con padding a múltiplo de 32)."""
    model.eval()
    out = {}
    for it in items:
        x, (h, w) = pad_to_multiple(normalize(it["img"], mean, std))
        t = torch.from_numpy(x)[None, None].to(device)
        with amp_ctx(device, use_amp):
            logit = model(t)
        out[it["stem"]] = torch.sigmoid(logit.float())[0, 0, :h, :w].cpu().numpy()
    return out


def quick_val(probs, items, rng, max_px=2_000_000):
    """PR-AUC y Dice@0.5 rápidos (escala de sets/) para elegir el mejor checkpoint."""
    from sklearn.metrics import average_precision_score
    y = np.concatenate([it["mask"].ravel() for it in items])
    s = np.concatenate([probs[it["stem"]].ravel() for it in items])
    if len(y) > max_px:
        idx = rng.choice(len(y), max_px, replace=False); y, s = y[idx], s[idx]
    pred = s >= 0.5
    tp = (pred & (y == 1)).sum()
    dice = 2 * tp / max(pred.sum() + y.sum(), 1)
    return float(average_precision_score(y, s)), float(dice)


# ------------------------------------------------------------------ evaluación final
def final_eval(model, val_items, mean, std, device, use_amp, args, cfg, raw_root, run_dir):
    probs = predict(model, val_items, mean, std, device, use_amp)
    items, preds = baseline_eval_items(args.data_dir, raw_root, "val", probs, cfg["baseline"]["eval_scale"])

    y = np.concatenate([it["mask"].ravel() for it in items])
    s = np.concatenate([p["score"].ravel() for p in preds])
    thr_f1, _ = best_f1_threshold(y, s)   # elegido en VALIDACIÓN (no en test)

    report = {}
    for name, thr in [("umbral_0.5", 0.5), ("umbral_F1_val", thr_f1)]:
        for p in preds:
            p["pred"] = (p["score"] >= thr).astype(np.uint8)
        r = evaluate(items, preds, min_precision=cfg["baseline"]["min_precision"])
        report[name] = {"umbral": float(thr), **r["summary"]}
        r["confusion"].to_csv(run_dir / f"confusion_{name}.csv")
        r["per_class"].round(4).to_csv(run_dir / f"por_clase_{name}.csv")
        per_image(items, preds).to_csv(run_dir / f"por_imagen_{name}.csv", index=False)
        if name == "umbral_0.5":
            p_, r_, _ = r["curves"]["pr"]
            i = np.linspace(0, len(p_) - 1, min(len(p_), 4000)).astype(int)
            pd.DataFrame({"recall": r_[i], "precision": p_[i]}).to_csv(run_dir / "curva_pr.csv", index=False)

    (run_dir / "metricas_validacion.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    tabla = pd.DataFrame(report).T
    print("\n=== Validación (mismo protocolo que la línea base: escala "
          f"{cfg['baseline']['eval_scale']}) ===")
    print(tabla[["umbral", "PR-AUC (AP)", "ROC-AUC", f"recall@P>={cfg['baseline']['min_precision']:.2f}",
                 "IoU miotubo", "Dice miotubo", "precision miotubo", "recall miotubo"]].round(4).to_string())
    print("\nNota: 'umbral_F1_val' se eligió con validación; para comparar contra la línea base usa\n"
          "sobre todo las métricas sin umbral (PR-AUC, ROC-AUC).")
    return report


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    args.data_dir, args.out = resolve(args.data_dir), resolve(args.out)
    cfg = load_config(ROOT / "config.json")
    raw_root = find_root(resolve(args.raw))
    device = pick_device(args.device)
    use_amp = (device.type == "cuda") and not args.no_amp
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    run_dir = args.out / f"{args.arch}_{args.encoder}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {device} | AMP: {use_amp} | salida: {run_dir}")

    train_items = load_set(args.data_dir, "train")
    val_items = load_set(args.data_dir, "val")
    print(f"train: {len(train_items)} imgs | val: {len(val_items)} imgs | tamaño {train_items[0]['img'].shape}")

    if args.eval_only:
        ck = torch.load(resolve(args.eval_only), map_location=device, weights_only=False)
        model = build_model(ck["arch"], ck["encoder"], "none").to(device)
        model.load_state_dict(ck["model"])
        final_eval(model, val_items, ck["mean"], ck["std"], device, use_amp, args, cfg, raw_root, run_dir)
        return

    mean, std = norm_stats(train_items, seed=args.seed)
    print(f"normalización (train): media={mean:.2f} std={std:.2f}")

    model = build_model(args.arch, args.encoder, args.encoder_weights).to(device)
    loss_fn = SegLoss(args.pos_weight, args.dice_weight, args.cldice_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    hist, best_ap, bad = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for _ in range(args.steps_per_epoch):
            x, m = make_batch(train_items, args.batch, args.patch, args.p_fg, mean, std, rng)
            x, m = torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx(device, use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), m)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())

        probs = predict(model, val_items, mean, std, device, use_amp)
        ap, dice = quick_val(probs, val_items, rng)
        hist.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_ap=ap, val_dice05=dice,
                         lr=sched.get_last_lr()[0], seg=time.time() - t0))
        mejora = ap > best_ap
        print(f"época {epoch:3d} | loss {hist[-1]['loss']:.4f} | val PR-AUC {ap:.4f} | val Dice@0.5 {dice:.4f}"
              f" | {hist[-1]['seg']:.0f}s{'  *' if mejora else ''}")
        pd.DataFrame(hist).to_csv(run_dir / "historial.csv", index=False)
        if mejora:
            best_ap, bad = ap, 0
            torch.save({"model": model.state_dict(), "arch": args.arch, "encoder": args.encoder,
                        "mean": mean, "std": std, "epoch": epoch, "val_ap": ap, "args": vars(args)},
                       run_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping: {args.patience} épocas sin mejorar.")
                break

    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"\nMejor checkpoint: época {ck['epoch']} (val PR-AUC rápida {ck['val_ap']:.4f})")
    final_eval(model, val_items, mean, std, device, use_amp, args, cfg, raw_root, run_dir)


if __name__ == "__main__":
    main()

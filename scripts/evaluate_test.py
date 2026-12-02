"""Evaluación FINAL en el conjunto de prueba (test) de HGB, U-Net y YOLO11-seg.

Corre una sola vez, con los modelos ya congelados:
  * HGB: se reentrena con splits/train.csv (no se guardó el modelo) y usa su umbral de entrenamiento.
  * U-Net: usa best.pt, con umbral 0.5 y con el umbral F1 calculado en validación.
  * YOLO: usa best.pt; el umbral de confianza se calcula en validación.
Ningún umbral ni parámetro se toca con test. Todos los modelos se evalúan con las mismas imágenes,
las máscaras PNG originales a escala eval_scale (0.25) y las funciones de myotubes.metrics.

Uso (desde la raíz del repo, en Colab):
  python scripts/evaluate_test.py \
      --raw data/raw/vt --splits data/processed/splits \
      --unet-ckpt Unet_resnet34/best.pt \
      --yolo-weights runs/yolo/training/segment_finetune/weights/best.pt

Opcional: --yolo-map calcula además el mAP de máscara de YOLO en test.
Salida: reports/test_eval/ (CSV, JSON y figura).
"""
import argparse
import json
import pathlib
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("pathlib._local", pathlib)   # checkpoints guardados con Python 3.13


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "vt")
    p.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits")
    p.add_argument("--unet-ckpt", type=Path, default=ROOT / "Unet_resnet34" / "best.pt")
    p.add_argument("--yolo-weights", type=Path,
                   default=ROOT / "runs" / "yolo" / "training" / "segment_finetune" / "weights" / "best.pt")
    p.add_argument("--yolo-dataset", type=Path, default=ROOT / "runs" / "yolo" / "dataset_segment",
                   help="Si existe, se verifica que test no se cruce con train/val de YOLO")
    p.add_argument("--out", type=Path, default=ROOT / "reports" / "test_eval")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default=None, help="Por ejemplo: cpu o 0")
    p.add_argument("--yolo-map", action="store_true", help="Calcula también el mAP de máscara de YOLO en test")
    p.add_argument("--stage", default="all", choices=["all", "hgb", "unet", "yolo", "report"],
                   help="Interno: cada modelo corre en su propio proceso")
    return p.parse_args()


# ------------------------------------------------------------------ utilidades comunes
def load_frames(args):
    import pandas as pd
    fr = {s: pd.read_csv(args.splits / f"{s}.csv") for s in ("train", "val", "test")}
    for s, f in fr.items():
        missing = {"stem", "image", "mask"} - set(f.columns)
        if missing:
            raise SystemExit(f"Faltan columnas {missing} en {s}.csv")
    return fr


def gt_items(frame, raw_root, scale):
    from myotubes.io import read_mask, resize
    return [dict(stem=r.stem, mask=resize(read_mask(raw_root / r.mask), scale, is_mask=True))
            for r in frame.itertuples(index=False)]


def check_split(fr, args):
    sets = {k: set(v["stem"]) for k, v in fr.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = sets[a] & sets[b]
        if inter:
            raise SystemExit(f"FUGA: {len(inter)} imágenes están en {a} y {b}: {sorted(inter)[:3]}")
    print({k: len(v) for k, v in sets.items()}, "| sin cruces entre particiones")
    ds = args.yolo_dataset
    if ds.is_dir():
        ytr = {p.stem for p in (ds / "images" / "train").glob("*")}
        yva = {p.stem for p in (ds / "images" / "val").glob("*")}
        if ytr != sets["train"] or yva != sets["val"]:
            print("AVISO: splits/train|val NO coinciden con las del dataset de YOLO "
                  f"(train {len(ytr & sets['train'])}/{len(ytr)}, val {len(yva & sets['val'])}/{len(yva)}).")
            bad = sets["test"] & (ytr | yva)
            if bad:
                raise SystemExit(f"{len(bad)} imágenes de test fueron vistas por YOLO/U-Net en entrenamiento o "
                                 "validación: la partición regenerada no es la usada al entrenar.")
        else:
            print("Partición idéntica a la usada para entrenar YOLO y la U-Net.")


# ------------------------------------------------------------------ etapas por modelo
def stage_hgb(args, cfg):
    from myotubes.baseline import PixelClassifierBaseline, load_items
    fr = load_frames(args)
    sc = cfg["baseline"]["eval_scale"]
    b = cfg["baseline"]
    train = load_items(fr["train"], args.raw, sc)
    model = PixelClassifierBaseline(sigmas=b["sato_sigmas"], min_object_px=b["min_object_px"], seed=cfg["seed"])
    model.fit(train, n_per_class=b["train_pixels_per_class"])
    out = {"thr_default": model.threshold_}
    for s in ("val", "test"):
        items = load_items(fr[s], args.raw, sc)
        out[s] = [model.score(it["img"]) for it in items]
    save_scores(args, "hgb", out, fr)


def stage_unet(args, cfg):
    import cv2
    import torch
    import segmentation_models_pytorch as smp
    from myotubes.io import read_gray, read_mask, resize
    from myotubes.unet_data import normalize, pad_to_multiple
    fr = load_frames(args)
    sc = cfg["baseline"]["eval_scale"]
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.unet_ckpt, map_location=dev, weights_only=False)
    net = getattr(smp, ck["arch"])(encoder_name=ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
    net.load_state_dict(ck["model"]); net.to(dev).eval()
    out = {"thr_default": 0.5}
    for s in ("val", "test"):
        res = []
        for r in fr[s].itertuples(index=False):
            half = resize(read_gray(args.raw / r.image), 0.5)          # misma escala que sets/ (0.5)
            x, (h, w) = pad_to_multiple(normalize(half, ck["mean"], ck["std"]))
            with torch.no_grad():
                p = torch.sigmoid(net(torch.from_numpy(x)[None, None].to(dev)).float())[0, 0, :h, :w].cpu().numpy()
            gt = resize(read_mask(args.raw / r.mask), sc, is_mask=True)
            res.append(cv2.resize(p.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA))
        out[s] = res
    save_scores(args, "unet", out, fr)


def stage_yolo(args, cfg):
    from ultralytics import YOLO
    from evaluate_yolo_pixels import yolo_pixel_score
    from myotubes.io import read_mask, resize
    fr = load_frames(args)
    sc = cfg["baseline"]["eval_scale"]
    model = YOLO(str(args.yolo_weights))
    out = {"thr_default": None}
    for s in ("val", "test"):
        res = []
        for r in fr[s].itertuples(index=False):
            shape = resize(read_mask(args.raw / r.mask), sc, is_mask=True).shape
            res.append(yolo_pixel_score(model, args.raw / r.image, shape, args.imgsz, 0.001, args.device))
        out[s] = res
    save_scores(args, "yolo", out, fr)
    if args.yolo_map:
        yolo_map_test(args, fr["test"], model)


def yolo_map_test(args, test_frame, model):
    import shutil
    d = args.out / "_yolo_test"
    for sub in ("images/test", "labels/test"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for r in test_frame.itertuples(index=False):
        img = args.raw / r.image
        shutil.copy(img, d / "images/test" / f"{r.stem}{img.suffix}")
        lab = args.raw / "labels" / f"{r.stem}.txt"
        if lab.is_file():
            shutil.copy(lab, d / "labels/test" / f"{r.stem}.txt")
    (d / "data.yaml").write_text(f"path: {d.resolve()}\ntrain: images/test\nval: images/test\ntest: images/test\n"
                                 "names:\n  0: miotubo\n")
    kw = dict(data=str(d / "data.yaml"), split="test", imgsz=args.imgsz, verbose=False, plots=False)
    if args.device is not None:
        kw["device"] = args.device
    m = model.val(**kw)
    res = {"mAP50(M)": float(m.seg.map50), "mAP50-95(M)": float(m.seg.map),
           "precision(M)": float(m.seg.mp), "recall(M)": float(m.seg.mr)}
    (args.out / "yolo_map_test.json").write_text(json.dumps(res, indent=2))
    print("YOLO mAP en test:", res)


def save_scores(args, name, out, fr):
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"_scores_{name}.npz",
                        thr_default=np.array(np.nan if out["thr_default"] is None else out["thr_default"]),
                        **{f"{s}_{i}": a for s in ("val", "test") for i, a in enumerate(out[s])})
    print(f"[{name}] puntajes guardados")


def load_scores(args, name, n_val, n_test):
    z = np.load(args.out / f"_scores_{name}.npz")
    thr = float(z["thr_default"])
    return (None if np.isnan(thr) else thr), [z[f"val_{i}"] for i in range(n_val)], [z[f"test_{i}"] for i in range(n_test)]


# ------------------------------------------------------------------ informe
def stage_report(args, cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from myotubes.baseline import best_f1_threshold
    from myotubes.metrics import evaluate, per_image

    fr = load_frames(args)
    sc = cfg["baseline"]["eval_scale"]
    items = {s: gt_items(fr[s], args.raw, sc) for s in ("val", "test")}
    names = {"hgb": "HGB", "unet": "U-Net", "yolo": "YOLO11-seg (fine-tune)"}
    rows, summary, curves = [], {}, {}
    for key, label in names.items():
        thr0, sv, st = load_scores(args, key, len(items["val"]), len(items["test"]))
        yv = np.concatenate([it["mask"].ravel() for it in items["val"]])
        thr_f1, _ = best_f1_threshold(yv, np.concatenate([s.ravel() for s in sv]))   # elegido SOLO en validación
        configs = ([("umbral de entrenamiento" if key == "hgb" else "umbral 0.5", thr0)] if thr0 is not None else []) \
                  + [("umbral F1 de validación", thr_f1)]
        for tname, thr in configs:
            res = {}
            for split, sc_list in (("val", sv), ("test", st)):
                preds = [dict(stem=it["stem"], score=s, pred=(s >= thr).astype(np.uint8))
                         for it, s in zip(items[split], sc_list)]
                r = evaluate(items[split], preds, min_precision=cfg["baseline"]["min_precision"])
                res[split] = r["summary"]
                if split == "test":
                    tag = f"{key}_{'f1val' if 'F1' in tname else 'default'}"
                    r["confusion"].to_csv(args.out / f"confusion_{tag}.csv")
                    per_image(items[split], preds).to_csv(args.out / f"por_imagen_{tag}.csv", index=False)
            rows.append({"modelo": label, "umbral_tipo": tname, "umbral": round(float(thr), 4),
                         **{f"test {k}": v for k, v in res["test"].items()
                            if k in ("PR-AUC (AP)", "ROC-AUC", "IoU miotubo", "Dice miotubo", "precision miotubo", "recall miotubo")},
                         "val Dice miotubo": res["val"]["Dice miotubo"], "prevalencia test": res["test"]["PR-AUC azar (prevalencia)"]})
            summary[f"{label} | {tname}"] = {"umbral": float(thr), "val": res["val"], "test": res["test"]}
        # curvas para la figura (test)
        yt = np.concatenate([it["mask"].ravel() for it in items["test"]]).astype(bool)
        s_t = np.concatenate([s.ravel() for s in st])
        grid = np.linspace(0, 1, 501)
        pos = np.histogram(s_t[yt], bins=grid)[0][::-1].cumsum()[::-1].astype(float)
        neg = np.histogram(s_t[~yt], bins=grid)[0][::-1].cumsum()[::-1].astype(float)
        curves[label] = dict(prec=pos / np.maximum(pos + neg, 1), rec=pos / yt.sum(), dice=2 * pos / np.maximum(pos + neg + yt.sum(), 1))

    df = pd.DataFrame(rows)
    df.round(4).to_csv(args.out / "metricas_test.csv", index=False)
    (args.out / "metricas_test.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for label, c in curves.items():
        ax[0].plot(c["rec"], c["prec"], label=label); ax[1].plot(grid[:-1], c["dice"], label=label)
    ax[0].set(xlabel="recall", ylabel="precisión", title="Precisión–recall (test)", ylim=(0, 1.02))
    ax[1].set(xlabel="umbral", ylabel="Dice de píxel", title="Dice según el umbral (test)")
    ax[0].legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(args.out / "curvas_test.png", dpi=170)

    pd.set_option("display.width", 200)
    print("\n=== PRUEBA (test): métricas de píxel de la clase miotubo ===")
    print(df.round(3).to_string(index=False))
    print(f"\nResultados en {args.out}")


# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    args.raw, args.splits, args.out = [p if p.is_absolute() else ROOT / p for p in (args.raw, args.splits, args.out)]
    from myotubes import load_config
    from myotubes.io import find_root
    cfg = load_config(ROOT / "config.json")
    args.raw = find_root(args.raw)
    if args.stage == "all":
        check_split(load_frames(args), args)
        base = [sys.executable, str(Path(__file__).resolve())] + [a for a in sys.argv[1:]]
        for st in ("hgb", "unet", "yolo", "report"):       # un proceso por etapa (evita conflictos de OpenMP)
            print(f"\n##### etapa: {st}")
            subprocess.run(base + ["--stage", st], check=True)
        return
    {"hgb": stage_hgb, "unet": stage_unet, "yolo": stage_yolo, "report": stage_report}[args.stage](args, cfg)


if __name__ == "__main__":
    main()

"""Evalúa YOLO-seg con las métricas píxel a píxel usadas por las líneas base.

El umbral se calibra en train maximizando F1 ponderado por la prevalencia real,
y las métricas finales se calculan sobre val a la escala configurada.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from myotubes.baseline import best_f1_threshold  # noqa: E402
from myotubes.io import find_root, read_mask, resize  # noqa: E402
from myotubes.metrics import evaluate, per_image  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "vt")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits")
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "runs" / "yolo" / "training" / "segment_finetune" / "weights" / "best.pt",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "yolo_finetune_pixel_metrics")
    parser.add_argument("--eval-scale", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--predict-conf", type=float, default=0.001)
    parser.add_argument("--min-precision", type=float, default=0.80)
    parser.add_argument("--threshold-samples-per-class", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Por ejemplo: cpu o 0")
    return parser.parse_args()


def load_split(path):
    frame = pd.read_csv(path)
    required = {"stem", "image", "mask"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"El split está vacío: {path}")
    return frame


def yolo_pixel_score(model, image_path, eval_shape, imgsz, predict_conf, device):
    options = {
        "source": str(image_path),
        "imgsz": imgsz,
        "conf": predict_conf,
        "retina_masks": True,
        "verbose": False,
    }
    if device is not None:
        options["device"] = device
    result = model.predict(**options)[0]
    score = np.zeros(eval_shape, dtype=np.float32)

    if result.masks is None or result.boxes is None:
        return score

    masks = result.masks.data.detach().cpu().numpy()
    confidences = result.boxes.conf.detach().cpu().numpy()
    original_shape = tuple(result.orig_shape)
    for mask, confidence in zip(masks, confidences):
        if mask.shape != original_shape:
            mask = cv2.resize(mask.astype(np.float32), (original_shape[1], original_shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
        mask_score = mask * float(confidence)
        if mask_score.shape != eval_shape:
            mask_score = cv2.resize(mask_score, (eval_shape[1], eval_shape[0]),
                                    interpolation=cv2.INTER_AREA)
        np.maximum(score, mask_score, out=score)
    return score


def load_mask(mask_path, scale):
    return resize(read_mask(mask_path), scale, is_mask=True)


def make_sample(mask, score, n_per_class, rng):
    labels = mask.ravel()
    scores = score.ravel()
    selected = []
    for category in (0, 1):
        indices = np.flatnonzero(labels == category)
        if indices.size:
            selected.append(rng.choice(indices, min(n_per_class, indices.size), replace=False))
    if not selected:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float32)
    indices = np.concatenate(selected)
    return labels[indices], scores[indices]


def score_split(model, frame, raw_root, scale, imgsz, predict_conf, device, desc):
    items, scores = [], []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc=desc):
        mask = load_mask(raw_root / row.mask, scale)
        score = yolo_pixel_score(
            model, raw_root / row.image, mask.shape, imgsz, predict_conf, device
        )
        items.append({"stem": row.stem, "mask": mask})
        scores.append(score)
    return items, scores


def main():
    args = parse_args()
    raw_root = find_root(args.raw)
    train_frame = load_split(args.splits / "train.csv")
    val_frame = load_split(args.splits / "val.csv")
    if not args.weights.is_file():
        raise FileNotFoundError(f"No se encontraron los pesos: {args.weights}")

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Falta Ultralytics. Instálalo con: pip install ultralytics") from error

    model = YOLO(str(args.weights))
    train_items, train_scores = score_split(
        model, train_frame, raw_root, args.eval_scale, args.imgsz, args.predict_conf,
        args.device, "YOLO train para calibrar umbral",
    )

    total_positive = sum(int(item["mask"].sum()) for item in train_items)
    total_pixels = sum(int(item["mask"].size) for item in train_items)
    prevalence = total_positive / total_pixels
    rng = np.random.default_rng(args.seed)
    samples_per_image_class = max(1, args.threshold_samples_per_class // len(train_items))
    sampled = [
        make_sample(item["mask"], score, samples_per_image_class, rng)
        for item, score in zip(train_items, train_scores)
    ]
    sampled_y = np.concatenate([part[0] for part in sampled if part[0].size])
    sampled_score = np.concatenate([part[1] for part in sampled if part[1].size])
    threshold, train_f1 = best_f1_threshold(sampled_y, sampled_score, prevalence)

    val_items, val_scores = score_split(
        model, val_frame, raw_root, args.eval_scale, args.imgsz, args.predict_conf,
        args.device, "YOLO validación",
    )
    predictions = [
        {"score": score, "pred": (score >= threshold).astype(np.uint8)}
        for score in val_scores
    ]
    result = evaluate(val_items, predictions, min_precision=args.min_precision)
    summary = dict(result["summary"])
    summary["umbral YOLO calibrado en train"] = threshold
    summary["F1 de calibración train"] = train_f1

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary], index=[args.weights.stem]).to_csv(args.output / "metricas_validacion.csv")
    result["confusion"].to_csv(args.output / "confusion.csv")
    result["confusion_norm"].to_csv(args.output / "confusion_normalizada.csv")
    result["per_class"].to_csv(args.output / "metricas_por_clase.csv")
    per_image(val_items, predictions).to_csv(args.output / "metricas_por_imagen.csv", index=False)
    metadata = {
        "weights": str(args.weights),
        "train_split": str(args.splits / "train.csv"),
        "validation_split": str(args.splits / "val.csv"),
        "images_train": len(train_items),
        "images_validation": len(val_items),
        "eval_scale": args.eval_scale,
        "imgsz": args.imgsz,
        "predict_conf_floor": args.predict_conf,
        "pixel_score": "max(instance confidence * rasterized instance mask value) per pixel",
        "threshold_selection": "train only; prevalence-weighted F1, same helper as pixel classifier",
        "threshold": threshold,
        "train_prevalence": prevalence,
        "min_precision": args.min_precision,
    }
    (args.output / "protocolo.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.Series(summary).to_string())
    print(f"Resultados escritos en: {args.output}")


if __name__ == "__main__":
    main()
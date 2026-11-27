"""Datos para la U-Net (sin dependencias de PyTorch): carga de sets/, parches, aumentos y evaluación.

Lee los conjuntos que produce el pipeline (data/processed/sets/{train,val}.csv, escala 0.5).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .io import read_gray, read_mask, resize


def load_set(data_dir, split):
    """Lista de dicts {stem, img uint8, mask uint8 0/1} desde data/processed/sets/<split>.csv."""
    data_dir = Path(data_dir)
    csv = data_dir / "sets" / f"{split}.csv"
    if not csv.is_file():
        raise SystemExit(f"No existe {csv}. Corre: python scripts/run_pipeline.py --steps prepare")
    df = pd.read_csv(csv)
    return [dict(stem=r.stem, img=read_gray(data_dir / r.image), mask=read_mask(data_dir / r.mask))
            for r in df.itertuples(index=False)]


def norm_stats(items, n_per_img=50_000, seed=0):
    """Media y desviación estándar de intensidad, calculadas SOLO con train."""
    rng = np.random.default_rng(seed)
    vals = np.concatenate([rng.choice(it["img"].ravel(), min(n_per_img, it["img"].size), replace=False)
                           for it in items]).astype(np.float32)
    return float(vals.mean()), float(vals.std() + 1e-6)


def normalize(img, mean, std):
    return (img.astype(np.float32) - mean) / std


def _pad_min(a, size, value):
    h, w = a.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)), mode="reflect" if value is None else "constant",
                   **({} if value is None else {"constant_values": value}))
    return a


def sample_patch(item, patch, p_fg, rng):
    """Recorta un parche. Con probabilidad p_fg lo centra en un píxel de miotubo (desbalance)."""
    img, m = _pad_min(item["img"], patch, None), _pad_min(item["mask"], patch, 0)
    h, w = img.shape
    if rng.random() < p_fg and m.any():
        ys, xs = np.nonzero(m)
        k = rng.integers(len(ys))
        cy, cx = ys[k] + rng.integers(-patch // 4, patch // 4 + 1), xs[k] + rng.integers(-patch // 4, patch // 4 + 1)
        y0 = int(np.clip(cy - patch // 2, 0, h - patch)); x0 = int(np.clip(cx - patch // 2, 0, w - patch))
    else:
        y0 = int(rng.integers(0, h - patch + 1)); x0 = int(rng.integers(0, w - patch + 1))
    return img[y0:y0 + patch, x0:x0 + patch], m[y0:y0 + patch, x0:x0 + patch]


def augment(x, m, rng):
    """x: float32 normalizado; m: uint8. Volteos y rotaciones de 90° (orientación ~uniforme en el EDA),
    más brillo/contraste y ruido moderados."""
    if rng.random() < 0.5:
        x, m = x[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        x, m = x[::-1, :], m[::-1, :]
    k = int(rng.integers(4))
    x, m = np.rot90(x, k), np.rot90(m, k)
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-0.15, 0.15)
    if rng.random() < 0.3:
        x = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(m)


def make_batch(items, batch, patch, p_fg, mean, std, rng):
    xs, ms = [], []
    for _ in range(batch):
        it = items[int(rng.integers(len(items)))]
        p, m = sample_patch(it, patch, p_fg, rng)
        x, m = augment(normalize(p, mean, std), m, rng)
        xs.append(x); ms.append(m)
    return np.stack(xs)[:, None], np.stack(ms)[:, None].astype(np.float32)


def pad_to_multiple(x, mult=32):
    h, w = x.shape
    H, W = -(-h // mult) * mult, -(-w // mult) * mult
    return np.pad(x, ((0, H - h), (0, W - w)), mode="reflect"), (h, w)


def baseline_eval_items(data_dir, raw_root, split, probs, eval_scale):
    """Lleva las probabilidades (escala de sets/) a la MISMA resolución y máscaras que la línea base:
    máscara original redimensionada a eval_scale con vecino más cercano."""
    df = pd.read_csv(Path(data_dir) / "splits" / f"{split}.csv").set_index("stem")
    items, preds = [], []
    for stem, p in probs.items():
        r = df.loc[stem]
        gt = resize(read_mask(Path(raw_root) / r["mask"]), eval_scale, is_mask=True)
        s = cv2.resize(p.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        items.append(dict(stem=stem, mask=gt))
        preds.append(dict(stem=stem, score=s))
    return items, preds

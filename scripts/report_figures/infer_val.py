import sys, pathlib, pickle
sys.modules['pathlib._local'] = pathlib
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np, cv2
STAGE=sys.argv[2]
from pathlib import Path
from tqdm import tqdm
from myotubes.io import read_gray, resize
from myotubes.unet_data import normalize, pad_to_multiple
D = Path("runs/yolo/dataset_segment"); S = Path(sys.argv[1]); SC = 0.25

def gt_mask(split, stem, shape):
    h, w = shape; m = np.zeros((h, w), np.uint8)
    for ln in open(D/"labels"/split/f"{stem}.txt"):
        v = list(map(float, ln.split()))[1:]
        if len(v) < 6: continue
        pts = (np.array(v).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m

def load(split):
    out = []
    for p in tqdm(sorted((D/"images"/split).glob("*.png")), desc=split):
        full = read_gray(p); m = gt_mask(split, p.stem, full.shape)
        out.append(dict(stem=p.stem, path=str(p), img=resize(full, SC), mask=resize(m, SC, is_mask=True), full_shape=full.shape))
    return out
train, val = load("train"), load("val")
print("full shape", val[0]["full_shape"])

if STAGE=='hgb':
  from myotubes.baseline import PixelClassifierBaseline
  hgb = PixelClassifierBaseline().fit(train)
  print("HGB thr train", hgb.threshold_)
  hgb_s = {it["stem"]: hgb.score(it["img"]) for it in tqdm(val, desc="hgb")}


  np.savez_compressed(S/'hgb.npz', score=np.stack([hgb_s[it['stem']] for it in val]), thr=hgb.threshold_, stems=[it['stem'] for it in val], img=np.stack([it['img'] for it in val]), gt=np.stack([it['mask'] for it in val])); sys.exit(0)
# U-Net
import torch
import segmentation_models_pytorch as smp
ck = torch.load("Unet_resnet34/best.pt", map_location="cpu", weights_only=False)
net = getattr(smp, ck["arch"])(encoder_name=ck["encoder"], encoder_weights=None, in_channels=1, classes=1)
net.load_state_dict(ck["model"]); net.eval()
unet_s = {}
with torch.no_grad():
    for it in tqdm(val, desc="unet"):
        full = read_gray(it["path"]); half = resize(full, 0.5)
        x, (h, w) = pad_to_multiple(normalize(half, ck["mean"], ck["std"]))
        p = torch.sigmoid(net(torch.from_numpy(x)[None, None]))[0, 0, :h, :w].numpy()
        unet_s[it["stem"]] = cv2.resize(p.astype(np.float32), (it["img"].shape[1], it["img"].shape[0]), interpolation=cv2.INTER_AREA)

# YOLO (fine-tune): puntaje por píxel = máscara * confianza (mismo método que evaluate_yolo_pixels.py)
from ultralytics import YOLO
ym = YOLO("runs/yolo/training/segment_finetune/weights/best.pt")
yolo_s, yolo_inst = {}, {}
for it in tqdm(val, desc="yolo"):
    r = ym.predict(source=it["path"], imgsz=1024, conf=0.001, retina_masks=True, verbose=False, device="cpu")[0]
    sc = np.zeros(it["img"].shape, np.float32); inst = []
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            m = cv2.resize(m.astype(np.float32), (r.orig_shape[1], r.orig_shape[0])) if m.shape != tuple(r.orig_shape) else m
            ms = cv2.resize(m * float(c), (sc.shape[1], sc.shape[0]), interpolation=cv2.INTER_AREA)
            np.maximum(sc, ms, out=sc); inst.append((float(c), cv2.resize(m, (sc.shape[1], sc.shape[0]), interpolation=cv2.INTER_AREA)))
    yolo_s[it["stem"]] = sc; yolo_inst[it["stem"]] = inst
stems = [it["stem"] for it in val]
np.savez_compressed(S/'dl.npz', stems=stems, unet=np.stack([unet_s[s] for s in stems]), yolo=np.stack([yolo_s[s] for s in stems]))
print('done')

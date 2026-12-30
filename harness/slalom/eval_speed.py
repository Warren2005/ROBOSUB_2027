"""Efficiency study (own script). For each slalom model: size/latency, and val row-correct vs input size (threshold re-chosen on VAL per size).
Usage: python eval_speed.py. Test split is NOT used here (selection data)."""
import glob, json, time, numpy as np, torch
from ultralytics import YOLO
from eval_pipeline import *
SIZES = [640, 512, 384]
def pred(model, sp, ks, sz):
    det = {}
    for k in ks:
        f = glob.glob(f'{D}/{sp}/images/{k}.*')[0]; r = model.predict(f, imgsz=sz, conf=0.001, iou=0.6, device='mps', verbose=False)[0]
        det[k] = [(int(c), float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return det
def latency(model, sz, device, n=40):
    f = sorted(glob.glob(f'{D}/val/images/*'))[0]; ms = []
    for i in range(n + 5):
        r = model.predict(f, imgsz=sz, device=device, verbose=False, conf=0.25)[0]
        if i >= 5: ms.append(sum(r.speed.values()))
    return float(np.median(ms))
kv = sorted(vertical_gt('val')); gv = {k: nearest_gt(load_gt('val')[k]) for k in kv}; res = {}
m0 = YOLO(f'{M}/slalom_stock_s0_best.pt'); info = m0.info(verbose=False)
print('params/GFLOPs (640):', info)
for sz in SIZES: print(f'latency ms (pre+inf+post, 1 image, median) imgsz={sz}: MPS {latency(m0, sz, "mps"):.1f} | CPU {latency(m0, sz, "cpu"):.1f}', flush=True)
lat = {sz: dict(mps=latency(m0, sz, 'mps'), cpu=latency(m0, sz, 'cpu')) for sz in SIZES}
models = [(f'A_{i}_s{s}', f'{i}_s{s}', ['rule']) for i in ('stock', 'rs25') for s in range(3)] + [(f'B_{i}_s{s}', f'nearest_{i}_s{s}', ['direct', 'rule']) for i in ('stock', 'rs25') for s in range(3)]
for tag, ck, modes in models:
    model = YOLO(f'{M}/slalom_{ck}_best.pt')
    for sz in SIZES:
        det = pred(model, 'val', kv, sz)
        for mode in modes:
            sw = [score(gv, det, t, mode == 'rule') for t in THRS]; b = max(sw, key=lambda r: (r['row_correct'], r['t']))
            res[f'{tag}|{mode}|{sz}'] = dict(t=b['t'], row_correct=b['row_correct'], boxes=b['boxes_per_img'])
    print(tag, {m: [round(res[f'{tag}|{m}|{z}']['row_correct'], 2) for z in SIZES] for m in modes}, flush=True)
json.dump(dict(latency=lat, val=res), open('results_speed.json', 'w'), indent=1)

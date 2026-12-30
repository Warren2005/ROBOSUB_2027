"""Variant A: existing all-poles models + post-filter to the nearest pole per colour; scored against nearest-only ground truth."""
import sys, glob, os, json
from ultralytics import YOLO
from evallib import *
from classical import vertical_gt
from nearest import nearest_gt, nearest_det
res = {}
for init in ['stock', 'rs25']:
    for seed in range(3):
        n = f'{init}_s{seed}'; model = YOLO(f'/Users/wld/Documents/SubBots/models/slalom/slalom_{n}_best.pt')
        for sp in ['val', 'test']:
            g = load_gt(sp)
            if sp == 'val': g = {k: v for k, v in g.items() if k in vertical_gt('val')}
            gt = {k: nearest_gt(v) for k, v in g.items()}; det = {}
            for f in sorted(glob.glob(f'{D}/{sp}/images/*')):
                k = os.path.basename(f).rsplit('.', 1)[0]
                if k not in gt: continue
                r = model.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]
                det[k] = nearest_det([(int(c), float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)])
            r = evaluate(gt, det); res[f'{n}_{sp}'] = r
            print(n, sp, 'n=%d mAP50 %.3f' % (len(gt), r['mAP50']), {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['red', 'white']}, flush=True)
json.dump(res, open('/Users/wld/Documents/SubBots/harness/slalom/results_nearest_A.json', 'w'), indent=1, default=float)

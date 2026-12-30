"""Usage: python train_nearest.py <stock|rs25> <seed>   (own script: do not use python -I)
Variant B of the 'nearest poles only' change: train on labels reduced to the nearest red + nearest white pole per image
(same train/val images and vertical-pole filter as train_eval.py; locked test labels untouched).
Evaluates on nearest-only ground truth derived from the locked test/val labels at eval time."""
import sys, os, glob, json, csv, shutil
from ultralytics import YOLO
from evallib import *
from classical import vertical_gt
from nearest import nearest_gt, nearest_det
init, seed = sys.argv[1], int(sys.argv[2]); H = '/Users/wld/Documents/SubBots/harness/slalom'; RS25 = '/Users/wld/Documents/SubBots/rs25_ffc.pt'
name = f'nearest_{init}_s{seed}'; N = f'{H}/data_nearest'
for sp in ['train', 'val']:
    os.makedirs(f'{N}/{sp}/images', exist_ok=True); os.makedirs(f'{N}/{sp}/labels', exist_ok=True)
    g = load_gt(sp); keep = vertical_gt(sp); lst = []
    for k in keep:
        src = glob.glob(f'{D}/{sp}/images/{k}.*')[0]; dst = f'{N}/{sp}/images/{os.path.basename(src)}'
        if not os.path.exists(dst): os.symlink(src, dst)
        with open(f'{N}/{sp}/labels/{k}.txt', 'w') as f:
            for c, x0, y0, x1, y1 in nearest_gt(g[k]): f.write(f'{c} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}\n')
        lst.append(dst)
    open(f'{H}/n_{sp}_list.txt', 'w').write('\n'.join(lst) + '\n')
open(f'{H}/nearest_run.yaml', 'w').write(f'path: {N}\ntrain: {H}/n_train_list.txt\nval: {H}/n_val_list.txt\nnames:\n  0: red\n  1: white\n')
m = YOLO('yolo11n.pt') if init == 'stock' else YOLO('yolo11n.yaml').load(RS25)
m.train(data=f'{H}/nearest_run.yaml', epochs=60, patience=15, imgsz=640, batch=16, device='mps', workers=0, seed=seed, deterministic=True,
        project=f'{H}/runs', name=name, exist_ok=True, plots=False, verbose=False, val=True)
model = YOLO(f'{H}/runs/{name}/weights/best.pt')
def predict(sp):
    det = {}
    for f in sorted(glob.glob(f'{D}/{sp}/images/*')):
        r = model.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]; k = os.path.basename(f).rsplit('.', 1)[0]
        det[k] = [(int(c), float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return det
res = {}
for sp in ['val', 'test']:
    g = load_gt(sp)
    if sp == 'val': g = {k: v for k, v in g.items() if k in vertical_gt('val')}
    gt = {k: nearest_gt(v) for k, v in g.items()}; det = predict(sp)
    for tag, d in [('raw', det), ('filtered', {k: nearest_det(v) for k, v in det.items()})]:
        r = evaluate(gt, d); r['n_images'] = len(gt); res[f'{sp}_{tag}'] = r
        print(name, sp, tag, 'n=%d mAP50 %.3f' % (len(gt), r['mAP50']), {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['red', 'white']}, flush=True)
json.dump(res, open(f'{H}/results_{name}.json', 'w'), indent=1, default=float)
shutil.copy(f'{H}/runs/{name}/weights/best.pt', f'/Users/wld/Documents/SubBots/models/slalom/slalom_{name}_best.pt')

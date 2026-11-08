"""Usage: python train_eval.py <stock|rs25|rs25_zeroshot> <seed>
Fine-tunes YOLO11n (detect) for slalom with early stopping on VAL, then evaluates once on all splits with evallib."""
import sys, os, json, glob, csv
from ultralytics import YOLO
from evallib import *
from classical import vertical_gt

init, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
H = '/Users/wld/Documents/SubBots/harness/slalom'; RS25 = '/Users/wld/Documents/SubBots/rs25_ffc.pt'
name = f'{init}_s{seed}'

def img_path(sp, k): return glob.glob(f'{D}/{sp}/images/{k}.*')[0]
if init != 'rs25_zeroshot':
    for sp in ['train', 'val']:  # vertical-pole copies only (drops Roboflow 90-degree rotated copies)
        open(f'{H}/{sp}_list.txt', 'w').write('\n'.join(img_path(sp, k) for k in vertical_gt(sp)) + '\n')
    open(f'{H}/slalom_run.yaml', 'w').write(f'path: {D}\ntrain: {H}/train_list.txt\nval: {H}/val_list.txt\nnames:\n  0: red\n  1: white\n')
    if init == 'stock': m = YOLO('yolo11n.pt')
    else: m = YOLO('yolo11n.yaml').load(RS25)   # transfers backbone/neck/box-branch weights where shapes match
    m.train(data=f'{H}/slalom_run.yaml', epochs=60, patience=15, imgsz=640, batch=16, device='mps', workers=0, seed=seed, deterministic=True,
            project=f'{H}/runs', name=name, exist_ok=True, plots=False, verbose=False, val=True)
    w = f'{H}/runs/{name}/weights/best.pt'
    curve = list(csv.DictReader(open(f'{H}/runs/{name}/results.csv')))
else:
    w, curve = RS25, []
model = YOLO(w)

def predict(sp, zero=False):
    det = {}
    for f in sorted(glob.glob(f'{D}/{sp}/images/*')):
        r = model.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]
        b = r.boxes; k = os.path.basename(f).rsplit('.', 1)[0]
        det[k] = [((0 if zero else int(c)), float(s), *map(float, xyxyn)) for c, s, xyxyn in zip(b.cls, b.conf, b.xyxyn)
                  if (not zero or int(c) == 10)]
    return det
res = {}
for sp, classes in [('train', (0, 1)), ('val', (0, 1)), ('test', (0, 1)), ('test_aug', (0, 1)), ('ext_woollett', (0,)), ('ext_airbnb', (0,))]:
    if init == 'rs25_zeroshot' and sp in ('train', 'val', 'test', 'test_aug'): classes = (0,)
    gt = load_gt(sp)
    if init != 'rs25_zeroshot' and sp in ('train', 'val'): gt = {k: v for k, v in gt.items() if k in vertical_gt(sp)}
    det = predict(sp, zero=(init == 'rs25_zeroshot')); r = evaluate(gt, det, classes=classes); r['ci95_mAP50'] = bootstrap_ci(gt, det, classes, n=500); r['n_images'] = len(gt); res[sp] = r
    print(name, sp, 'n=%d mAP50 %.3f (CI %.2f-%.2f) mAP50-95 %.3f' % (len(gt), r['mAP50'], *r['ci95_mAP50'], r['mAP50_95']), {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['red', 'white'] if c in r}, flush=True)
if curve:
    res['curve'] = [dict(epoch=int(float(c['epoch'])), train_box=float(c['train/box_loss']), val_box=float(c['val/box_loss']), val_mAP50=float(c['metrics/mAP50(B)'])) for c in curve]
    res['best_epoch'] = max(res['curve'], key=lambda c: c['val_mAP50'])['epoch']; res['epochs_run'] = len(curve)
json.dump(res, open(f'{H}/results_{name}.json', 'w'), indent=1, default=float)

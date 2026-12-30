"""Usage: python train_eval.py <stock|rs25> <seed>. Fine-tune YOLO11n (detect) on gate panels (sawfish / shark), early stop on VAL,
evaluate once on all splits with evallib (own script: do not use python -I)."""
import sys, os, json, glob, csv
from ultralytics import YOLO
from evallib import *
init, seed = sys.argv[1], int(sys.argv[2]); H = '/Users/wld/Documents/SubBots/harness/gate'; RS25 = '/Users/wld/Documents/SubBots/rs25_ffc.pt'; name = f'{init}_s{seed}'
m = YOLO('yolo11n.pt') if init == 'stock' else YOLO('yolo11n.yaml').load(RS25)
m.train(data=f'{H}/gate.yaml', epochs=40, patience=12, imgsz=640, batch=16, device='mps', workers=0, seed=seed, deterministic=True,
        project=f'{H}/runs', name=name, exist_ok=True, plots=False, verbose=False, val=True)
model = YOLO(f'{H}/runs/{name}/weights/best.pt'); curve = list(csv.DictReader(open(f'{H}/runs/{name}/results.csv')))
def predict(sp):
    det = {}
    for f in sorted(glob.glob(f'{D}/{sp}/images/*')):
        r = model.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]; k = os.path.basename(f).rsplit('.', 1)[0]
        det[k] = [(int(c), float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return det
res = {}
for sp in ['train', 'val', 'test', 'test_sameday']:
    gt = load_gt(sp); det = predict(sp); r = evaluate(gt, det); r['ci95_mAP50'] = bootstrap_ci(gt, det, n=300); r['n_images'] = len(gt)
    r['panel_any_AP50'] = panel_any_ap50(gt, det); r['icon'] = icon_accuracy(gt, det); res[sp] = r
    print(name, sp, 'n=%d mAP50 %.3f (CI %.2f-%.2f) mAP50-95 %.3f | panel-found AP50 %.3f | find-rate %.2f icon-acc %.2f' % (len(gt), r['mAP50'], *r['ci95_mAP50'], r['mAP50_95'], r['panel_any_AP50'], r['icon']['find_rate'], r['icon']['icon_acc']),
          {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['sawfish', 'shark']}, flush=True)
res['curve'] = [dict(epoch=int(float(c['epoch'])), train_box=float(c['train/box_loss']), val_box=float(c['val/box_loss']), train_cls=float(c['train/cls_loss']), val_cls=float(c['val/cls_loss']), val_mAP50=float(c['metrics/mAP50(B)'])) for c in curve]
res['best_epoch'] = max(res['curve'], key=lambda c: c['val_mAP50'])['epoch']; res['epochs_run'] = len(curve)
json.dump(res, open(f'{H}/results_{name}.json', 'w'), indent=1, default=float)

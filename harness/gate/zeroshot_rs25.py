"""Zero-shot rs25_ffc.pt on the gate-panel splits (gate_saw->sawfish/pointed_nose, gate_shark->shark/round_nose), plus swapped-mapping
check and a near-duplicate contamination check against ALL rs25 images."""
import sys, os, glob, json, warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
from PIL import Image
from evallib import *
m = YOLO('/Users/wld/Documents/SubBots/rs25_ffc.pt'); res = {}
def predict(sp, mapping):
    det = {}
    for f in sorted(glob.glob(f'{D}/{sp}/images/*')):
        r = m.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]; k = os.path.basename(f).rsplit('.', 1)[0]
        det[k] = [(mapping[int(c)], float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn) if int(c) in mapping]
    return det
for sp in ['train', 'val', 'test', 'test_sameday']:
    gt = load_gt(sp); out = {}
    for name, mp in [('saw->0,shark->1', {8: 0, 9: 1}), ('SWAPPED', {8: 1, 9: 0})]:
        det = predict(sp, mp); r = evaluate(gt, det); r['ci95_mAP50'] = bootstrap_ci(gt, det, n=300); r['n_images'] = len(gt); out[name] = r
        print(sp, name, 'n=%d mAP50 %.3f (CI %.2f-%.2f) mAP50-95 %.3f' % (len(gt), r['mAP50'], *r['ci95_mAP50'], r['mAP50_95']), {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['sawfish', 'shark']}, flush=True)
    res[sp] = out
json.dump(res, open('results_zeroshot_rs25.json', 'w'), indent=1, default=float)
# contamination: nearest rs25 image (any, labelled or not) to each held-out gate image
def dh(p, flip=False):
    im = Image.open(p).convert('L').resize((9, 8))
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    px = list(im.getdata()); return sum(1 << i for i, (a, b) in enumerate((px[r*9+c], px[r*9+c+1]) for r in range(8) for c in range(8)) if a > b)
ham = lambda a, b: bin(a ^ b).count('1')
RS = [dh(f) for f in glob.glob('/Users/wld/Documents/SubBots/rs25_dataset/images/*/*/*') if f.lower().endswith(('.png', '.jpg'))]
print('rs25 images hashed:', len(RS))
for sp in ['val', 'test', 'test_sameday']:
    d = [min(ham(dh(f), r) for r in RS) for f in sorted(glob.glob(f'{D}/{sp}/images/*'))]
    print(f'{sp:13s} nearest rs25 image dHash: min {min(d)}, median {sorted(d)[len(d)//2]}; within 6 bits: {sum(x <= 6 for x in d)}/{len(d)}')

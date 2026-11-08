"""Classical colour baseline: HSV threshold -> vertical morphology -> connected components -> aspect/size filter.
Hyper-parameters are chosen by grid search on TRAIN+VAL images only (never test)."""
import cv2, glob, os, json, itertools, numpy as np
from evallib import *

def vertical_gt(split):
    g = load_gt(split); return {k: v for k, v in g.items() if v and sum((b[4]-b[2]) > 1.5*(b[3]-b[1]) for b in v) / len(v) >= 0.99}

def masks(hsv, cls, p):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if cls == 0: m = ((h <= p['hhi']) | (h >= p['hlo'])) & (s >= p['s']) & (v >= p['v']) & (v <= p.get('vmax', 255))
    else:        m = (s <= p['s']) & (v >= p['v'])
    return m.astype(np.uint8) * 255

def detect_cls(hsv, cls, p):
    m = masks(hsv, cls, p)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, p['k'])))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    H, W = m.shape; out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < p['minh'] * H or h < p['ar'] * w: continue
        out.append((cls, float(min(1, h / H) * a / (w * h)), x / W, y / H, (x + w) / W, (y + h) / H))
    return out

def load_hsv(split, keys):
    return {k: cv2.cvtColor(cv2.imread(glob.glob(f'{D}/{split}/images/{k}.*')[0]), cv2.COLOR_BGR2HSV) for k in keys}

if __name__ == '__main__':
    tune = {}
    for sp in ['train', 'val']:
        g = vertical_gt(sp)
        for k, v in g.items(): tune[k] = (sp, v)
    print('tuning images:', len(tune))
    hsv = {k: cv2.cvtColor(cv2.imread(glob.glob(f'{D}/{sp}/images/{k}.*')[0]), cv2.COLOR_BGR2HSV) for k, (sp, _) in tune.items()}
    gt = {k: v for k, (sp, v) in tune.items()}
    grids = {0: dict(hlo=[135, 150, 165, 172], hhi=[8, 15], s=[30, 60, 100], v=[20, 50], k=[15, 31], ar=[3, 5], minh=[0.06]),
             1: dict(s=[40, 70, 100], v=[160, 190, 220], k=[15, 31, 61], ar=[3, 5], minh=[0.06])}
    best = {}
    for c, g in grids.items():
        res = []
        for vals in itertools.product(*g.values()):
            p = dict(zip(g.keys(), vals))
            det = {k: detect_cls(hsv[k], c, p) for k in hsv}
            res.append((evaluate(gt, det, classes=(c,))[NAMES[c]]['AP50'], p))
        res.sort(key=lambda r: -r[0] if r[0] == r[0] else 0); best[c] = res[0][1]
        print(NAMES[c], 'best tune AP50 %.3f' % res[0][0], res[0][1], '| worst %.3f' % res[-1][0])
    json.dump({NAMES[c]: p for c, p in best.items()}, open('classical_params.json', 'w'))
    results = {}
    for sp, classes in [('train', (0, 1)), ('val', (0, 1)), ('test', (0, 1)), ('test_aug', (0, 1)), ('ext_woollett', (0,)), ('ext_airbnb', (0,))]:
        gtall = load_gt(sp); hs = load_hsv(sp, gtall.keys()); det = {k: [d for c in classes for d in detect_cls(hs[k], c, best[c])] for k in gtall}
        r = evaluate(gtall, det, classes=classes); r['ci95_mAP50'] = bootstrap_ci(gtall, det, classes); r['n_images'] = len(gtall); results[sp] = r
        print(sp, 'n=%d mAP50 %.3f (CI %.2f-%.2f) mAP50-95 %.3f' % (len(gtall), r['mAP50'], *r['ci95_mAP50'], r['mAP50_95']), {c: (round(r[c]['AP50'], 3), round(r[c]['P'], 2), round(r[c]['R'], 2)) for c in ['red', 'white'] if c in r})
    json.dump(results, open('results_classical.json', 'w'), indent=1, default=float)

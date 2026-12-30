"""Deployment-style evaluation of the nearest-row slalom pipelines (own script: do not use python -I).
Usage: python eval_pipeline.py
Pipelines per model (output = what the navigation would receive):
  A+rule : all-pole model (stock/rs25_s*), keep boxes >= t, then nearest-row rule
  B      : model trained on nearest-row labels (nearest_*_s*), keep boxes >= t, no rule
  B+rule : same model, keep boxes >= t, then nearest-row rule
Ground truth = nearest_gt(locked labels) (val: vertical-pole images only, as in training).
Threshold t is chosen on VAL ONLY (max row-correct rate; ties -> higher t), then val and test are reported at that t.
Metrics: per-class precision/recall (IoU>=0.5, one-to-one greedy), boxes per image, row-found (every key box matched),
row-correct (every key box matched AND no extra box). Test is scored once, at the val-chosen t. Raw/filtered mAP scripts are kept separately."""
import glob, os, json, numpy as np
from ultralytics import YOLO
from evallib import load_gt, iou, D
from classical import vertical_gt
from nearest import nearest_gt, nearest_det
M = '/Users/wld/Documents/SubBots/models/slalom'; THRS = [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)]

def predict_all(model, sp, keys):
    det = {}
    for k in keys:
        f = glob.glob(f'{D}/{sp}/images/{k}.*')[0]; r = model.predict(f, imgsz=640, conf=0.001, iou=0.6, device='mps', verbose=False)[0]
        det[k] = [(int(c), float(s), *map(float, b)) for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return det

def output(dets, t, rule):
    return nearest_det(dets, t) if rule else [d for d in dets if d[1] >= t]

def match(gt, out):  # greedy one-to-one, same class, IoU>=0.5, highest score first; returns matched count per class
    used = set(); tp = {0: 0, 1: 0}
    for d in sorted(out, key=lambda d: -d[1]):
        best, bj = 0, -1
        for j, g in enumerate(gt):
            if j in used or g[0] != d[0]: continue
            v = iou(d[2:], g[1:])
            if v > best: best, bj = v, j
        if best >= 0.5: used.add(bj); tp[d[0]] += 1
    return tp, len(used)

def score(gts, dets, t, rule):
    tp = {0: 0, 1: 0}; fp = {0: 0, 1: 0}; fn = {0: 0, 1: 0}; nbox = found = correct = 0
    for k, g in gts.items():
        out = output(dets[k], t, rule); m, nm = match(g, out); nbox += len(out)
        for c in (0, 1):
            ng = sum(1 for b in g if b[0] == c); no = sum(1 for d in out if d[0] == c); tp[c] += m[c]; fp[c] += no - m[c]; fn[c] += ng - m[c]
        f = nm == len(g); found += f; correct += f and len(out) == len(g)
    n = len(gts); P = lambda c: tp[c] / max(tp[c] + fp[c], 1); R = lambda c: tp[c] / max(tp[c] + fn[c], 1)
    return dict(t=t, n=n, P_red=P(0), R_red=R(0), P_white=P(1), R_white=R(1), boxes_per_img=nbox / n, row_found=found / n, row_correct=correct / n)

def boot_ci(gts, dets, t, rule, n=500, seed=0):
    rng = np.random.default_rng(seed); ks = list(gts); v = []
    for _ in range(n):
        s = rng.choice(len(ks), len(ks)); v.append(score({i: gts[ks[j]] for i, j in enumerate(s)}, {i: dets[ks[j]] for i, j in enumerate(s)}, t, rule)['row_correct'])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

if __name__ == "__main__":
    keys = {sp: sorted(vertical_gt(sp)) if sp == 'val' else sorted(load_gt(sp)) for sp in ['val', 'test']}
    gts = {sp: {k: nearest_gt(load_gt(sp)[k]) for k in keys[sp]} for sp in keys}
    models = [(f'A_{i}_s{s}', f'{i}_s{s}', ['rule']) for i in ('stock', 'rs25') for s in range(3)] + \
             [(f'B_{i}_s{s}', f'nearest_{i}_s{s}', ['direct', 'rule']) for i in ('stock', 'rs25') for s in range(3)]
    res = {}
    for tag, ck, modes in models:
        p = f'{M}/slalom_{ck}_best.pt'
        if not os.path.exists(p): print('skip (not trained yet):', tag); continue
        model = YOLO(p); det = {sp: predict_all(model, sp, keys[sp]) for sp in keys}
        for mode in modes:
            rule = mode == 'rule'; sweep = [score(gts['val'], det['val'], t, rule) for t in THRS]
            best = max(sweep, key=lambda r: (r['row_correct'], r['t'])); t = best['t']   # chosen on VAL only
            te = score(gts['test'], det['test'], t, rule); te['row_correct_ci95'] = boot_ci(gts['test'], det['test'], t, rule)
            name = f'{tag}|{mode}'; res[name] = dict(chosen_t=t, val=best, test=te, val_sweep=sweep)
            print(f'{name:22s} t={t:.2f} | val row-correct {best["row_correct"]:.2f} found {best["row_found"]:.2f} boxes/img {best["boxes_per_img"]:.1f}'
                  f' | test row-correct {te["row_correct"]:.2f} (CI {te["row_correct_ci95"][0]:.2f}-{te["row_correct_ci95"][1]:.2f}) found {te["row_found"]:.2f}'
                  f' boxes/img {te["boxes_per_img"]:.1f} P/R red {te["P_red"]:.2f}/{te["R_red"]:.2f} white {te["P_white"]:.2f}/{te["R_white"]:.2f}', flush=True)
    json.dump(res, open('/Users/wld/Documents/SubBots/harness/slalom/results_pipeline.json', 'w'), indent=1, default=float)

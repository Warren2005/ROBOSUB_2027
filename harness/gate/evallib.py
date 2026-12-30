"""One evaluator for every method. Detections: dict image_stem -> list of (cls, score, x0, y0, x1, y1) normalised.
Ground truth read from YOLO txt boxes. AP = all-point interpolated, greedy IoU matching (like COCO)."""
import os, glob, collections, numpy as np
D = '/Users/wld/Documents/SubBots/harness/gate/data'
NAMES = {0: 'sawfish', 1: 'shark'}  # Roboflow names: pointed_nose=sawfish panel, round_nose=shark panel

def load_gt(split):
    gt = {}
    for f in sorted(glob.glob(f'{D}/{split}/labels/*.txt')):
        rows = []
        for l in open(f):
            p = l.split()
            if len(p) >= 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:5]); rows.append((c, x - w/2, y - h/2, x + w/2, y + h/2))
        gt[os.path.basename(f)[:-4]] = rows
    return gt

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0

def _match(gt, det, cls, thr):
    recs, npos = [], 0
    for img, g in gt.items():
        gb = [r[1:] for r in g if r[0] == cls]; npos += len(gb); used = [False] * len(gb)
        for d in sorted([d for d in det.get(img, []) if d[0] == cls], key=lambda d: -d[1]):
            best, bj = 0, -1
            for j, b in enumerate(gb):
                if used[j]: continue
                v = iou(d[2:], b)
                if v > best: best, bj = v, j
            if best >= thr: used[bj] = True; recs.append((d[1], 1))
            else: recs.append((d[1], 0))
    return recs, npos

def ap(recs, npos):
    if npos == 0: return float('nan')
    recs = sorted(recs, key=lambda r: -r[0]); tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([1 - r[1] for r in recs])
    rec = tp / npos; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]; return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def evaluate(gt, det, classes=(0, 1), conf=0.25):
    out = {}
    for c in classes:
        a50 = ap(*_match(gt, det, c, 0.5))
        a5095 = float(np.nanmean([ap(*_match(gt, det, c, t)) for t in np.arange(0.5, 0.96, 0.05)]))
        recs, npos = _match(gt, {k: [d for d in v if d[1] >= conf] for k, v in det.items()}, c, 0.5)
        tp = sum(r[1] for r in recs); P = tp / len(recs) if recs else float('nan'); R = tp / npos if npos else float('nan')
        out[NAMES[c]] = dict(AP50=a50, AP50_95=a5095, P=P, R=R, n_gt=npos)
    out['mAP50'] = float(np.nanmean([out[NAMES[c]]['AP50'] for c in classes])); out['mAP50_95'] = float(np.nanmean([out[NAMES[c]]['AP50_95'] for c in classes]))
    return out

def bootstrap_ci(gt, det, classes=(0, 1), n=1000, seed=0):
    """95% CI of mAP50 resampling images."""
    rng = np.random.default_rng(seed); keys = list(gt); vals = []
    for _ in range(n):
        ks = rng.choice(len(keys), len(keys)); g2 = {f'{i}': gt[keys[k]] for i, k in enumerate(ks)}; d2 = {f'{i}': det.get(keys[k], []) for i, k in enumerate(ks)}
        vals.append(np.nanmean([ap(*_match(g2, d2, c, 0.5)) for c in classes]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))

# ---- gate-specific: separate "found a panel" from "named the right icon" ----
def panel_any_ap50(gt, det):
    """AP50 with both classes merged: how well panels are FOUND regardless of which icon."""
    g = {k: [(0, *r[1:]) for r in v] for k, v in gt.items()}; d = {k: [(0, *x[1:]) for x in v] for k, v in det.items()}
    return ap(*_match(g, d, 0, 0.5))

def icon_accuracy(gt, det, conf=0.25):
    """Among GT panels that are found (any detection >= conf with IoU >= 0.5), the fraction whose predicted class is correct.
    Also returns the find-rate (recall regardless of class) and the confusion counts."""
    found = correct = total = 0; conf_m = collections.Counter()
    for k, g in gt.items():
        ds = [x for x in det.get(k, []) if x[1] >= conf]
        for r in g:
            total += 1
            cand = [(iou(x[2:], r[1:]), x) for x in ds]; cand = [c for c in cand if c[0] >= 0.5]
            if not cand: continue
            x = max(cand, key=lambda c: c[0] * 1 + c[1][1] * 0.01)[1]; found += 1; correct += x[0] == r[0]; conf_m[(NAMES[r[0]], NAMES[x[0]])] += 1
    return dict(find_rate=found / total if total else float('nan'), icon_acc=correct / found if found else float('nan'), n_gt=total, confusion={f'{a}->{b}': n for (a, b), n in conf_m.items()})

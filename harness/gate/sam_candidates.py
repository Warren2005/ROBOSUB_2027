"""Candidate gate-FRAME boxes from SAM 2.1 (no frame labels exist). Output is for HUMAN CHECKING, not ground truth.

Pipeline per image:
 1. SAM 2.1-base "segment everything" (grid of point prompts) -> many part masks (posts, crossbar, lane lines, ...).
 2. Anchor = union box U of the labelled panel boxes (sawfish/shark) of that image. (Uses GT panel labels, so this is a
    labelling aid for frames that already have panel labels, not a deployable detector.)
 3. Keep masks that look like frame parts: elongated bbox (long side >= ELONG x short side), mask fills >= FILL of its
    bbox (rejects diagonal lane lines), long side >= MINLEN x panel-union height, centre inside the band
    [U.x1 - BAND*U.w, U.x2 + BAND*U.w].
 4. Candidate frame box = union of kept masks and U. Draw it (red) with the kept masks (cyan) and panels (yellow).
Run: python sam_candidates.py <split> <n_images> [points_stride]      (own script: do not use -I)
Writes outputs/gate/sam2.1_b_candidates/<split>/*.jpg, candidates.json, contact sheets."""
import glob, os, sys, json, time, cv2, numpy as np
from ultralytics.models.sam import SAM2Predictor

ROOT = '/Users/wld/Documents/SubBots'
SPLIT = sys.argv[1]; N = int(sys.argv[2]); STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 20
ELONG, FILL, MINLEN, BAND = 3.0, 0.45, 0.6, 1.0
SKIP = ('1755012456_2', '1755027925_7', '1755028322_7', '1755028287_6', '1755012435_5', '1755012488_9')  # frames used to look at SAM
OUT = f'{ROOT}/outputs/gate/sam2.1_b_candidates/{SPLIT}'; os.makedirs(OUT, exist_ok=True)

def panels(img_path, W, H):
    lf = img_path.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    out = []
    for l in open(lf):
        p = l.split()
        if len(p) >= 5:
            c, x, y, w, h = int(p[0]), *map(float, p[1:5]); out.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return out

fs = [f for f in sorted(glob.glob(f'{ROOT}/harness/gate/data/{SPLIT}/images/*.jpg')) if not os.path.basename(f).startswith(SKIP)]
fs = [f for f in fs if panels(f, 640, 640)]            # need panel labels as anchor
fs = fs[::max(1, len(fs) // N)][:N]
pr = SAM2Predictor(overrides=dict(conf=0.25, task='segment', mode='predict', imgsz=1024, model=f'{ROOT}/models/sam/sam2.1_b.pt',
                                  device='mps', save=False, verbose=False, retina_masks=True))
res = {}
for f in fs:
    im = cv2.imread(f); H, W = im.shape[:2]; P = panels(f, W, H); t = time.time()
    r = pr(source=f, points_stride=STRIDE, conf_thres=0.7, stability_score_thresh=0.85)[0]
    ms = r.masks.data.cpu().numpy() > 0.5
    ux1, uy1 = min(p[1] for p in P), min(p[2] for p in P); ux2, uy2 = max(p[3] for p in P), max(p[4] for p in P)
    uw, uh = ux2 - ux1, uy2 - uy1; kept = []
    for m in ms:
        ys, xs = np.where(m)
        if len(xs) < 30: continue
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max(); w, h = x2 - x1 + 1, y2 - y1 + 1
        if max(w, h) < ELONG * min(w, h) or m.sum() / (w * h) < FILL: continue
        if max(w, h) < MINLEN * uh: continue
        cx = (x1 + x2) / 2
        if not (ux1 - BAND * uw <= cx <= ux2 + BAND * uw): continue
        kept.append((m, [int(x1), int(y1), int(x2), int(y2)]))
    xs1 = [ux1] + [b[0] for _, b in kept]; ys1 = [uy1] + [b[1] for _, b in kept]
    xs2 = [ux2] + [b[2] for _, b in kept]; ys2 = [uy2] + [b[3] for _, b in kept]
    box = [float(min(xs1)), float(min(ys1)), float(max(xs2)), float(max(ys2))]
    ov = im.copy()
    for m, _ in kept: ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    for p in P: cv2.rectangle(ov, (int(p[1]), int(p[2])), (int(p[3]), int(p[4])), (0, 255, 255), 2)
    cv2.rectangle(ov, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), (0, 0, 255), 3)
    name = os.path.basename(f).split('_jpg.rf.')[0]
    cv2.imwrite(f'{OUT}/{name}.jpg', ov)
    res[name] = dict(file=f, box_xyxy=box, n_sam_masks=int(len(ms)), n_kept=len(kept), seconds=round(time.time() - t, 1))
    print(name, len(ms), 'masks', len(kept), 'kept', round(time.time() - t, 1), 's', flush=True)
    json.dump(res, open(f'{OUT}/candidates.json', 'w'), indent=1)
names = sorted(res)
for i in range(0, len(names), 6):
    tiles = [cv2.resize(cv2.imread(f'{OUT}/{n}.jpg'), (480, 480)) for n in names[i:i + 6]]
    while len(tiles) < 6: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f'{OUT}/sheet_{i // 6:02d}.jpg', cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])]))

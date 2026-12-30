"""Usage: python visualize.py <task> <model_name> [split] [conf] [max_images]
Draws detections (solid, coloured by class, label + confidence) and ground truth (thin green) on images and saves them to
outputs/<task>/<model_name>/<split>/ plus a contact sheet. Example: python visualize.py slalom stock_s0 test 0.25
Output layout is shared by all tasks/models: outputs/<task>/<model_name>/<split>/*.jpg and contact_sheet.jpg"""
import sys, os, glob, cv2, numpy as np
from ultralytics import YOLO
ROOT = '/Users/wld/Documents/SubBots'
NAMES = {'slalom': {0: 'red', 1: 'white'}, 'gate': {0: 'sawfish', 1: 'shark'}}
COL = {'slalom': {0: (0, 0, 255), 1: (255, 160, 0)}, 'gate': {0: (0, 140, 255), 1: (255, 0, 200)}}  # BGR
task, name = sys.argv[1], sys.argv[2]; split = sys.argv[3] if len(sys.argv) > 3 else 'test'
conf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 24
m = YOLO(f'{ROOT}/models/{task}/{task}_{name}_best.pt')
files = sorted(glob.glob(f'{ROOT}/harness/{task}/data/{split}/images/*'))
if len(files) > mx: files = [files[i] for i in np.linspace(0, len(files) - 1, mx).astype(int)]
out = f'{ROOT}/outputs/{task}/{name}/{split}'; os.makedirs(out, exist_ok=True); tiles = []
for f in files:
    im = cv2.imread(f); h, w = im.shape[:2]
    lf = f.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    if os.path.exists(lf):
        for ln in open(lf):
            p = ln.split()
            if len(p) >= 5:  # box (5 values) or polygon (>5): use the extent
                v = np.array(p[1:], float); xs, ys = (v[0::2], v[1::2]) if len(p) > 5 else (None, None)
                if len(p) == 5: cx, cy, bw, bh = v; x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
                else: x1, x2, y1, y2 = xs.min() * w, xs.max() * w, ys.min() * h, ys.max() * h
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    r = m.predict(f, imgsz=640, conf=conf, iou=0.6, device='mps', verbose=False)[0]
    for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
        c = int(c); x1, y1, x2, y2 = map(int, b); col = COL[task][c]; cv2.rectangle(im, (x1, y1), (x2, y2), col, 3)
        t = f'{NAMES[task][c]} {float(s):.2f}'; (tw, th), _ = cv2.getTextSize(t, 0, 0.7, 2)
        cv2.rectangle(im, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), col, -1)
        cv2.putText(im, t, (x1 + 3, max(y1 - 5, th + 3)), 0, 0.7, (255, 255, 255), 2)
    cv2.imwrite(f'{out}/{os.path.basename(f).split("_jpg")[0]}.jpg', im); tiles.append(cv2.resize(im, (480, 360)))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(f'{out}/contact_sheet.jpg', np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
print('wrote', len(files), 'images to', out)

"""'Nearest row' rule shared by labels, detections and evaluation.
Handbook 3.2.3: each slalom set is a row WHITE (left), RED (middle), WHITE (right); the AUV passes through one of the two gaps
(white|red or red|white). So the useful targets are the nearest row = nearest red + the white on each side of it.
Nearest = tallest box (all poles have the same real height; a pole cut by the frame edge looks shorter than it is).
Rows are assumed to be roughly fronto-parallel; if no red is visible, the two tallest whites are kept."""
def _pick(items, key_h, key_x, red, side_split=True):
    r = [b for b in items if b[0] == 0]; w = [b for b in items if b[0] == 1]; out = []
    if r:
        red_b = max(r, key=key_h); out.append(red_b); rx = key_x(red_b)
        for side in (-1, 1):
            s = [b for b in w if (key_x(b) - rx) * side > 0]
            if s: out.append(max(s, key=key_h))
    else:
        out += sorted(w, key=key_h, reverse=True)[:2]
    return out
def nearest_gt(rows):              # rows: (cls, x0, y0, x1, y1)
    return _pick(rows, lambda b: b[4] - b[2], lambda b: (b[1] + b[3]) / 2, 0)
def nearest_det(dets, conf=0.25):  # dets: (cls, score, x0, y0, x1, y1)
    return _pick([d for d in dets if d[1] >= conf], lambda d: d[5] - d[3], lambda d: (d[2] + d[4]) / 2, 0)

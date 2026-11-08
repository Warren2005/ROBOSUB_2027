"""Leakage audit for the slalom split."""
import json, glob, os, collections, itertools
from PIL import Image
D = '/Users/wld/Documents/SubBots/harness/slalom'
M = json.load(open(f'{D}/split_manifest.json'))
by = collections.defaultdict(list)
for m in M: by[m['split']].append(m)
ok = True
# 1) source-id disjointness
ids = {s: {m['source'] for m in by[s]} for s in by}
for a, b in itertools.combinations(ids, 2):
    inter = ids[a] & ids[b]
    if inter: print('FAIL shared sources', a, b, len(inter)); ok = False
# 2) time gap between train and any held-out source
tr = [m['rel_t'] for m in by['train']]
for s in ['val', 'test', 'test_aug']:
    gaps = [min(abs(m['rel_t'] - t) for t in tr) for m in by[s]]
    print(f'{s:9s} min time gap to nearest train frame: {min(gaps):.1f}s  (median {sorted(gaps)[len(gaps)//2]:.1f}s)')
    if min(gaps) < 8: print('FAIL gap<8s'); ok = False
# 3) perceptual near-duplicate check (dHash, also vs flipped) between held-out and train
def dhash(p, flip=False):
    im = Image.open(p).convert('L').resize((9, 8))
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    px = list(im.getdata()); return sum(1 << i for i, (a, b) in enumerate((px[r*9+c], px[r*9+c+1]) for r in range(8) for c in range(8)) if a > b)
ham = lambda a, b: bin(a ^ b).count('1')
H = {s: [dhash(f'{D}/data/{s}/images/{m["file"]}') for m in by[s]] for s in ['train', 'val', 'test', 'test_aug']}
Hf = [dhash(f'{D}/data/train/images/{m["file"]}', True) for m in by['train']]
for s in ['val', 'test', 'test_aug']:
    d = [min(min(ham(h, t) for t in H['train']), min(ham(h, t) for t in Hf)) for h in H[s]]
    print(f'{s:9s} nearest-train dHash distance (0-64): min {min(d)}, median {sorted(d)[len(d)//2]}; images <=6 bits: {sum(x <= 6 for x in d)}')
# 4) test images are unaugmented originals
print('test rf origin:', collections.Counter(m['rf_split'] for m in by['test']))
print('AUDIT', 'PASSED' if ok else 'FAILED')

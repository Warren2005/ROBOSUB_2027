"""Leakage audit for the gate split + test checksum lock."""
import json, os, glob, hashlib, itertools, collections, warnings
warnings.filterwarnings('ignore')
from PIL import Image
D = '/Users/wld/Documents/SubBots/harness/gate'
M = json.load(open(f'{D}/split_manifest.json')); by = collections.defaultdict(list)
for m in M: by[m['split']].append(m)
ok = True
ids = {s: {m['source'] for m in v} for s, v in by.items()}
for a, b in itertools.combinations(ids, 2):
    if ids[a] & ids[b]: print('FAIL shared sources', a, b, len(ids[a] & ids[b])); ok = False
rec = {s: sorted({m['rec'] for m in v}) for s, v in by.items()}; print('recordings per split:', rec)
tr = [m['t'] for m in by['train']]
for s in ['val', 'test', 'test_sameday']:
    g = [min(abs(m['t'] - t) for t in tr) for m in by[s]]
    print(f'{s:13s} min time gap to nearest train frame: {min(g)/3600:.2f} h ({min(g):.0f}s); median {sorted(g)[len(g)//2]/3600:.2f} h')
    if min(g) < 15: print('FAIL gap < 15 s'); ok = False
def dh(p, flip=False):
    im = Image.open(p).convert('L').resize((9, 8))
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    px = list(im.getdata()); return sum(1 << i for i, (a, b) in enumerate((px[r*9+c], px[r*9+c+1]) for r in range(8) for c in range(8)) if a > b)
ham = lambda a, b: bin(a ^ b).count('1')
H = {s: [dh(f'{D}/data/{s}/images/{m["file"]}') for m in by[s]] for s in ['train', 'val', 'test', 'test_sameday']}
Hf = [dh(f'{D}/data/train/images/{m["file"]}', True) for m in by['train']]
for s in ['val', 'test', 'test_sameday']:
    d = [min(min(ham(h, t) for t in H['train']), min(ham(h, t) for t in Hf)) for h in H[s]]
    print(f'{s:13s} nearest-train dHash distance: min {min(d)}, median {sorted(d)[len(d)//2]}; images <=6 bits: {sum(x <= 6 for x in d)}')
lock = {}
for s in ['test', 'test_sameday']:
    h = hashlib.sha256()
    for f in sorted(os.listdir(f'{D}/data/{s}/images')): h.update(open(f'{D}/data/{s}/images/{f}', 'rb').read())
    lock[s] = dict(n=len(os.listdir(f'{D}/data/{s}/images')), sha256=h.hexdigest()[:16])
json.dump(lock, open(f'{D}/test_lock.json', 'w'), indent=1); print('locked:', lock)
print('AUDIT', 'PASSED' if ok else 'FAILED')

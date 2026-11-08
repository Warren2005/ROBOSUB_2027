import json, os, hashlib, warnings
warnings.filterwarnings('ignore')
from PIL import Image
D = '/Users/wld/Documents/SubBots/harness/slalom'
M = json.load(open(f'{D}/split_manifest.json'))
def dh(p, flip=False):
    im = Image.open(p).convert('L').resize((9, 8))
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    px = list(im.getdata()); return sum(1 << i for i, (a, b) in enumerate((px[r*9+c], px[r*9+c+1]) for r in range(8) for c in range(8)) if a > b)
ham = lambda a, b: bin(a ^ b).count('1')
tr = [m for m in M if m['split'] == 'train']
T = [dh(f'{D}/data/train/images/{m["file"]}') for m in tr] + [dh(f'{D}/data/train/images/{m["file"]}', True) for m in tr]
removed = []
for m in [m for m in M if m['split'] == 'test_aug']:
    if min(ham(dh(f'{D}/data/test_aug/images/{m["file"]}'), t) for t in T) <= 6:
        os.remove(f'{D}/data/test_aug/images/{m["file"]}'); os.remove(f'{D}/data/test_aug/labels/{m["file"][:-4]}.txt'); removed.append(m['file'])
M = [m for m in M if m['file'] not in removed]
json.dump(M, open(f'{D}/split_manifest.json', 'w'), indent=1)
lock = {}
for sp in ['test', 'test_aug', 'ext_woollett', 'ext_airbnb']:
    h = hashlib.sha256()
    for f in sorted(os.listdir(f'{D}/data/{sp}/images')): h.update(open(f'{D}/data/{sp}/images/{f}', 'rb').read())
    lock[sp] = dict(n=len(os.listdir(f'{D}/data/{sp}/images')), sha256=h.hexdigest()[:16])
json.dump(lock, open(f'{D}/test_lock.json', 'w'), indent=1); print('removed', len(removed), lock)

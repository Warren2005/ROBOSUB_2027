"""Leakage-controlled slalom split. Run with: python -I build_split.py
Time-block split of the AUV slalom recording (single continuous ~669 s session), +8 s buffers,
plus external 2025 Woollett/airbnb red-pipe frames (never trained on)."""
import glob, os, json, shutil, hashlib, collections
from PIL import Image

RF = '/Users/wld/Documents/SubBots/external_data/roboflow/auv-tupvw__slalom_robosub-zpgmf'
RS = '/Users/wld/Documents/SubBots/rs25_dataset'
OUT = '/Users/wld/Documents/SubBots/harness/slalom/data'
BLOCK, BUF = 45, 8.0
TEST_B, VAL_B = {2, 6, 10, 14}, {4, 8, 12}

src = {}
for sp in ['train', 'valid', 'test']:
    for f in glob.glob(f'{RF}/{sp}/images/*.jpg'):
        s = os.path.basename(f).split('_jpg.rf.')[0]; a, b = s.split('_')
        d = src.setdefault(s, dict(src=s, t=int(a) + int(b) / 1e6, rf_split=sp, imgs=[]))
        d['imgs'].append(f)
t0 = min(d['t'] for d in src.values())
for d in src.values():
    d['rel'] = d['t'] - t0; d['block'] = int(d['rel'] // BLOCK)
    d['split'] = 'test' if d['block'] in TEST_B else 'val' if d['block'] in VAL_B else 'train'
# buffers: drop any source within BUF seconds of a source assigned to a DIFFERENT split
S = sorted(src.values(), key=lambda d: d['rel'])
for d in S:
    for o in S:
        if o['split'] != d['split'] and abs(o['rel'] - d['rel']) < BUF and not (d['split'] == 'buffer' or o['split'] == 'buffer'):
            d['_drop'] = True
for d in S:
    if d.get('_drop'): d['split'] = 'buffer'
# primary test = clean originals only (Roboflow valid/test); val/train use every copy
for d in S:
    if d['split'] == 'test' and d['rf_split'] == 'train': d['split'] = 'test_augonly_excluded'

for sp in ['train', 'val', 'test', 'ext_woollett', 'ext_airbnb']:
    shutil.rmtree(f'{OUT}/{sp}', ignore_errors=True)
    os.makedirs(f'{OUT}/{sp}/images'); os.makedirs(f'{OUT}/{sp}/labels')
man = []
for d in S:
    if d['split'] not in ('train', 'val', 'test'): continue
    for f in d['imgs']:
        n = os.path.basename(f); shutil.copy(f, f'{OUT}/{d["split"]}/images/{n}')
        lf = f.replace('/images/', '/labels/')[:-4] + '.txt'
        shutil.copy(lf, f'{OUT}/{d["split"]}/labels/{n[:-4]}.txt')
        man.append(dict(split=d['split'], source=d['src'], rel_t=round(d['rel'], 2), block=d['block'], rf_split=d['rf_split'], file=n))

# external red-pipe frames from rs25 (boxes from polygon min/max; image stretched to 640x640 like the AUV data)
P = json.load(open('/Users/wld/Documents/SubBots/harness/manifest.json'))
for p in P:
    if p['group'] not in ('slalom_woollett', 'slalom_airbnb'): continue
    sp = 'ext_woollett' if p['group'] == 'slalom_woollett' else 'ext_airbnb'
    name = f"{p['group']}_{p['stem']}"
    Image.open(f"{RS}/{p['image']}").convert('RGB').resize((640, 640)).save(f'{OUT}/{sp}/images/{name}.jpg', quality=95)
    lines = []
    for l in open(f"{RS}/{p['label']}"):
        q = l.split()
        if len(q) >= 7 and q[0] == '10':
            xs, ys = [float(v) for v in q[1::2]], [float(v) for v in q[2::2]]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            lines.append(f'0 {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}')
    open(f'{OUT}/{sp}/labels/{name}.txt', 'w').write('\n'.join(lines) + ('\n' if lines else ''))
    man.append(dict(split=sp, source=name, rel_t=None, block=None, rf_split='rs25', file=name + '.jpg'))
json.dump(man, open(f'{OUT}/../split_manifest.json', 'w'), indent=1)
cnt = collections.defaultdict(lambda: [0, set()])
for m in man: cnt[m['split']][0] += 1; cnt[m['split']][1].add(m['source'])
for k, (n, s) in cnt.items(): print(f'{k:14s} {n:4d} images from {len(s):3d} sources')
print('dropped to buffer:', sum(d['split'] == 'buffer' for d in S), '| test augmented-only excluded:', sum(d['split'] == 'test_augonly_excluded' for d in S))
for yaml_name, parts in [('slalom', None)]:
    open(f'{OUT}/../slalom.yaml', 'w').write(f'path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: red\n  1: white\n')

# ---- secondary test: test-block sources that only exist augmented; pick ONE copy per source whose boxes are mostly vertical
os.makedirs(f'{OUT}/test_aug/images', exist_ok=True); os.makedirs(f'{OUT}/test_aug/labels', exist_ok=True)
n_aug = 0
for d in S:
    if d['split'] != 'test_augonly_excluded': continue
    best = None
    for f in d['imgs']:
        lf = f.replace('/images/', '/labels/')[:-4] + '.txt'
        bx = [list(map(float, l.split()[1:])) for l in open(lf) if l.strip()]
        if not bx: continue
        vert = sum(b[3] > 1.5 * b[2] for b in bx) / len(bx)
        if vert >= 0.99 and (best is None or len(bx) > best[0]): best = (len(bx), f, lf)
    if best:
        n = os.path.basename(best[1]); shutil.copy(best[1], f'{OUT}/test_aug/images/{n}'); shutil.copy(best[2], f'{OUT}/test_aug/labels/{n[:-4]}.txt')
        man.append(dict(split='test_aug', source=d['src'], rel_t=round(d['rel'], 2), block=d['block'], rf_split='train(aug)', file=n)); n_aug += 1
json.dump(man, open(f'{OUT}/../split_manifest.json', 'w'), indent=1)
print('test_aug images:', n_aug)

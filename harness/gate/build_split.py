"""Leakage-controlled split for the gate-panel detector (Roboflow auv-tupvw/gate_robosub v3).
Whole recordings / days are held out. Run: python build_split.py   (own script: do not use -I)
Recordings = runs of timestamped frames separated by >60 s. Days: Tue 12 Aug (rec 0,1), Wed 13 Aug (rec 2-7), Thu 14 Aug (rec 8).
  test         : Tue, clean originals only (Roboflow valid/test files)  -> cross-day test (primary)
  test_sameday : two 100 s blocks of Thu rec 8 (+15 s buffers), clean originals only
  val          : Wed recs 4-7 (early stopping only), one copy per source, strided
  train        : rec 8 outside held-out blocks/buffers + Wed recs 2,3; one copy per source (strided) + clean originals
Excluded: 98 non-timestamp sources (frame_*, gate_fish_test_*): origin unknown, cannot be audited."""
import glob, os, re, shutil, json, random, collections, datetime
RF = '/Users/wld/Documents/SubBots/external_data/roboflow/auv-tupvw__gate_robosub-5vkn2'
OUT = '/Users/wld/Documents/SubBots/harness/gate/data'
random.seed(0)
TRAIN_STRIDE, VAL_STRIDE = 4, 2
BLOCKS = [(400, 500), (900, 1000)]; BUF = 15.0

src = {}
for sp in ['train', 'valid', 'test']:
    for f in glob.glob(f'{RF}/{sp}/images/*.jpg'):
        s = os.path.basename(f).split('_jpg.rf.')[0]
        if not re.fullmatch(r'\d+_\d+', s): continue
        a, b = s.split('_'); d = src.setdefault(s, dict(src=s, t=int(a) + int(b) / 1e6, imgs=[]))
        d['imgs'].append((sp, f))
S = sorted(src.values(), key=lambda d: d['t'])
rec = 0
for i, d in enumerate(S):
    if i and d['t'] - S[i-1]['t'] > 60: rec += 1
    d['rec'] = rec
R8 = [d for d in S if d['rec'] == 8]; t8 = R8[0]['t']
for d in S: d['rel8'] = d['t'] - t8 if d['rec'] == 8 else None
def in_block(rel, pad=0): return any(lo - pad <= rel < hi + pad for lo, hi in BLOCKS)
def clean(d): return [f for sp, f in d['imgs'] if sp != 'train']
for d in S:
    if d['rec'] in (0, 1): d['split'] = 'test'
    elif d['rec'] in (4, 5, 6, 7): d['split'] = 'val'
    elif d['rec'] in (2, 3): d['split'] = 'train'
    elif d['rec'] == 8:
        if in_block(d['rel8']): d['split'] = 'test_sameday'
        elif in_block(d['rel8'], BUF): d['split'] = 'buffer'
        else: d['split'] = 'train'

def boxes(lf): return [list(map(float, l.split()[1:5])) for l in open(lf) if l.strip()]
def lab(f): return f.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
def pick_copy(d):  # one copy: prefer clean original; else the copy with most boxes whose panels are upright (h>w)
    if clean(d): return clean(d)[0]
    best = None
    for sp, f in d['imgs']:
        bx = boxes(lab(f))
        if bx and all(b[3] > b[2] for b in bx) and (best is None or len(bx) > best[0]): best = (len(bx), f)
    return best[1] if best else None

for sp in ['train', 'val', 'test', 'test_sameday']:
    shutil.rmtree(f'{OUT}/{sp}', ignore_errors=True); os.makedirs(f'{OUT}/{sp}/images'); os.makedirs(f'{OUT}/{sp}/labels')
man = []; k = collections.Counter()
for d in S:
    sp = d['split']
    if sp in ('test', 'test_sameday'):
        files = clean(d)           # clean originals only
    elif sp in ('train', 'val'):
        k[sp] += 1
        if k[sp] % (TRAIN_STRIDE if sp == 'train' else VAL_STRIDE): continue
        f = pick_copy(d); files = [f] if f else []
    else: continue
    for f in files:
        n = os.path.basename(f); shutil.copy(f, f'{OUT}/{sp}/images/{n}'); shutil.copy(lab(f), f'{OUT}/{sp}/labels/{n[:-4]}.txt')
        man.append(dict(split=sp, source=d['src'], rec=d['rec'], t=d['t'], file=n,
                        day=(datetime.datetime.utcfromtimestamp(d['t']) - datetime.timedelta(hours=7)).strftime('%a %m-%d')))
json.dump(man, open('split_manifest.json', 'w'), indent=1)
cnt = collections.defaultdict(lambda: [0, set(), collections.Counter()])
for m in man:
    c = cnt[m['split']]; c[0] += 1; c[1].add(m['source']); c[2][m['day']] += 1
    for l in open(f'{OUT}/{m["split"]}/labels/{m["file"][:-4]}.txt'):
        if l.strip(): c[2]['cls' + l.split()[0]] += 1
for s, (n, ss, c) in cnt.items(): print(f'{s:13s} {n:4d} images, {len(ss):4d} sources, {dict(c)}')
open('gate.yaml', 'w').write(f'path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: sawfish\n  1: shark\n')

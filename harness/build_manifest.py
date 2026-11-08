"""Build a fixed, leak-free split manifest for the rs25 data.
Splits (by SOURCE CLIP, never by frame):
  test_clip     : whole clips held out (unseen-video test)
  test_woollett : last 30% (by frame index) of each single-clip Woollett set, after a gap
  gap           : frames within GAP indices before the Woollett test block (discarded)
  train         : everything else
Only images that have a matching label file are used (405 of 1241 images).
"""
import json, csv, collections
from groups import *

HOLDOUT_CLIPS = {'gate_both_airbnb', 'gate_shark_lab', 'torp_lab', 'slalom_airbnb', 'background_akron'}
WOOLLETT = {'woollett_gate', 'slalom_woollett', 'woollett_background'}
TEST_FRAC, GAP = 0.30, 30

P = load_pairs()
for p in P: p['split'] = 'train'
for p in P:
    if p['group'] in HOLDOUT_CLIPS: p['split'] = 'test_clip'
for g in WOOLLETT:
    items = sorted([p for p in P if p['group'] == g], key=lambda p: p['frame'])
    k = int(round(len(items) * (1 - TEST_FRAC)))
    cut = items[k]['frame']
    for p in items:
        if p['frame'] >= cut: p['split'] = 'test_woollett'
        elif p['frame'] > cut - GAP: p['split'] = 'gap'

json.dump(P, open('manifest.json', 'w'), indent=1)
with open('manifest.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['split', 'group', 'folder', 'frame', 'orig_split', 'image', 'label', 'n_instances'])
    for p in P: w.writerow([p['split'], p['group'], p['folder'], p['frame'], p['orig_split'], p['image'], p['label'], len(p['classes'])])

# data.yaml + image lists (labels resolved by Ultralytics via images/ -> labels/ path swap)
names = {0:'Bin',1:'Bin_saw',2:'Bin_shark',3:'Torpedo_shark_top',4:'Torpedo_saw_top',5:'bin_pink',6:'bin_yellow',
         7:'bottle_yellow',8:'gate_saw',9:'gate_shark',10:'slalom_red',11:'spoon_pink',12:'torpedo_hole'}
def write_list(name, items):
    open(f'{name}.txt', 'w').write('\n'.join(f'{ROOT}/{p["image"]}' for p in items) + '\n')
    open(f'{name}.yaml', 'w').write(f'path: {ROOT}\ntrain: {os.getcwd()}/{name}.txt\nval: {os.getcwd()}/{name}.txt\nnames:\n' +
                                    ''.join(f'  {k}: {v}\n' for k, v in names.items()))
for s in ['train', 'test_clip', 'test_woollett']:
    write_list(s, [p for p in P if p['split'] == s])
write_list('origsplit_train', [p for p in P if p['orig_split'] == 'train'])
write_list('origsplit_val',   [p for p in P if p['orig_split'] == 'val'])

# summary
tab = collections.defaultdict(collections.Counter)
for p in P:
    tab[p['split']]['images'] += 1
    for c in p['classes']: tab[p['split']][names[int(c)]] += 1
for s, c in tab.items(): print(f'{s:14s}', dict(c))
print('\nheld-out clips:', sorted(HOLDOUT_CLIPS)); print('Woollett cut frames:', {g: min(p['frame'] for p in P if p['group']==g and p['split']=='test_woollett') for g in WOOLLETT})

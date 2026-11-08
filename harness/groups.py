import os, re
ROOT = '/Users/wld/Documents/SubBots/rs25_dataset'

def group_of(folder):
    """Merge chunk folders (e.g. torp_saw_top_100-149) into one source clip/series."""
    f = folder
    if f.startswith('torp_saw_top_lab'): return 'torp_lab'
    if f.startswith('torp_saw_top_'):    return 'torp_series_A'
    if f.startswith('torpedo_saw_top_airbnb'): return 'torp_airbnb'
    if f.startswith('gate_saw_airbnb'):  return 'gate_saw_airbnb'
    if f.startswith('gate_shark_airbnb'):return 'gate_shark_airbnb'
    if f.startswith('gate_both_airbnb'): return 'gate_both_airbnb'
    if f.startswith('gate_saw_lab'):     return 'gate_saw_lab'
    if f.startswith('gate_shark_lab'):   return 'gate_shark_lab'
    return f  # slalom_airbnb, slalom_woollett, woollett_gate, woollett_background, background_akron

def frame_index(stem, folder):
    """Frame number in the filename; for chunk folders add the chunk's start offset."""
    n = int(re.sub(r'\D', '', stem) or 0)
    m = re.search(r'_(\d+)[-_](\d+)$', folder)
    return n + (int(m.group(1)) if m else 0)

def load_pairs():
    ls = lambda p: {os.path.splitext(f)[0]: f for f in os.listdir(p) if not f.startswith('.')}
    out = []
    for sp in ['train', 'val']:
        for d in sorted(os.listdir(f'{ROOT}/images/{sp}')):
            if d.startswith('.'): continue
            im, lb = ls(f'{ROOT}/images/{sp}/{d}'), ls(f'{ROOT}/labels/{sp}/{d}')
            for k in sorted(im.keys() & lb.keys()):
                classes = [l.split()[0] for l in open(f'{ROOT}/labels/{sp}/{d}/{lb[k]}') if l.split()]
                out.append(dict(orig_split=sp, folder=d, group=group_of(d), stem=k,
                                frame=frame_index(k, d),
                                image=f'images/{sp}/{d}/{im[k]}', label=f'labels/{sp}/{d}/{lb[k]}',
                                classes=classes))
    return out

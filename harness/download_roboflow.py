"""Download public Roboflow Universe datasets (YOLO format) into external_data/roboflow/.
Reads the key from the ROBOFLOW_API_KEY environment variable (never stored in a file).
Usage:  ROBOFLOW_API_KEY=... python download_roboflow.py [--list]
Skips datasets whose export exceeds MAX_MB or if free disk would drop below MIN_FREE_GB.
Writes external_data/roboflow/_download_log.json with licence/size info per dataset.
"""
import os, sys, json, shutil, urllib.request, zipfile

KEY = os.environ.get('ROBOFLOW_API_KEY')
if not KEY:
    sys.exit('Set ROBOFLOW_API_KEY first (export ROBOFLOW_API_KEY=...)')
OUT = '/Users/wld/Documents/SubBots/external_data/roboflow'
FORMAT = 'yolov8'
MAX_MB, MIN_FREE_GB = 1500, 5

# Ordered by relevance to Tier-1 tasks. Skipped on purpose: robocats-mcupa/robosub-2024 and
# robosub-club/bmw-robosub-pool-images (same 1,370 TRANSDEC images already downloaded),
# robosub/task_2_gate (subset of w-o-octagon), mcgill prelabeled-robosub2025 and robosub-vto4l/gt-robosub-2024
# (empty, no versions), duke-robotics-club-2023 (22k images, half simulated).
DATASETS = [
    ('auv-tupvw', 'slalom_robosub-zpgmf'),
    ('auv-tupvw', 'path_marker_robosub-a5r3x'),
    ('auv-tupvw', 'bin_robosub-hwsra'),
    ('auv-tupvw', 'gate_robosub-5vkn2'),
    ('auv-tupvw', 'torpedo_robosub-jxnsi'),
    ('auv-tupvw', 'octagon_table-q1amv'),
    ('auv-tupvw', 'octogon_fish-spkpj'),
    ('auviitb2-sc8ke', 'robosub_bin_pool'),
    ('uw-deep-blue', 'robosub-2025'),
    ('robosub', 'w-o-octagon'),
    ('robosub-vto4l', 'gt-mrg-robosub-2023'),
    ('auviitb', 'robosub_gate_buoy_2023'),
    ('ur-at-b-robosub', 'robosub-2022'),
    ('auv-tupvw', 'bin-images-segmentation'),
    ('auv-tupvw', 'torpedo-1gpcb'),
]
log_path_note = 'rerun with project names as args to fetch only those'

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'subbots-cv/1.0'}), timeout=300) as r:
        return r.read()

def free_gb(path):
    return shutil.disk_usage(path).free / 2**30

os.makedirs(OUT, exist_ok=True)
LOGF = f'{OUT}/_download_log.json'
log = json.load(open(LOGF)) if os.path.exists(LOGF) else {}  # keep earlier results when re-running a subset
ONLY = [a for a in sys.argv[1:] if not a.startswith('--')]  # optional: only these project names
for ws, proj in DATASETS:
    tag = f'{ws}/{proj}'
    info = {}
    if ONLY and proj not in ONLY: continue
    try:
        meta = json.loads(get(f'https://api.roboflow.com/{ws}/{proj}?api_key={KEY}'))
        p, versions = meta.get('project', {}), meta.get('versions', [])
        info = dict(license=p.get('license'), images=p.get('images'), classes=p.get('classes'), type=p.get('type'))
        if '--list' in sys.argv:
            log[tag] = info; print(tag, info); continue
        if not versions: raise RuntimeError('no versions')
        ver = max(int(v['id'].split('/')[-1]) for v in versions)
        import time
        exp = None
        for _ in range(12):  # Roboflow generates the export on first request; poll until the link appears
            exp = json.loads(get(f'https://api.roboflow.com/{ws}/{proj}/{ver}/{FORMAT}?api_key={KEY}')).get('export')
            if exp and exp.get('link'): break
            time.sleep(10)
        if not exp or not exp.get('link'): raise RuntimeError('export not ready after retries')
        size_mb = exp.get('size')
        info.update(version=ver, export_size_mb=size_mb)
        if size_mb and size_mb > MAX_MB: raise RuntimeError(f'export {size_mb} MB > limit {MAX_MB} MB, skipped')
        if free_gb(OUT) - (size_mb or 0) * 2 / 1024 < MIN_FREE_GB: raise RuntimeError('not enough free disk, skipped')
        dest = f'{OUT}/{ws}__{proj}'
        os.makedirs(dest, exist_ok=True)
        tmp = f'{dest}/_dl.zip'
        with urllib.request.urlopen(urllib.request.Request(exp['link'], headers={'User-Agent': 'subbots-cv/1.0'}), timeout=600) as r, open(tmp, 'wb') as f:
            shutil.copyfileobj(r, f)
        zipfile.ZipFile(tmp).extractall(dest); os.remove(tmp)
        info.update(path=dest, status='ok'); print('OK  ', tag, info)
    except Exception as e:
        info = dict(info, status='failed', error=str(e)[:200]); print('FAIL', tag, info)
    log[tag] = info
    json.dump(log, open(f'{OUT}/_download_log.json', 'w'), indent=1)

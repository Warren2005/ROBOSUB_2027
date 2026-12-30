# ROBOSUB_2027 - computer-vision pipelines for the UBC SubBots AUV

Computer-vision work for the UBC SubBots autonomous underwater vehicle (RoboSub competition). The pipelines are first built
and validated against the **RoboSub 2026** handbook using existing/public data, then fine-tuned for **2027** once that
handbook is released, and fine-tuned again on pool recordings before the event.

The complete build record (every design decision, alternatives weighed, procedures, numbers) is kept in `REFERENCE.md`
(local only, git-ignored).

## Status (update when it changes)
| Area | State |
|---|---|
| Competition analysis, task priority tiers | Done |
| Data inventory (2025 data + 15 external datasets) | Done |
| Leak-free evaluation harness (slalom) | Done, test sets locked |
| Slalom detector (red + white pipes) | Done: colour baseline fails (~0.01 mAP50); YOLO11n fine-tune test mAP50 0.96 (stock) / 0.98 (rs25 init) over 3 seeds on a 14-image same-pool test; clean cross-pool red AP50 about 0.78-0.84; operating threshold not yet set. Nearest-row change (handbook: rows of white-red-white): all-pole model + rule vs model trained on nearest-row labels, both about 0.84-0.88 row-correct on val (76 imgs), no clear winner; see harness/slalom/eval_pipeline.py |
| Gate panel / role-icon detector | Done: cross-day test (107 imgs) mAP50 0.954 (stock) / 0.931 (rs25), panels found 96-98%, icon named correctly 99-100%; same pool/camera/panels on all days |
| Gate frame | Needs manual annotation (required, deferred): SAM 2.1 pseudo-labels were tried and failed a manual check |
| Torpedoes, bins, octagon | Not started |

## What CV is for, by task (2026 handbook, points from section 4.2)
**Tier 1, CV critical:** Gate (role icons), Slalom (~1,800), Bins (~2,600), Torpedoes (~3,800), Octagon (~5,000).
**Tier 2, better with CV:** path markers, return home, station keeping.
**Tier 3, CV is a nice touch:** coin flip, style points, pinger localisation, weight, inter-vehicle communication.

## Approach
Layered, year-independent perception so that 2027 mostly needs retraining of small pieces:
1. Geometry and colour primitives (known object sizes give range and bearing).
2. Class-agnostic detectors fine-tuned from existing labels (pole, board, opening, container, path).
3. Icon recognition by reference-image matching, with the reference images swapped each year.
4. Pseudo-labelling of existing unlabeled frames with foundation models.
5. Tracking and decision logic with confidence gating and the handbook's coin-flip fallback for the role.

## Repository layout
```
REFERENCE.md              full build record (git-ignored, local)
requirements.txt          pinned versions used for the reported results
harness/                  first evaluation harness over the 2025 data (manifest, evaluate.py)
harness/download_roboflow.py   downloads public Roboflow datasets (key via ROBOFLOW_API_KEY env var)
harness/slalom/           slalom experiment: build_split.py, audit.py, evallib.py, classical.py, train_eval.py
harness/visualize.py      draws predicted boxes (and ground truth) on images -> outputs/<task>/<model>/<split>/ (git-ignored)
harness/gate/             gate panel / icon experiment: build_split.py, audit.py, evallib.py, zeroshot_rs25.py, train_eval.py
external_data/SOURCES.md  licence/source log of external datasets (data itself is git-ignored)
outputs/<task>/<model>/<split>/   rendered detection images + contact_sheet.jpg (git-ignored)
models/slalom/, models/gate/   trained checkpoints, 3 seeds each of stock-initialised and rs25-initialised (git-ignored, *.pt)
```
Data (`rs25_dataset/`, `external_data/`, `harness/slalom/data/`) and model weights (`*.pt`) are not in git.

## Reproducing the slalom experiment
```
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
export ROBOFLOW_API_KEY=...            # your own key; never commit it
python harness/download_roboflow.py slalom_robosub-zpgmf
cd harness/slalom
python build_split.py && python prune_and_lock.py && python audit.py
python classical.py                    # colour baseline
./run_all.sh                           # 2 initialisations x 3 seeds
```
Note: scripts currently use absolute paths under `/Users/wld/Documents/SubBots`; edit the constants at the top of each
script on another machine.

## Evaluation principles
- Split by time block or source clip, with buffers; never by random frame (neighbouring video frames are near-duplicates).
- Lock test sets with checksums before training. Tune only on train/val.
- Roboflow exports contain augmented copies in train: keep copies of one source together.
- Score contaminated data (anything the model trained on) separately and label it as such.
- Report confidence intervals or seed spread; our test sets are small.
- mAP50 is the loose overlap score (IoU >= 0.5); mAP50-95 averages stricter thresholds. For thin objects like the
  slalom pipes (about 14 px wide) the strict score is far lower even when detection is reliable.

## Pool-time fine-tuning protocol
Planned opportunities: (a) recordings in the competition pool 1-2 days before the event, (b) recordings of the exact
course built at the UBC pool once the handbook is released. Cautions to follow:
1. **Hold out a time block** of the new recordings, with a buffer so neighbouring frames do not leak, so you can see whether
   the fine-tune really helps. A model fine-tuned and tested on the same minutes of footage proves nothing.
2. **Prepare the labelling pipeline before the event.** Time is the bottleneck: pre-label with the current model, then
   correct by hand. Have the scripts and a labelling tool ready.
3. **Record varied footage:** different distances, angles, depths and lighting, both cameras, and negatives (frames with no
   targets). Few frames from a single view overfit that view.
4. **Avoid forgetting.** Fine-tune on the new data mixed with some earlier data, and re-run the existing locked test sets
   to confirm nothing regressed.
5. **UBC pool != competition pool.** Use the UBC course for a first fine-tune and the competition pool for the final pass.
6. **Check recall at the operating confidence threshold**, not just mAP: a missed pipe costs more than a loose box.
7. **Validate the robot side:** inference speed on the vehicle hardware and the detection-to-control loop, which the
   offline scores do not cover.
8. Keep every fine-tuned checkpoint with its data manifest and scores so you can roll back.

## Data and licences
External datasets used so far are CC BY 4.0 (attribution required: the Roboflow sets and SODD) or MIT (TRANSDEC, RoboSub 2022);
see `external_data/SOURCES.md`. Ultralytics YOLO is AGPL-3.0; check this matters for how the team distributes code.

## Security
API keys go in environment variables only. If a key is ever pasted into a chat or file, rotate it.

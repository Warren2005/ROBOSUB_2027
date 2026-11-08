# External data log (collected 2026-11-08)

## Downloaded
| Folder | Source | License | Size | Content | Relevance |
|---|---|---|---|---|---|
| robosub_transdec_dataset/ | https://github.com/beaverauv/robosub_transdec_dataset | MIT | 1,713 images (1,229 with labels), VOC XML boxes | buoy_red 838, buoy_green 445, qual_gate (vertical posts) 380, channel 229, buoy_yellow 140, torpedo_hole 107, torpedo_target 31, torpedo_cover 21, bin_cover 13, bin 9 | Vertical poles (qual_gate posts), torpedo boards with square openings. Old props (about 2016-17), mostly open-water TRANSDEC, a few synthetic renders. Bins almost absent. |
| sodd/extracted/SODD/ | https://zenodo.org/records/10230328 | CC BY 4.0 | 3,168 images, 6 classes (YOLO boxes) | propeller, pipe (horizontal, lying), net, QR/fiducial boards, small robot parts | Low. Murky tank, horizontal pipes, no slalom/gate/bin/torpedo equivalents. |

## Roboflow Universe (external_data/roboflow/<workspace>__<project>/, YOLOv8 format, via harness/download_roboflow.py)
NOTE: Roboflow exports contain augmented copies in train (about 2x source images). valid/test are not augmented.
Group by the source filename (text before ".rf.") when splitting to avoid leakage.
| Project | Licence | Source imgs | Classes | Task |
|---|---|---|---|---|
| auv-tupvw/slalom_robosub-zpgmf | CC BY 4.0 | 310 | red, white | Slalom |
| auv-tupvw/path_marker_robosub-a5r3x | CC BY 4.0 | 524 | path_marker | Path |
| auv-tupvw/bin_robosub-hwsra | CC BY 4.0 | 4,257 | bin, pointy_nose, round_nose | Bins (2025 icons) |
| auv-tupvw/bin-images-segmentation | CC BY 4.0 | 9,453 | bin, pointy_nose, round_nose (masks) | Bins |
| auv-tupvw/gate_robosub-5vkn2 | CC BY 4.0 | 2,835 | pointed_nose, round_nose | Gate panels |
| auv-tupvw/torpedo_robosub-jxnsi | CC BY 4.0 | 3,879 | flex, hole | Torpedoes |
| auv-tupvw/torpedo-1gpcb | CC BY 4.0 | 8,189 | hole, torpedoFlex | Torpedoes |
| auv-tupvw/octagon_table-q1amv | CC BY 4.0 | 667 | bottle, fallen_bottle, ladle, table | Octagon |
| auv-tupvw/octogon_fish-spkpj | CC BY 4.0 | 727 | sawfish, shark | Octagon images |
| auviitb2-sc8ke/robosub_bin_pool | CC BY 4.0 | 1,129 | bin, red_box, blue_box | Bins |
| robosub/w-o-octagon | CC BY 4.0 | 4,432 | 22 classes (Bin*, Buoy*, Gate*, Torpedo_1/2, Opened/Closed...) | 2023 props, many tasks |
| robosub-vto4l/gt-mrg-robosub-2023 | CC BY 4.0 | 395 | BIN, GATE, MAPS, OCTOGON, PATH (masks) | 2023 props |
| auviitb/robosub_gate_buoy_2023 | CC BY 4.0 | 1,413 | Abydos/Earth gates and symbols, buoy | Gate icon analogue (2023) |
| uw-deep-blue/robosub-2025 | CC BY 4.0 | 280 | (no class list in metadata; check labels) | Gate |
| ur-at-b-robosub/robosub-2022 | MIT | 38 | gate and torpedo variants | tiny |
Skipped: robocats-mcupa/robosub-2024 and robosub-club/bmw-robosub-pool-images (same 1,370 images as TRANSDEC), robosub/task_2_gate (subset of w-o-octagon),
mcgill-robotics-auv/prelabeled-robosub2025 and robosub-vto4l/gt-robosub-2024 (empty projects, no versions), duke-robotics-club-2023/robosub-2023 (22k images, half simulated).

## Not downloaded (blocked or needs account)
- COU (UMN DRUM, DOI 10.13020/1vwe-2707): behind a bot challenge; needs a manual browser download.
- Kaggle UMD RAM Qubo (needs Kaggle login; classification only).
- nabsabraham/robosub (GitHub, no licence): not downloaded.
- IcebergASV Gazebo set: simulated, skipped.

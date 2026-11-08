import sys, json
from ultralytics import YOLO
MODEL = sys.argv[1] if len(sys.argv) > 1 else '/Users/wld/Documents/SubBots/rs25_ffc.pt'
m = YOLO(MODEL)
ta = m.ckpt.get('train_args', {})
print('train_args:', {k: ta.get(k) for k in ['imgsz', 'epochs', 'batch', 'data', 'model']})
imgsz = int(ta.get('imgsz', 640))
res = {}
for s in ['origsplit_train', 'origsplit_val', 'train', 'test_clip', 'test_woollett']:
    r = m.val(data=f'{s}.yaml', imgsz=imgsz, conf=0.001, iou=0.6, device='mps', plots=False, verbose=False, project='runs', name=s, exist_ok=True)
    per = {}
    for i, c in enumerate(r.box.ap_class_index):
        n = r.names[int(c)]
        per[n] = dict(P=float(r.box.p[i]), R=float(r.box.r[i]), box_mAP50=float(r.box.ap50[i]), box_mAP50_95=float(r.box.ap[i]),
                      mask_mAP50=float(r.seg.ap50[i]), mask_mAP50_95=float(r.seg.ap[i]))
    res[s] = dict(box_mAP50=float(r.box.map50), box_mAP50_95=float(r.box.map), mask_mAP50=float(r.seg.map50), mask_mAP50_95=float(r.seg.map), per_class=per)
json.dump(res, open('baseline_results.json', 'w'), indent=1)

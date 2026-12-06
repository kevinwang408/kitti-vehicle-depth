"""Step 3: vehicle detection on every image x condition (GPU).
Output: outputs/detections.csv  (cond, img_id, x1, y1, x2, y2, conf, cls)
"""
import cv2
import pandas as pd
from ultralytics import YOLO

import config as C
from degrade import apply, load_rgb


def main():
    imgs = pd.read_csv(C.OUT / "gt" / "images.csv", dtype={"img_id": str})
    model = YOLO(C.YOLO_WEIGHTS)
    rows = []
    for cond_name, cond in C.CONDITIONS.items():
        for img_id in imgs.img_id:
            rgb = apply(load_rgb(C.KITTI_ROOT / "image_2" / f"{img_id}.png"), cond)
            res = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), classes=C.YOLO_CLASSES,
                                conf=C.YOLO_CONF, verbose=False)[0]
            for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                                              res.boxes.cls.tolist()):
                rows.append(dict(cond=cond_name, img_id=img_id, x1=x1, y1=y1, x2=x2, y2=y2,
                                 conf=c, cls=int(k)))
        print(f"{cond_name} done")
    pd.DataFrame(rows).to_csv(C.OUT / "detections.csv", index=False)


if __name__ == "__main__":
    main()

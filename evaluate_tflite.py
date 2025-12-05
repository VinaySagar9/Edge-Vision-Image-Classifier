import argparse
from pathlib import Path

import cv2
import numpy as np

from vision_tflite import VisionBox, load_labels


def main() -> int:
    ap = argparse.ArgumentParser()  # cli
    ap.add_argument("--test", default="dataset/test")  # test root
    ap.add_argument("--model", default="assets/model.tflite")  # model path
    ap.add_argument("--labels", default="assets/labels.txt")  # labels path
    ap.add_argument("--limit", type=int, default=0)  # cap
    args = ap.parse_args()  # parse

    label_names = load_labels(args.labels)  # label list
    idx_of = {name: i for i, name in enumerate(label_names)}  # map
    vision_box = VisionBox(args.model, args.labels)  # tflite box

    test_root = Path(args.test)  # folder
    items = []
    for class_dir in sorted([p for p in test_root.iterdir() if p.is_dir()]):  # per class
        truth = class_dir.name  # class name
        for img in sorted(class_dir.rglob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue  # skip
            items.append((truth, img))  # collect

    if args.limit > 0:
        items = items[: args.limit]  # limit

    k = len(label_names)  # count
    cm = np.zeros((k, k), dtype=np.int64)  # confusion matrix
    good = 0  # correct
    seen = 0  # total

    for truth, img_path in items:
        frame = cv2.imread(str(img_path))  # read
        if frame is None:
            continue  # skip
        pred, conf, ms = vision_box.predict_one(frame)  # predict
        if truth not in idx_of or pred not in idx_of:
            continue  # mismatch labels
        ti = idx_of[truth]  # truth
        pi = idx_of[pred]  # pred
        cm[ti, pi] += 1  # update
        good += int(ti == pi)  # score
        seen += 1  # count

        if seen % 25 == 0:
            print(f"seen={seen}  last={truth}->{pred}  conf={conf:.2f}  {ms:.1f}ms")  # progress

    acc = (good / seen) if seen else 0.0  # accuracy
    print(f"\nSamples: {seen}")  # sample count
    print(f"Accuracy: {acc:.4f}")  # accuracy
    print("\nConfusion Matrix (rows=true, cols=pred):")  # label
    print(cm)  # matrix
    return 0


if __name__ == "__main__":
    raise SystemExit(main())  # exit

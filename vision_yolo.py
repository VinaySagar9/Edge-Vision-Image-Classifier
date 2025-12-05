import argparse
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def _db_init(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)  # make folder if missing
    with sqlite3.connect(db_path) as cxn:
        cxn.execute(
            "CREATE TABLE IF NOT EXISTS grabs ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "ts_utc TEXT NOT NULL, "
            "src TEXT NOT NULL"
            ")"
        )
        cxn.execute(
            "CREATE TABLE IF NOT EXISTS boxes ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "grab_id INTEGER NOT NULL, "
            "label TEXT NOT NULL, "
            "conf REAL NOT NULL, "
            "x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL, "
            "FOREIGN KEY(grab_id) REFERENCES grabs(id)"
            ")"
        )


def _db_log(db_path: str, src: str, dets: list[tuple[str, float, int, int, int, int]]) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # utc timestamp
    with sqlite3.connect(db_path) as cxn:
        cur = cxn.cursor()
        cur.execute("INSERT INTO grabs(ts_utc, src) VALUES (?, ?)", (stamp, src))
        grab_id = int(cur.lastrowid)
        if dets:
            cur.executemany(
                "INSERT INTO boxes(grab_id, label, conf, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(grab_id, lab, conf, x1, y1, x2, y2) for (lab, conf, x1, y1, x2, y2) in dets],
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.35)
    ap.add_argument("--weights", type=str, default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--db", type=str, default="artifacts/detect_log.sqlite")
    args = ap.parse_args()

    _db_init(args.db)

    net = YOLO(args.weights)  # pretrained detector
    cam = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)  # windows-friendly backend
    if not cam.isOpened():
        print(f"Camera open failed on index={args.cam}")
        return 2

    win = "edge_vision | q=quit  c=capture&log"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    last_t = time.perf_counter()
    fps_hint = 0.0

    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            print("Camera read failed")
            break

        if args.flip:
            frame = cv2.flip(frame, 1)

        t0 = time.perf_counter()
        hit = net.predict(frame, imgsz=args.imgsz, conf=args.min_conf, verbose=False)[0]
        t1 = time.perf_counter()

        boxes_xyxy = hit.boxes.xyxy.cpu().numpy() if hit.boxes is not None else np.zeros((0, 4))
        boxes_cls = hit.boxes.cls.cpu().numpy() if hit.boxes is not None else np.zeros((0,))
        boxes_conf = hit.boxes.conf.cpu().numpy() if hit.boxes is not None else np.zeros((0,))

        det_pack: list[tuple[str, float, int, int, int, int]] = []

        for (xyxy, ci, cf) in zip(boxes_xyxy, boxes_cls, boxes_conf):
            x1, y1, x2, y2 = [int(v) for v in xyxy.tolist()]
            lab = hit.names.get(int(ci), str(int(ci)))
            conf = float(cf)
            det_pack.append((lab, conf, x1, y1, x2, y2))

            cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 220, 30), 2)
            tag = f"{lab} {conf:.2f}"
            cv2.putText(frame, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 220, 30), 2)

        dt = t1 - t0
        if dt > 0:
            fps_hint = 0.9 * fps_hint + 0.1 * (1.0 / dt) if fps_hint else (1.0 / dt)

        cv2.putText(frame, f"{len(det_pack)} objects  ~{fps_hint:.1f} fps", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        cv2.imshow(win, frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            _db_log(args.db, f"cam:{args.cam}", det_pack)
            print(f"saved: {len(det_pack)} boxes -> {args.db}")

        now_t = time.perf_counter()
        last_t = now_t

    cam.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

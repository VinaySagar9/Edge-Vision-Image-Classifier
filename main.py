import argparse
import time
from datetime import datetime, timezone

import cv2

from log_sqlite import open_db, write_row
from sources.folder_source import iter_images
from sources.webcam_source import iter_webcam
from vision_tflite import VisionBox


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # stable timestamp


def stamp_overlay(frame_bgr, text_line: str) -> None:
    cv2.putText(frame_bgr, text_line, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 240, 50), 2)  # overlay text


def main() -> int:
    ap = argparse.ArgumentParser()  # cli config
    ap.add_argument("--source", choices=["folder", "webcam", "picamera"], default="folder")  # input mode
    ap.add_argument("--path", default="test_images")  # folder path
    ap.add_argument("--camera-index", type=int, default=0)  # webcam index
    ap.add_argument("--w", type=int, default=0)  # width
    ap.add_argument("--h", type=int, default=0)  # height
    ap.add_argument("--limit", type=int, default=0)  # folder limit
    ap.add_argument("--model", default="assets/model.tflite")  # model path
    ap.add_argument("--labels", default="assets/labels.txt")  # labels path
    ap.add_argument("--db", default="data/predictions.sqlite")  # sqlite path
    ap.add_argument("--show", action="store_true")  # show window
    ap.add_argument("--min-conf", type=float, default=0.0)  # confidence threshold
    ap.add_argument("--cooldown-ms", type=int, default=0)  # log throttle
    args = ap.parse_args()  # parse args

    conn = open_db(args.db)  # open db
    vision_box = VisionBox(args.model, args.labels)  # load tflite + labels

    if args.source == "folder":
        feed = iter_images(args.path, limit=args.limit)  # folder iterator
        source_tag = "folder"  # log tag
    elif args.source == "webcam":
        feed = iter_webcam(args.camera_index, width=args.w, height=args.h)  # webcam iterator
        source_tag = f"webcam:{args.camera_index}"  # log tag
    else:
        from sources.picamera_source import iter_picamera  # local import so laptops don't need picamera2
        feed = iter_picamera(width=args.w or 640, height=args.h or 480)  # pi cam iterator
        source_tag = "picamera"  # log tag

    last_log_t = 0.0  # throttle timer

    for frame_bgr, frame_note in feed:
        raw_name, raw_conf, latency_ms = vision_box.predict_one(frame_bgr)  # prediction

        decided_name = raw_name  # default decision
        decided_conf = raw_conf  # default confidence
        if raw_conf < float(args.min_conf):
            decided_name = "unsure"  # human-friendly decision
            decided_conf = raw_conf  # keep the numeric value

        now_t = time.perf_counter()  # fast timer
        can_log = True  # log switch
        if args.cooldown_ms > 0:
            can_log = (now_t - last_log_t) * 1000.0 >= float(args.cooldown_ms)  # cooldown check

        if can_log:
            stamp = now_utc_iso()  # timestamp
            extra_pack = dict(frame_note)  # copy metadata
            extra_pack["raw_label"] = raw_name  # raw prediction
            extra_pack["raw_conf"] = raw_conf  # raw confidence
            extra_pack["min_conf"] = float(args.min_conf)  # threshold used
            write_row(conn, stamp, source_tag, decided_name, decided_conf, latency_ms, extra=extra_pack)  # log
            last_log_t = now_t  # update timer

        if args.show:
            line = f"{decided_name} ({decided_conf:.2f})  {latency_ms:.1f}ms"  # overlay text
            stamp_overlay(frame_bgr, line)  # draw text
            cv2.imshow("edge_vision", frame_bgr)  # show
            key = cv2.waitKey(1) & 0xFF  # read key
            if key == ord("q"):
                break  # quit

        if args.source == "folder":
            file_hint = frame_note.get("file", "")  # file path
            print(f"{now_utc_iso()}  {decided_name}  {decided_conf:.3f}  {latency_ms:.1f}ms  {file_hint}")  # output

    conn.close()  # close db
    cv2.destroyAllWindows()  # cleanup
    return 0


if __name__ == "__main__":
    raise SystemExit(main())  # standard exit

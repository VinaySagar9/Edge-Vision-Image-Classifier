import argparse
import time

import cv2
import numpy as np
import tensorflow as tf


def load_labels(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f.read().splitlines() if ln.strip()]


def sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def softmax(vec: np.ndarray) -> np.ndarray:
    v = vec.astype(np.float32)
    v = v - float(v.max())
    e = np.exp(v)
    s = float(e.sum())
    return (e / s) if s > 0 else np.zeros_like(v, dtype=np.float32)


def looks_like_probs(vec: np.ndarray) -> bool:
    if vec.size == 0:
        return False
    s = float(vec.sum())
    return (vec.min() >= -1e-3) and (vec.max() <= 1.0 + 1e-3) and (abs(s - 1.0) <= 1e-2)


def to_model_input(rgb_resized: np.ndarray, in_slot: dict) -> np.ndarray:
    # Match original behavior: float32 in [0,1] with batch dim.
    x = rgb_resized.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)

    want_dtype = in_slot.get("dtype", np.float32)
    if want_dtype == np.float32:
        return x

    # If model is quantized, pack using quantization params when available.
    scale, zero = in_slot.get("quantization", (0.0, 0))
    if scale and scale != 0.0:
        xq = np.round(x / float(scale) + float(zero)).astype(want_dtype)
        return xq

    return x.astype(want_dtype)


def read_model_output(runner: tf.lite.Interpreter, out_slot: dict) -> np.ndarray:
    y = runner.get_tensor(out_slot["index"])
    y = np.asarray(y).squeeze()

    if y.ndim == 0:
        return np.array([float(y)], dtype=np.float32)

    y = y.reshape(-1)

    # Dequantize if needed.
    if y.dtype != np.float32:
        scale, zero = out_slot.get("quantization", (0.0, 0))
        if scale and scale != 0.0:
            y = (y.astype(np.float32) - float(zero)) * float(scale)
        else:
            y = y.astype(np.float32)
    else:
        y = y.astype(np.float32)

    return y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="assets/model.tflite")
    ap.add_argument("--labels", default="assets/labels.txt")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()

    names = load_labels(args.labels)

    runner = tf.lite.Interpreter(model_path=args.model)
    runner.allocate_tensors()

    in_slot = runner.get_input_details()[0]
    out_slot = runner.get_output_details()[0]

    in_shape = in_slot["shape"]
    in_h = int(in_shape[1])
    in_w = int(in_shape[2])

    cam = cv2.VideoCapture(args.cam)
    if not cam.isOpened():
        raise RuntimeError(f"camera index {args.cam} not opening")

    t0 = time.perf_counter()
    frames = 0

    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (in_w, in_h))

            x = to_model_input(resized, in_slot)
            runner.set_tensor(in_slot["index"], x)
            runner.invoke()

            vec = read_model_output(runner, out_slot)

            # Match original logic: handle scalar(sigmoid) vs vector(softmax) style outputs.
            if vec.size == 1:
                p_phone = float(vec[0])
                if p_phone < 0.0 or p_phone > 1.0:
                    p_phone = sigmoid(p_phone)

                pred_idx = 1 if p_phone >= 0.5 else 0
                conf = p_phone if pred_idx == 1 else (1.0 - p_phone)
            else:
                probs = vec if looks_like_probs(vec) else softmax(vec)
                pred_idx = int(np.argmax(probs))
                conf = float(probs[pred_idx])

            label = names[pred_idx] if 0 <= pred_idx < len(names) else str(pred_idx)

            frames += 1
            fps = frames / max(1e-6, (time.perf_counter() - t0))

            hud = f"{label}  conf={conf:.2f}  fps={fps:.1f}"
            cv2.putText(frame, hud, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow("edge_vision (press q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

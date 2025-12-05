import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Prefer tflite_runtime if available; fall back to TF's interpreter.
try:
    from tflite_runtime.interpreter import Interpreter  # type: ignore
except Exception:
    Interpreter = None

if Interpreter is None:
    import tensorflow as tf  # heavy, but fine as fallback
    Interpreter = tf.lite.Interpreter  # type: ignore

import tensorflow as tf  # used for preprocess_input + softmax


def load_labels(labels_file: str) -> List[str]:
    raw = Path(labels_file).read_text(encoding="utf-8").splitlines()
    clean = [line.strip() for line in raw if line.strip()]
    return clean


class VisionBox:
    def __init__(self, model_file: str, labels_file: str) -> None:
        self.label_names = load_labels(labels_file)

        self.tfl_runner = Interpreter(model_path=model_file)
        self.tfl_runner.allocate_tensors()

        self.in_slot = self.tfl_runner.get_input_details()[0]
        self.out_slot = self.tfl_runner.get_output_details()[0]

        want_shape = self.in_slot["shape"]
        self.in_h = int(want_shape[1])
        self.in_w = int(want_shape[2])

    def _make_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        # BGR -> RGB, resize to model input size, add batch dim
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        sized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(sized, axis=0)  # (1, H, W, 3)
        return batch

    def _to_model_dtype(self, raw_input: np.ndarray) -> np.ndarray:
        """
        Match training-time preprocessing:
        train_transfer.py uses:
          tf.keras.applications.mobilenet_v3.preprocess_input(tf.cast(t, tf.float32))
        which expects RGB uint8/float images in [0..255] and maps to roughly [-1..1].

        So we ALWAYS apply preprocess_input, then (if model expects int) quantize.
        """
        want_dtype = self.in_slot["dtype"]

        # 1) float32 base
        x = raw_input.astype(np.float32)

        # 2) MobileNetV3 preprocess (scales to [-1, 1] style input)
        x = tf.keras.applications.mobilenet_v3.preprocess_input(x).astype(np.float32)

        # 3) If the model expects float32, done.
        if want_dtype == np.float32:
            return x

        # 4) Otherwise quantize appropriately (for int models).
        scale, zero = self.in_slot.get("quantization", (0.0, 0))
        if scale == 0.0:
            return x.astype(want_dtype)

        packed = np.round(x / float(scale) + float(zero)).astype(want_dtype)
        return packed

    def _read_outputs(self) -> np.ndarray:
        out = self.tfl_runner.get_tensor(self.out_slot["index"])
        vec = np.squeeze(out)
        if vec.ndim != 1:
            vec = vec.reshape(-1)

        # Dequantize if needed
        if vec.dtype != np.float32:
            scale, zero = self.out_slot.get("quantization", (0.0, 0))
            if scale != 0.0:
                vec = (vec.astype(np.float32) - float(zero)) * float(scale)
            else:
                vec = vec.astype(np.float32)
        else:
            vec = vec.astype(np.float32)

        return vec

    def predict_one(self, frame_bgr: np.ndarray) -> Tuple[str, float, float, np.ndarray]:
        """
        Returns: (label, confidence, latency_ms, raw_vec)
        raw_vec is either logits or probabilities depending on model head.
        """
        t0 = time.perf_counter()

        raw_in = self._make_input(frame_bgr)
        model_in = self._to_model_dtype(raw_in)

        self.tfl_runner.set_tensor(self.in_slot["index"], model_in)
        self.tfl_runner.invoke()

        vec = np.asarray(self._read_outputs(), dtype=np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # If the output already looks like probabilities, don't softmax again.
        s = float(np.sum(vec))
        if (vec.min() >= 0.0) and (vec.max() <= 1.0) and (abs(s - 1.0) < 5e-3):
            probs = vec
        else:
            probs = tf.nn.softmax(vec).numpy().astype(np.float32)

        pick_i = int(np.argmax(probs))
        pick_conf = float(probs[pick_i])
        pick_name = self.label_names[pick_i] if pick_i < len(self.label_names) else f"class_{pick_i}"

        return pick_name, pick_conf, latency_ms, probs


def draw_hud(frame: np.ndarray, text: str) -> None:
    cv2.putText(
        frame,
        text,
        (12, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3,
        cv2.LINE_AA,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run TFLite classifier on webcam.")
    ap.add_argument("--model", default="assets/model.tflite", help="Path to .tflite model")
    ap.add_argument("--labels", default="assets/labels.txt", help="Path to labels.txt")
    ap.add_argument("--cam", type=int, default=0, help="Webcam index (0 is default)")
    ap.add_argument("--threshold", type=float, default=0.65, help="Confidence needed to commit to a class")
    ap.add_argument("--flip", action="store_true", help="Mirror webcam (selfie view)")
    ap.add_argument("--debug", action="store_true", help="Overlay raw probabilities")
    args = ap.parse_args()

    box = VisionBox(args.model, args.labels)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"ERROR: could not open webcam index {args.cam}")
        return 2

    win = "edge_vision (press q to quit)"
    last_t = time.perf_counter()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        if args.flip:
            frame = cv2.flip(frame, 1)

        # Predict
        label, conf, latency_ms, probs = box.predict_one(frame)

        # FPS
        now = time.perf_counter()
        dt = now - last_t
        last_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        shown = label if conf >= args.threshold else "unsure"
        hud = f"{shown}  conf={conf:.2f}  fps={fps:.1f}  {latency_ms:.1f}ms"

        if args.debug:
            # Show probability vector in the corner
            hud += f"  probs={np.round(probs, 3).tolist()}"

        draw_hud(frame, hud)
        cv2.imshow(win, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

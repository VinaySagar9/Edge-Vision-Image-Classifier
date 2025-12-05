import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def rep_data_gen(folder_root: str, img_size: int, take: int):
    root = Path(folder_root)  # folder
    pics = []
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        pics.extend(root.rglob(f"*{ext}"))  # collect imgs
    pics = sorted(pics)[: max(1, int(take))]  # cap list

    def gen():
        for p in pics:
            im = Image.open(p).convert("RGB")  # load
            im = im.resize((img_size, img_size))  # resize
            arr = np.array(im, dtype=np.float32)  # float image
            arr = np.expand_dims(arr, 0)  # batch
            yield [arr]  # rep sample

    return gen


def main() -> int:
    ap = argparse.ArgumentParser()  # cli
    ap.add_argument("--keras", default="artifacts/mnv3_small.keras")  # input
    ap.add_argument("--out", default="assets/model.tflite")  # output
    ap.add_argument("--int8", action="store_true")  # quantize flag
    ap.add_argument("--rep", default="dataset/train")  # rep data
    ap.add_argument("--img", type=int, default=224)  # img size
    ap.add_argument("--take", type=int, default=150)  # rep count
    args = ap.parse_args()  # parse

    model = tf.keras.models.load_model(args.keras, compile=False, safe_mode=False)  # load model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)  # make converter

    if args.int8:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]  # enable optimizations
        converter.representative_dataset = rep_data_gen(args.rep, args.img, args.take)  # calibration
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]  # int ops
        converter.inference_input_type = tf.int8  # int8 input
        converter.inference_output_type = tf.int8  # int8 output

    tfl_blob = converter.convert()  # convert
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)  # ensure folder
    Path(args.out).write_bytes(tfl_blob)  # write model
    print(f"Wrote tflite: {args.out}")  # confirmation
    return 0


if __name__ == "__main__":
    raise SystemExit(main())  # exit

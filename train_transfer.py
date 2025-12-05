import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV3Small


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", default="artifacts/mnv3_small.keras")
    args = ap.parse_args()

    train_dir = Path(args.dataset) / "train"
    val_dir = Path(args.dataset) / "val"

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(args.img, args.img),
        batch_size=args.batch,
        label_mode="int",
        shuffle=True,
    )

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(args.img, args.img),
        batch_size=args.batch,
        label_mode="int",
        shuffle=False,
    )

    label_names = list(train_ds.class_names)  # label order must match inference
    Path("assets").mkdir(parents=True, exist_ok=True)
    Path("assets/labels.txt").write_text("\n".join(label_names) + "\n", encoding="utf-8")  # persist mapping

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)  # input pipeline speed
    val_ds = val_ds.prefetch(AUTOTUNE)  # input pipeline speed

    backbone = MobileNetV3Small(
        input_shape=(args.img, args.img, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False  # freeze pretrained base

    inp = layers.Input(shape=(args.img, args.img, 3), name="image")
    x = layers.Lambda(lambda t: keras.applications.mobilenet_v3.preprocess_input(tf.cast(t, tf.float32)))(inp)  # model-native preprocess
    x = backbone(x)
    x = layers.Dropout(0.2)(x)  # small regularization
    logits = layers.Dense(len(label_names), name="logits")(x)  # logits (no softmax)

    model = keras.Model(inputs=inp, outputs=logits, name="mnv3_small_transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),  # logits-aware loss
        metrics=["accuracy"],
    )

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))  # save full keras model
    print(f"Saved model: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

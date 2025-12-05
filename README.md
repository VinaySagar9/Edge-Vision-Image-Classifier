### What this is
Tiny image classifier that can run on:
- laptop (folder images or your webcam)
- Raspberry Pi (Pi Camera via picamera2, or a USB webcam)

It logs predictions into SQLite so you can show results like latency + confidence behavior.

---

### Setup (laptop first)
1) venv + install
- python -m venv .venv
- .venv\Scripts\activate
- pip install -r requirements.txt

2) Quick sanity test (no training yet)
Make a folder:
- test_images/

Run:
- python main.py --source folder --path test_images --show

If you want webcam:
- python main.py --source webcam --camera-index 0 --show
If camera 0 is black, try:
- --camera-index 1

Note: you'll need a TFLite model at assets/model.tflite for inference.
If you haven't trained yet, train + export below.

---

### Training (transfer learning / Option B)
Folder layout:
dataset/train/<class_name>/*.jpg
dataset/val/<class_name>/*.jpg
(optional) dataset/test/<class_name>/*.jpg

Train:
- python train_transfer.py --dataset dataset --epochs 6

Export TFLite:
- python export_tflite.py --keras artifacts/mnv3_small.keras --out assets/model.tflite

Optional int8 version (faster on Pi sometimes):
- python export_tflite.py --keras artifacts/mnv3_small.keras --out assets/model_int8.tflite --int8 --rep dataset/train

Evaluate:
- python evaluate_tflite.py --test dataset/test --model assets/model.tflite

---

### Running + logging
This writes to:
- data/predictions.sqlite

Useful flags:
- --min-conf 0.55     (below this becomes "unsure")
- --cooldown-ms 250   (logs at most ~4/sec)

Example:
- python main.py --source webcam --show --min-conf 0.55 --cooldown-ms 200

---

### Raspberry Pi notes (later)
Copy the whole folder onto the Pi, install deps, then run:

Pi Camera (CSI ribbon camera):
- python main.py --source picamera --show

USB webcam on Pi:
- python main.py --source webcam --camera-index 0 --show

If picamera2 isn’t installed on Pi:
- sudo apt install -y python3-picamera2

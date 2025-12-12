# training/train.py
import os
from pathlib import Path
from ultralytics import YOLO

LOG_DIR = Path("training/logs")
MODELS_DIR = Path("models")

LOG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    data_yaml = "training/dataset.yaml"
    pretrained = "yolov8n.pt"  # hızlı eğitim için nano model

    print("[INFO] Loading YOLOv8 model...")
    model = YOLO(pretrained)

    print("[INFO] Starting training...")
    results = model.train(
        data=data_yaml,
        epochs=30,
        imgsz=640,
        batch=16,
        device=0,           # GPU varsa 0, yoksa 'cpu'
        cos_lr=True,
        amp=True,
        save=True,
        save_period=5,
        optimizer="AdamW",
        project=str(LOG_DIR),
        name="exp1",
        verbose=True,
    )

    # best.pt → models/latest.pt kopyala
    best_ckpt = Path(results.save_dir) / "weights" / "best.pt"
    latest_ckpt = MODELS_DIR / "latest.pt"

    if best_ckpt.exists():
        latest_ckpt.write_bytes(best_ckpt.read_bytes())
        print(f"[INFO] Saved best model → {latest_ckpt}")
    else:
        print("[WARN] best.pt bulunamadı!")

    print("[DONE] Training complete.")

if __name__ == "__main__":
    main()

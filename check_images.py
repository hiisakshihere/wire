from PIL import Image
import os

folders = ["data/train/damaged", "data/train/not_damaged", "data/val/damaged", "data/val/not_damaged"]

for folder in folders:
    if not os.path.exists(folder):
        continue
    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)
        try:
            Image.open(img_path).verify()
        except Exception as e:
            print("❌ Corrupted or unreadable:", img_path, "| Error:", e)

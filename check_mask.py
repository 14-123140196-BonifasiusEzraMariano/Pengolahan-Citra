import cv2
import matplotlib.pyplot as plt
from pathlib import Path


# Ganti nama file ini sesuai gambar yang ingin dicek
filename = "luka001"

image_path = Path(f"data/segmentation/images/{filename}.jpg")
wound_mask_path = Path(f"data/segmentation/masks_wound/{filename}.png")
blood_mask_path = Path(f"data/segmentation/masks_blood/{filename}.png")

image = cv2.imread(str(image_path))
wound_mask = cv2.imread(str(wound_mask_path), cv2.IMREAD_GRAYSCALE)
blood_mask = cv2.imread(str(blood_mask_path), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

if wound_mask is None:
    raise FileNotFoundError(f"Mask wound tidak ditemukan: {wound_mask_path}")

if blood_mask is None:
    raise FileNotFoundError(f"Mask blood tidak ditemukan: {blood_mask_path}")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Gambar Asli")
plt.imshow(image_rgb)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Mask Luka / Wound")
plt.imshow(wound_mask, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Mask Darah / Blood")
plt.imshow(blood_mask, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()
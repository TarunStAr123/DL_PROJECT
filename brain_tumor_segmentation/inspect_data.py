"""Inspect the text .npy index file content and understand the naming structure."""
import numpy as np, os

text_root = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\TEXT_BRATS\TextBraTSData"

# Check first few patients
for pat in ['BraTS20_Training_001', 'BraTS20_Training_002', 'BraTS20_Training_003']:
    npy_path = os.path.join(text_root, pat, f"{pat}_flair_text.npy")
    txt_path = os.path.join(text_root, pat, f"{pat}_flair_text.txt")
    
    raw = np.load(npy_path, allow_pickle=True)
    print(f"\n{pat}:")
    print(f"  .npy dtype={raw.dtype}  shape={raw.shape}")
    print(f"  .npy content (first 10 values): {raw.flatten()[:10]}")
    if raw.ndim > 1:
        print(f"  .npy full content: {raw}")

# Check image file naming in train folder
img_dir = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\IMAGES_BRATS\FLAIR_BRATS2020_split\train\images"
mask_dir= r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\IMAGES_BRATS\FLAIR_BRATS2020_split\train\masks"
imgs  = sorted(f for f in os.listdir(img_dir)  if f.endswith('.npy'))
masks = sorted(f for f in os.listdir(mask_dir) if f.endswith('.npy'))
print(f"\nTotal images: {len(imgs)}")
print(f"Total masks:  {len(masks)}")
print(f"First 10 images: {imgs[:10]}")
print(f"First 10 masks:  {masks[:10]}")
print(f"Image index range: {imgs[0]} ... {imgs[-1]}")

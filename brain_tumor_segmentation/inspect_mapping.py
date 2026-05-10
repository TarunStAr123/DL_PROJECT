"""Inspect the image-to-patient mapping in BraTS dataset."""
import numpy as np
import os

text_root = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\TEXT_BRATS\TextBraTSData"
img_root  = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\IMAGES_BRATS\FLAIR_BRATS2020_split"

# Get all image indices
train_nums = set(int(f.replace("image_","").replace(".npy","")) for f in os.listdir(os.path.join(img_root,"train","images")))
val_nums   = set(int(f.replace("image_","").replace(".npy","")) for f in os.listdir(os.path.join(img_root,"val","images")))
all_nums   = sorted(train_nums | val_nums)
print(f"Image indices range: {min(all_nums)} to {max(all_nums)}")
print(f"Total unique image indices: {len(all_nums)}")

# Get all patient names
pats = sorted([d for d in os.listdir(text_root) if d.startswith("BraTS20_Training_")])
pat_nums = [int(p.split("_")[-1]) for p in pats]
print(f"\nPatient count: {len(pats)}")
print(f"Patient nums range: {min(pat_nums)} to {max(pat_nums)}")
print(f"First 10 patient nums: {pat_nums[:10]}")

# Check if image_N corresponds to patient N (0-indexed) or patient N+1
# image_0..369, patients 1..369
# Missing patients? Let's check
all_pat_nums = set(pat_nums)
all_img_nums = set(all_nums)
print(f"\nDifference (patient_num - 1) not in images: {sorted((all_pat_nums - {0}) - {n+1 for n in all_img_nums})[:10]}")

# Most likely: image_N.npy = 3D MRI for BraTS20_Training_{N+1}
# Check if image_0 corresponds to patient 001 by seeing if count matches
# 369 patients, images 0..~368 (some missing from val leak)
print(f"\nImages in train: {len(train_nums)}")
print(f"Images in val:   {len(val_nums)}")
print(f"Total images:    {len(all_nums)}")
print(f"Total text pats: {len(pats)}")

# Check text embedding shape again
emb_path = os.path.join(text_root, "BraTS20_Training_001", "BraTS20_Training_001_flair_text.npy")
emb = np.load(emb_path, allow_pickle=True)
print(f"\nText embedding shape: {emb.shape}")
print(f"Text embedding dtype: {emb.dtype}")
# (1, 128, 768) -> 1 sample, 128 tokens, 768 dim (BERT-like) OR 1 sample, 128 patches, 768 channels?
# This is a pre-extracted CLIP text embedding where:
# shape (1, 128, 768) = batch=1, seq_len=128, hidden_dim=768
# Mean pool across token dim to get (1, 768) embedding
pooled = emb[0].mean(axis=0)
print(f"Pooled embedding shape: {pooled.shape}  (to use as text feature)")

# Let's check the mapping more carefully
# patient BraTS20_Training_NNN -> image_{NNN-1}.npy
for i, pid_num in enumerate([1, 2, 3, 50, 100]):
    img_idx = pid_num - 1  # 0-indexed
    split = "train" if img_idx in train_nums else "val" if img_idx in val_nums else "MISSING"
    print(f"Patient {pid_num:03d} -> image_{img_idx}.npy -> split={split}")

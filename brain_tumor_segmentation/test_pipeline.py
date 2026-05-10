"""
End-to-end data pipeline test using the corrected build_manifest / split_manifest API.
Also tests model forward passes with the new TextEmbeddingProjector-based MultimodalUNet.
"""
import sys
sys.path.insert(0, '.')

import torch
from torch.utils.data import DataLoader

images_root = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\IMAGES_BRATS\FLAIR_BRATS2020_split"
text_root   = r"C:\Users\Tarun Mamillapalli\OneDrive\Documents\DL_PROJECT\TEXT_BRATS\TextBraTSData"

# ── Step 1: Build manifest (no CLIP download!) ──────────────────────────
print("[1] Building manifest ...")
from dataset.preprocessing import build_manifest, split_manifest
all_records = build_manifest(images_root, text_root, slices_per_volume=5)
print(f"    Total records: {len(all_records)}")
if all_records:
    print(f"    Sample: {all_records[0]}")

# ── Step 2: Split ───────────────────────────────────────────────────────
print("\n[2] Splitting by patient ...")
train_m, val_m, test_m = split_manifest(all_records)

# ── Step 3: Baseline Dataset ────────────────────────────────────────────
print("\n[3] Testing BraTSBaselineDataset ...")
from dataset.dataset import BraTSBaselineDataset, BraTSMultimodalDataset
ds = BraTSBaselineDataset(train_m[:10], image_size=(256,256), augment=False)
sample = ds[0]
print(f"    image shape: {sample['image'].shape}  dtype: {sample['image'].dtype}")
print(f"    mask  shape: {sample['mask'].shape}   dtype: {sample['mask'].dtype}")
print(f"    patient_id: {sample['patient_id']}")

loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
batch  = next(iter(loader))
print(f"    Batch image: {batch['image'].shape}")
print(f"    Batch mask:  {batch['mask'].shape}")

# ── Step 4: Multimodal Dataset ──────────────────────────────────────────
print("\n[4] Testing BraTSMultimodalDataset ...")
ds_mm = BraTSMultimodalDataset(train_m[:10], image_size=(256,256), augment=False)
sample_mm = ds_mm[0]
print(f"    text_embed shape: {sample_mm['text_embed'].shape}  dtype: {sample_mm['text_embed'].dtype}")

loader_mm = DataLoader(ds_mm, batch_size=4, shuffle=False, num_workers=0)
batch_mm  = next(iter(loader_mm))
print(f"    Batch text_embed: {batch_mm['text_embed'].shape}")

# ── Step 5: Model forward passes ────────────────────────────────────────
print("\n[5] Testing BaselineUNet forward ...")
from models.baseline_unet import BaselineUNet
model_b = BaselineUNet(encoder_name='resnet34', encoder_weights=None)
model_b.eval()
with torch.no_grad():
    out = model_b(batch['image'])
print(f"    Output shape: {out.shape}")

print("\n[6] Testing MultimodalUNet forward (concat) ...")
from models.multimodal_unet import MultimodalUNet
model_mm = MultimodalUNet(
    encoder_name='resnet34',
    encoder_weights=None,
    text_embed_dim=768,
    fusion_type='concat',
)
model_mm.eval()
with torch.no_grad():
    out_mm = model_mm(batch_mm['image'], batch_mm['text_embed'])
print(f"    Output shape: {out_mm.shape}")

print("\n[7] Testing MultimodalUNet forward (cross_attention) ...")
model_ca = MultimodalUNet(
    encoder_name='resnet34',
    encoder_weights=None,
    text_embed_dim=768,
    fusion_type='cross_attention',
)
model_ca.eval()
with torch.no_grad():
    out_ca = model_ca(batch_mm['image'], batch_mm['text_embed'])
print(f"    Output shape: {out_ca.shape}")

print("\n[ALL TESTS PASSED] Pipeline and models are working correctly!")

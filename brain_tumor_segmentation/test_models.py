"""
Test model forward passes: BaselineUNet and MultimodalUNet.
"""
import sys
sys.path.insert(0, '.')

import torch
print('Testing BaselineUNet...')
from models.baseline_unet import BaselineUNet

model = BaselineUNet(encoder_name='resnet34', encoder_weights=None)
x = torch.randn(2, 3, 256, 256)
out = model(x)
assert out.shape == (2, 1, 256, 256), f"Wrong shape: {out.shape}"
print(f'[OK] BaselineUNet: {tuple(x.shape)} -> {tuple(out.shape)}')

print('\nTesting MultimodalUNet (concat)...')
from models.multimodal_unet import MultimodalUNet
import open_clip

model_mm = MultimodalUNet(
    encoder_name='resnet34',
    encoder_weights=None,
    fusion_type='concat',
    freeze_clip=True,
)
tokens = open_clip.tokenize(['brain lesion right frontal lobe'] * 2)
out_mm = model_mm(x, tokens)
assert out_mm.shape == (2, 1, 256, 256), f"Wrong shape: {out_mm.shape}"
print(f'[OK] MultimodalUNet: image={tuple(x.shape)} + text={tuple(tokens.shape)} -> {tuple(out_mm.shape)}')

print('\nTesting MultimodalUNet (cross_attention)...')
model_ca = MultimodalUNet(
    encoder_name='resnet34',
    encoder_weights=None,
    fusion_type='cross_attention',
    freeze_clip=True,
)
out_ca = model_ca(x, tokens)
assert out_ca.shape == (2, 1, 256, 256), f"Wrong shape: {out_ca.shape}"
print(f'[OK] CrossAttention: -> {tuple(out_ca.shape)}')

print('\nAll model forward passes PASSED!')

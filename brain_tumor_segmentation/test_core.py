"""Quick smoke test for core project components."""
import sys
sys.path.insert(0, '.')

print('Python:', sys.version)

# Test 1: configs
from configs.config import Config, get_baseline_config, get_multimodal_config
cfg = Config()
print('[OK] Config loaded')

# Test 2: utils
from utils.seed import set_seed, get_device
set_seed(42)
device = get_device('auto')
print(f'[OK] Device: {device}')

# Test 3: losses
import torch
from models.losses import CombinedLoss, DiceLoss
logits  = torch.randn(2, 1, 64, 64)
targets = (torch.rand(2, 1, 64, 64) > 0.5).float()
loss_fn = CombinedLoss()
loss    = loss_fn(logits, targets)
print(f'[OK] CombinedLoss: {loss.item():.4f}')

# Test 4: metrics
from evaluation.metrics import compute_all_metrics
m = compute_all_metrics(logits, targets, compute_hd=False)
print(f'[OK] Metrics: dice={m["dice"]:.3f}  iou={m["iou"]:.3f}')

print('\nAll core imports and functions PASSED!')

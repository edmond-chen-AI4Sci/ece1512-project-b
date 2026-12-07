"""Student functions shared by the notebook and the experiment runner."""

import torch
from torch.nn import functional as F
from student_metrics import psnr_rgb, ssim_rgb


def criterion(pred, target):
    return F.l1_loss(pred, target)


def psnr(pred, target, data_range=1.0):
    return psnr_rgb(pred, target, data_range, mse_floor=1e-10)


def batch_ssim(pred, target):
    return ssim_rgb(pred, target).mean()


def train_one_batch(model, degraded, clean, criterion, optimizer, scaler, device):
    degraded = degraded.to(device, non_blocking=True)
    clean = clean.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
        restored = model(degraded)
        loss = criterion(restored, clean)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach())


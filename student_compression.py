"""Student soft vector quantization and full-reference RGB metrics."""

import torch
from student_metrics import psnr_rgb, ssim_rgb


def soft_quantize(flat, codebook, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    distances = (flat.square().sum(1, keepdim=True)
                 + codebook.square().sum(1)
                 - 2 * (flat @ codebook.T)).clamp_min(0)
    # Shifting by the minimum keeps the best logit finite even for small tau.
    logits = -(distances - distances.min(dim=1, keepdim=True).values) / temperature
    probabilities = torch.softmax(logits, dim=-1)
    return probabilities @ codebook, probabilities


def psnr_per_image(pred, target):
    return psnr_rgb(pred, target)


def ssim_per_image(pred, target):
    return ssim_rgb(pred, target)

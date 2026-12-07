"""Full-reference RGB metrics used for the reported runs."""

import torch
from torch.nn import functional as F


def psnr_rgb(pred, target, data_range=1.0, *, mse_floor=1e-12):
    mse = (pred.float() - target.float()).square().flatten(1).mean(1)
    return 10.0 * (data_range ** 2 / mse.clamp_min(mse_floor)).log10()


def ssim_rgb(pred, target):
    """Valid-window RGB SSIM, 11x11 Gaussian (sigma 1.5), one score per image."""
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError("Expected matching [B, 3, H, W] RGB tensors")
    if min(pred.shape[-2:]) < 11:
        raise ValueError("SSIM requires at least 11x11 pixels")
    pred, target = pred.float(), target.float()
    axis = torch.arange(-5, 6, dtype=pred.dtype, device=pred.device)
    kernel = torch.exp(-0.5 * (axis / 1.5).square())
    kernel = ((kernel / kernel.sum())[:, None] @ (kernel / kernel.sum())[None, :])
    weights = kernel.reshape(1, 1, 11, 11).expand(3, 1, -1, -1).contiguous()
    samples = torch.cat((pred, target, pred.square(), target.square(), pred * target))
    mu_x, mu_y, x2, y2, xy = F.conv2d(samples, weights, groups=3).chunk(5)
    mu_x2, mu_y2, mu_xy = mu_x.square(), mu_y.square(), mu_x * mu_y
    var_x, var_y = (x2 - mu_x2).clamp_min(0), (y2 - mu_y2).clamp_min(0)
    cov_xy = xy - mu_xy
    numerator = (2 * mu_xy + 0.01 ** 2) * (2 * cov_xy + 0.03 ** 2)
    denominator = (mu_x2 + mu_y2 + 0.01 ** 2) * (var_x + var_y + 0.03 ** 2)
    return (numerator / denominator).flatten(1).mean(1)


def rgb_array(tensor):
    return tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

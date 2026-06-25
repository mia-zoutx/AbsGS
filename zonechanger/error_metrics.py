import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp

def generate_gaussian_kernel(window_size, sigma):
    """Generate a Gaussian kernel for convolution."""
    kernel = torch.Tensor([exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) for x in range(window_size)])
    return kernel / kernel.sum()

def create_2d_window(window_size, channels):
    """Create a 2D Gaussian window for convolution."""
    _1d_kernel = generate_gaussian_kernel(window_size, 1.5).unsqueeze(1)
    _2d_kernel = _1d_kernel.mm(_1d_kernel.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2d_kernel.expand(channels, 1, window_size, window_size).contiguous())
    return window

def compute_ssim(image1, image2, window_size=11, average=True):
    """Compute the Structural Similarity Index between two images."""
    channels = image1.size(-3)
    window = create_2d_window(window_size, channels)

    if image1.is_cuda:
        window = window.cuda(image1.get_device())
    window = window.type_as(image1)

    return _compute_ssim(image1, image2, window, window_size, channels, average)

def _compute_ssim(image1, image2, window, window_size, channels, average=True):
    """Helper function to compute SSIM given precomputed window."""
    mean1 = F.conv2d(image1, window, padding=window_size // 2, groups=channels)
    mean2 = F.conv2d(image2, window, padding=window_size // 2, groups=channels)
    mean1_sq, mean2_sq, mean1_mean2 = mean1.pow(2), mean2.pow(2), mean1 * mean2

    var1 = F.conv2d(image1 * image1, window, padding=window_size // 2, groups=channels) - mean1_sq
    var2 = F.conv2d(image2 * image2, window, padding=window_size // 2, groups=channels) - mean2_sq
    covar = F.conv2d(image1 * image2, window, padding=window_size // 2, groups=channels) - mean1_mean2

    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mean1_mean2 + c1) * (2 * covar + c2)) / ((mean1_sq + mean2_sq + c1) * (var1 + var2 + c2))
    return ssim_map

def compute_mse(image1, image2):
    """Compute the Mean Squared Error (MSE) between two images."""
    return (image1 - image2) ** 2

def compute_psnr(image1, image2):
    """Compute the Peak Signal-to-Noise Ratio (PSNR) between two images."""
    mse_value = compute_mse(image1, image2).mean().sqrt()
    return 20 * torch.log10(1.0 / mse_value)

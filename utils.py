import numpy as np
import torch


def min_max_normalize(spectra: torch.Tensor, eps: float = 1e-8):
    """
    Normalize each sample in the spectra tensor independently to the range [0, 1].

    Args:
        spectra (torch.Tensor): Input tensor of shape (batch, s).
        eps (float): Small constant to avoid division by zero.

    Returns:
        torch.Tensor: Normalized tensor of shape (batch, s).
    """
    # Compute min and max along each row (i.e. for each sample)
    min_val, _ = spectra.min(dim=1, keepdim=True)
    max_val, _ = spectra.max(dim=1, keepdim=True)
    mean_val = spectra.mean(dim=1, keepdim=True)
    normalized = (spectra - min_val) / (max_val - min_val + eps)
    return normalized


def mse_metric(pred, true):
    """Mean Squared Error."""
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)

    return torch.mean((pred_n[:, 50:-50] - true_n[:, 50:-50]) ** 2)


def rmse_metric(pred, true):
    """Root Mean Squared Error."""
    return torch.sqrt(mse_metric(pred, true))


def psnr_metric(pred, true) -> torch.Tensor:
    """Peak Signal-to-Noise Ratio."""
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)
    mse = mse_metric(pred, true)
    if mse == 0:
        return torch.tensor(float("inf"))
    max_val = torch.max(true_n)
    return 20 * torch.log10(max_val) - 10 * torch.log10(mse)


def spectral_angle_mapper(pred, true):
    """
    Spectral Angle Mapper (SAM):
    Computes the average angle (in radians) between spectral vectors at each pixel.
    A smaller SAM indicates closer spectral alignment.
    """
    # Compute dot products along the spectral dimension
    pred_n = min_max_normalize(pred)
    true_n = min_max_normalize(true)
    dot = torch.sum(pred_n * true_n, axis=-1)
    # Compute the norm of each spectral vector
    norm_pred = torch.linalg.norm(pred_n, axis=-1)
    norm_true = torch.linalg.norm(true_n, axis=-1)
    # Compute cosine similarity; add epsilon to avoid division by zero
    eps = 1e-8
    cos_angle = dot / (norm_pred * norm_true + eps)
    # Clamp values to the valid range [-1, 1] to avoid NaNs due to floating point errors
    cos_angle = torch.clip(cos_angle, -1, 1)
    angles = torch.arccos(cos_angle)
    return torch.mean(angles)


def min_max_normalize_np(spectra: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize each sample in the spectra array independently to the range [0, 1].

    Args:
        spectra (np.ndarray): Input array of shape (batch, s).
        eps (float): Small constant to avoid division by zero.

    Returns:
        np.ndarray: Normalized array of shape (batch, s).
    """
    # Compute min and max along each row (i.e. for each sample)
    min_val = spectra.min(axis=1, keepdims=True)
    max_val = spectra.max(axis=1, keepdims=True)
    # exactly the same normalization as in the PyTorch version
    return (spectra - min_val) / (max_val - min_val + eps)


def mse_metric_np(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Mean Squared Error between normalized pred and true.
    """
    pred_n = min_max_normalize_np(pred)
    true_n = min_max_normalize_np(true)
    return np.mean((pred_n - true_n) ** 2)


def psnr_metric_np(pred: np.ndarray, true: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio.
    """
    # replicate the normalization calls even though mse_metric also normalizes
    pred_n = min_max_normalize_np(pred)
    true_n = min_max_normalize_np(true)

    mse = mse_metric_np(pred, true)
    if mse == 0:
        return float("inf")
    # max over all entries of the normalized true array
    max_val = np.max(true_n)
    # same formula: 20*log10(MAX) - 10*log10(MSE)
    return 20 * np.log10(max_val) - 10 * np.log10(mse)

import torch
import torch.nn.functional as F
import torch.fft


def hilbert_transform(x: torch.Tensor) -> torch.Tensor:
    """
    Compute the Hilbert transform along the last dimension of a real-valued tensor.

    The Hilbert transform produces the analytic signal from a real-valued input,
    where the output is the imaginary part of the analytic signal. This is achieved
    by performing a Fast Fourier Transform (FFT), applying a filter to retain only
    positive frequencies (with appropriate scaling), and then taking the inverse FFT.

    Important: this implementation is done fully in PyTorch and supports GPU acceleration
    and backpropagation.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (batch, s), where 'batch' can be any leading dimensions
        and 's' is the size of the last dimension. The tensor must be real-valued.

    Returns
    -------
    torch.Tensor
        The imaginary part of the analytic signal, with the same shape as the input (batch, s).
        This represents the Hilbert transform of the input.

    Notes
    -----
    - The implementation uses PyTorch's FFT functions for efficiency.
    - For even-length signals, the Nyquist frequency is handled appropriately.
    - For odd-length signals, the filter is adjusted accordingly.
    - The function assumes the input is real-valued; complex inputs may produce unexpected results.

    Examples
    --------
    >>> import torch
    >>> x = torch.randn(2, 10)  # Batch of 2, length 10
    >>> ht = hilbert_transform(x)
    >>> ht.shape
    torch.Size([2, 10])
    """
    X = torch.fft.fft(x, dim=-1)
    n = x.shape[-1]
    h = torch.zeros(n, device=x.device, dtype=X.dtype)
    if n % 2 == 0:
        h[0] = 1.0
        h[1 : n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    X = X * h
    x_analytic = torch.fft.ifft(X, dim=-1)
    return x_analytic.imag


def composite_loss(
    y_raman: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
    return_components: bool = False,
):
    """
    Computes a composite loss function for training a physics-informed neural network (PINN)
    in the context of coherent anti-Stokes Raman spectroscopy (CARS) and Raman spectrum estimation.
    The loss combines three components:
    - MSE loss: Measures fidelity between the predicted resonant component and ground truth Raman spectrum.
    - KK loss: Enforces the Kramers-Kronig relation by comparing the predicted resonant component
        to the Hilbert transform of the estimated resonant part (CARS minus non-resonant background).
    - NRB loss: Penalizes high-frequency variations in the predicted non-resonant background
        using first and second derivative terms for smoothness.
    Args:
            y_raman (torch.Tensor): Ground truth Raman spectrum of shape [batch, s].
            y_res (torch.Tensor): Predicted resonant component of shape [batch, s].
            y_nrb (torch.Tensor): Predicted non-resonant background of shape [batch, s].
            x_cars (torch.Tensor): Input raw CARS spectrum of shape [batch, s].
            lambdas (dict[str, float]): Dictionary containing loss weights for 'mse', 'kk', and 'nrb'.
                    If a key is missing, its weight defaults to 1.
            return_components (bool, optional): If True, returns a tuple (total_loss, components_dict)
                    where components_dict contains individual loss values. Defaults to False.

    Returns:
            torch.Tensor or tuple: The total composite loss as a scalar tensor. If return_components
            is True, returns a tuple (total_loss, components_dict) where components_dict is a dict
            with keys 'mse', 'kk', 'nrb' and their respective scalar values.

    """
    # Fidelity Loss: Mean Squared Error between predicted Raman and ground truth.
    mse_loss = torch.mean((y_res - y_raman) ** 2)

    # KK Loss: enforce that the resonant part matches the Hilbert transform of (CARS - NRB).
    resonant_estimate = x_cars - y_nrb
    expected_raman = hilbert_transform(resonant_estimate)
    kk_loss_val = torch.mean((y_res - expected_raman) ** 2)

    # NRB Smoothness Loss: penalize high-frequency changes in the NRB estimate.
    nrb_loss = torch.mean((y_nrb[:, 1:] - y_nrb[:, :-1]) ** 2)
    second_deriv = torch.mean((y_nrb[:, 2:] - 2 * y_nrb[:, 1:-1] + y_nrb[:, :-2]) ** 2)

    total_loss = lambdas.get("mse", 1.0) * mse_loss + lambdas.get("kk", 1.0) * kk_loss_val + lambdas.get("nrb", 1.0) * (second_deriv + nrb_loss)

    if return_components:
        components = {"mse": mse_loss.item(), "kk": kk_loss_val.item(), "nrb": nrb_loss.item() + second_deriv.item()}
        return total_loss, components

    return total_loss


def loss_like_vector(
    _: torch.Tensor,
    y_res: torch.Tensor,
    y_nrb: torch.Tensor,
    x_cars: torch.Tensor,
    lambdas: dict[str, float],
) -> torch.Tensor:
    """
    Computes a composite loss function for training a physics-informed neural network (PINN) model,
    combining mean squared error (MSE), Kramers-Kronig (KK) relation enforcement, and non-resonant
    background (NRB) smoothness penalties.
    This loss function is designed for signal decomposition tasks, such as separating resonant and
    non-resonant components in coherent anti-Stokes Raman scattering (CARS) spectroscopy. It enforces
    physical constraints like the KK relation between resonant and non-resonant parts, while promoting
    smoothness in the NRB estimate.
    Parameters
    ----------
    _ : torch.Tensor
        Placeholder tensor (unused in the current implementation). Typically represents predicted
        resonant output, but set to a constant MSE loss here.
    y_res : torch.Tensor
        Predicted resonant component of the signal. Shape should match the expected output dimensions.
    y_nrb : torch.Tensor
        Predicted non-resonant background (NRB) component of the signal. Used for smoothness penalties
        and KK relation computation.
    x_cars : torch.Tensor
        Input CARS signal data. Used in the KK loss to estimate the resonant part.
    lambdas : dict[str, float]
        Dictionary of weighting coefficients for different loss components. Expected keys:
        - "mse": Weight for the MSE loss (currently fixed to 1.0).
        - "kk": Weight for the Kramers-Kronig loss.
        - "nrb": Weight for the NRB smoothness loss (combines first and second derivative penalties).
    Returns
    -------
    torch.Tensor
        The total composite loss value, a scalar tensor, computed as a weighted sum of:
        - MSE loss (fixed to 1.0).
        - KK loss: Enforces that the resonant part matches the Hilbert transform of (x_cars - y_nrb).
        - NRB smoothness loss: Penalizes high-frequency changes and curvature in y_nrb using first
          and second differences.
    Notes
    -----
    - The MSE loss is currently hardcoded to 1.0 and not computed from inputs. Uncomment and modify
      the relevant lines to include actual MSE computation (e.g., between y_res and a target).
    - The KK loss relies on a `safe_kk_loss` function, which should implement the Kramers-Kronig
      relation check.
    - NRB smoothness is enforced via absolute differences (first derivative) and second derivatives
      to reduce noise in the NRB estimate.
    - This function assumes batched inputs (e.g., y_res.shape[0] is batch size) and operates along
      the feature dimension for differences.
    """

    mse_loss = 1  # loss_fn(y_res, y_raman)
    # KK Loss: enforce that the resonant part matches the Hilbert transform of (CARS - NRB).
    # resonant_estimate = x_cars - y_nrb
    # expected_raman = hilbert_transform(resonant_estimate)
    # kk_loss_val = loss_fn(y_res, expected_raman)
    kk_loss_val = safe_kk_loss(y_res, x_cars, y_nrb)

    # NRB Smoothness Loss: penalize high-frequency changes in the NRB estimate.
    nrb_loss = torch.mean(torch.abs((y_nrb[:, 1:] - y_nrb[:, :-1])))
    second_deriv = torch.mean((torch.abs(y_nrb[:, 2:] - 2 * y_nrb[:, 1:-1] + y_nrb[:, :-2])))
    # print(mse_loss.item(), kk_loss_val.item(), nrb_loss.item(), second_deriv.item())

    total_loss = lambdas.get("mse", 1.0) * mse_loss + lambdas.get("kk", 1.0) * kk_loss_val + lambdas.get("nrb", 1.0) * (second_deriv + nrb_loss)
    return total_loss


def loss_fn(recon_x: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Computes a combined loss function consisting of L1 loss and a weighted KL divergence.
    The inputs are first normalized by dividing by their sum along the last dimension (with a small epsilon for numerical stability).
    The loss is calculated as the L1 loss between the flattened reconstructed and target tensors, plus 0.1 times the KL divergence
    between the log of the reconstructed tensor (plus epsilon) and the target tensor, using batchmean reduction.
    Args:
        recon_x (torch.Tensor): The reconstructed tensor, expected to be of shape compatible with normalization and flattening to (..., 1000).
        x (torch.Tensor): The target tensor, expected to be of shape compatible with normalization and flattening to (..., 1000).
    Returns:
        torch.Tensor: The computed loss value as a scalar tensor.

    TODO: Verify that the flattening to 1000 elements is appropriate for the input shapes.
    TODO: Consider adding checks for input dimensions and types for robustness.
    """

    recon_x = recon_x / (torch.sum(recon_x, dim=-1, keepdim=True) + 1e-8)

    x = x / (torch.sum(x, dim=-1, keepdim=True) + 1e-8)

    BCE = F.l1_loss(recon_x.view(-1, 1000), x.view(-1, 1000)) + 0.1 * F.kl_div(torch.log(recon_x + 1e-8), x, reduction="batchmean")
    return BCE


def safe_kk_loss(y_res: torch.Tensor, x_cars: torch.Tensor, y_nrb: torch.Tensor) -> torch.Tensor:
    """
    Computes a numerically stable KK loss using L1 + KL divergence
    between the predicted resonant signal and the Hilbert transform
    of (x_cars - y_nrb).
    """
    with torch.no_grad():
        resonant_estimate = x_cars - y_nrb
        expected_raman = hilbert_transform(resonant_estimate)

    # Normalize both (to act like probability distributions)
    # y_res_n = y_res / (y_res.sum(dim=-1, keepdim=True) + 1e-8)
    # exp_n = expected_raman / (expected_raman.sum(dim=-1, keepdim=True) + 1e-8)

    # Clamp for safety
    # y_res_n = torch.clamp(y_res_n, min=1e-6, max=1.0)
    # exp_n = torch.clamp(exp_n, min=1e-6, max=1.0)

    # L1 + KL divergence
    l1 = F.l1_loss(y_res, expected_raman)
    # kl = F.kl_div(torch.log(y_res_n), exp_n, reduction="batchmean")

    if torch.isnan(l1):  # or torch.isnan(kl):
        print("NaN in KK loss! l1 =", l1.item())
        print('y_res sum:", y_res.sum(dim=-1)')
        print('expected_raman sum:", expected_raman.sum(dim=-1)')
    # print(l1.item(), kl.item())

    return l1  # + 0.1 * kl

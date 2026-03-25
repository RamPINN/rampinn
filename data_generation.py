import numpy as np

MAX_FEATURES = 15
WAVE_POINTS = 1000
NU = np.linspace(0, 1, WAVE_POINTS)


def random_chi3() -> np.ndarray:
    """
    Generates a random spectrum without NRB.

    Returns
    -------
    params : np.ndarray
        Matrix of parameters. Each row corresponds to the [amplitude, resonance, linewidth]
        of each generated feature, shape (n_lor, 3).
    """
    n_lor = np.random.randint(1, MAX_FEATURES)
    a = np.random.uniform(0, 1, n_lor)
    w = np.random.uniform(0, 1, n_lor)
    g = np.random.uniform(0.001, 0.008, n_lor)
    params = np.c_[a, w, g]
    return params


def build_chi3(params: np.ndarray) -> np.ndarray:
    """
    Builds the normalized chi3 complex vector.

    Parameters
    ----------
    params : np.ndarray
        Parameters array of shape (n_lor, 3), where each row is [amplitude, resonance, linewidth].

    Returns
    -------
    chi3 : np.ndarray
        Complex chi3 vector of shape (n_points,).
    """
    chi3 = np.sum(params[:, 0] / (-NU[:, np.newaxis] + params[:, 1] - 1j * params[:, 2]), axis=1)
    return chi3 / np.max(np.abs(chi3))


def sigmoid(x: np.ndarray, c: float, b: float) -> np.ndarray:
    """
    Computes the sigmoid function.

    Parameters
    ----------
    x : np.ndarray
        Input array.
    c : float
        Center parameter.
    b : float
        Steepness parameter.

    Returns
    -------
    result : np.ndarray
        Sigmoid output array.
    """
    return 1 / (1 + np.exp(-(x - c) * b))


def generate_nrb(degree: int = 5) -> np.ndarray:
    """
    Produces a normalized NRB using a random polynomial of a given degree.

    Parameters
    ----------
    degree : int, optional
        Degree of the polynomial (e.g., 1 = linear, 3 = cubic, etc.). Default is 5.

    Returns
    -------
    nrb : np.ndarray
        Normalized NRB of shape (n_points,).
    """
    # Generate random coefficients: higher-degree terms less influential
    coeffs = []
    for i in range(degree + 1):
        if i == 0 or i == 1:  # constant and linear terms
            coeffs.append(np.random.uniform(-1, 1))
        else:  # higher-order terms non linear
            coeffs.append(np.random.randint(-10, 10))

    nrb = np.polyval(coeffs, NU)
    nrb = nrb - np.min(nrb)
    nrb = nrb / np.max(nrb)
    return nrb


def get_spectrum(degree: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Produces a CARS spectrum.

    It outputs the normalized CARS and the corresponding imaginary part of chi3.

    Parameters
    ----------
    degree : int, optional
        Degree of the polynomial for NRB. Default is 5.

    Returns
    -------
    cars : np.ndarray
        Normalized CARS spectrum of shape (n_points,).
    chi3_imag : np.ndarray
        Imaginary part of chi3 of shape (n_points,).
    """
    chi3 = build_chi3(random_chi3()) * np.random.uniform(0.3, 1)
    nrb = generate_nrb(degree)
    noise = np.random.randn(WAVE_POINTS) * np.random.uniform(0.0005, 0.003)  # frequency increases with value
    cars = (np.abs(chi3 + nrb) ** 2) / 2 + noise

    return cars, chi3.imag


def generate_batch(size: int = 1, degree: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates a batch of CARS spectra and corresponding Raman spectra.

    Parameters
    ----------
    size : int, optional
        Number of spectra to generate. Default is 1.
    degree : int, optional
        Degree of the polynomial for NRB. Default is 5.

    Returns
    -------
    x : np.ndarray
        Array of CARS spectra, shape (size, n_points).
    y : np.ndarray
        Array of Raman spectra (imaginary part of chi3), shape (size, n_points).
    """
    x = np.empty((size, WAVE_POINTS))
    y = np.empty((size, WAVE_POINTS))

    for i in range(size):
        x[i, :], y[i, :] = get_spectrum(degree)
    return x, y


if __name__ == "__main__":
    np.random.seed(42)

    # Note: 7 is the actual degree to model CARS
    degrees = [7]
    # Note: for generating data with different degrees of non-linearity as ablation robustness study
    degrees += [50, 75, 100]

    for degree in degrees:
        x, y = generate_batch(2000, degree=degree)
        np.save(f"data_synthetic/CARS_synthetic_D{degree:03d}.npy", x)
        np.save(f"data_synthetic/Raman_synethetic_D{degree:03d}.npy", y)
        print(f"Generated data with polynomial degree {degree}")
        print(f"x shape: {x.shape}, y shape: {y.shape}")

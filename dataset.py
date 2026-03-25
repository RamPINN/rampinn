__all__ = ["SpectraDataset", "get_dataset"]

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SpectraDataset(Dataset):
    def __init__(self, cars: np.ndarray, raman: np.ndarray, scale_type: str = "minmax"):
        """
        Args:
            cars (np.array): Array of CARS spectra, shape (N, s)
            raman (np.array): Array of Raman spectra, shape (N, s)
            scale_type (str): Scaling method ('minmax', 'standard', 'log', 'none')
        """

        self.scale_type: str = scale_type

        # Convert to torch tensors first
        self.cars = torch.tensor(cars, dtype=torch.float32)
        self.raman = torch.tensor(raman, dtype=torch.float32)

        # Apply scaling
        if scale_type == "minmax":
            self.cars = self.minmax_scale(self.cars)
            self.raman = self.minmax_scale(self.raman)
        elif scale_type == "standard":
            self.cars = self.standardize(self.cars)
            self.raman = self.standardize(self.raman)
        elif scale_type == "log":
            self.cars = self.log_transform(self.cars)
            self.raman = self.log_transform(self.raman)
        elif scale_type == "none":
            pass  # Already tensors
        else:
            raise ValueError("Invalid scale_type. Choose from ['minmax', 'standard', 'log', 'none']")

    def minmax_scale(self, data: torch.Tensor) -> torch.Tensor:
        return (data - torch.min(data, dim=0, keepdim=True)[0]) / (torch.max(data, dim=0, keepdim=True)[0] - torch.min(data, dim=0, keepdim=True)[0])

    def standardize(self, data: torch.Tensor) -> torch.Tensor:
        return (data - torch.mean(data, dim=0, keepdim=True)) / torch.std(data, dim=0, keepdim=True)

    def log_transform(self, data: torch.Tensor) -> torch.Tensor:
        return torch.log1p(data)

    def __len__(self) -> int:
        return self.cars.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cars[idx], self.raman[idx]


def get_dataset(data_folder: str, scale_type: str = "minmax", degree: str | None = None) -> SpectraDataset:
    folder = Path(data_folder)
    if folder.is_file():
        raise ValueError(f"data_folder should be a directory, got file: {data_folder}")
    if not folder.exists():
        raise ValueError(f"data_folder does not exist: {data_folder}")

    # Expected naming standard: CARS_synthetic_D{degree}.npy and Raman_synthetic_D{degree}.npy
    # special case: if degree is None, load CARS_synthetic.npy and Raman_synthetic.npy
    if degree is None:
        cars = np.load(folder / "CARS_synthetic.npy")
        raman = np.load(folder / "Raman_synthetic.npy")
    else:
        cars = np.load(folder / f"CARS_synthetic_D{degree:03d}.npy")
        raman = np.load(folder / f"Raman_synthetic_D{degree:03d}.npy")

    return SpectraDataset(cars, raman, scale_type)

import numpy as np
import torch
from torch.utils.data import Dataset

class PoseSequenceDataset(Dataset):
    def __init__(self, npz_path: str, split: str):
        data = np.load(npz_path, allow_pickle=True)
        self.X = data["X"]            # [N, L, D] float32
        self.y = data["y"]            # [N] int64
        self.splits = data["splits"]  # [N] array of str (train/val/test)
        mask = self.splits == split
        self.X = self.X[mask]
        self.y = self.y[mask]
        if self.X.ndim != 3:
            raise ValueError("X must be [N, L, D]")
        # standardize per-feature (optional but helpful)
        self.mean = self.X.mean(axis=(0,1), keepdims=True)
        self.std = self.X.std(axis=(0,1), keepdims=True) + 1e-6
        self.X = (self.X - self.mean) / self.std

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])     # [L,D], float32
        y = torch.tensor(self.y[idx]).long()  # []
        return x, y

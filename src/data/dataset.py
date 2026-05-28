import os
import numpy as np
import torch
from torch.utils.data import Dataset


class HousePriceDataset(Dataset):
    def __init__(self, data_dir="data/processed", split="train"):
        if split == "train":
            path = os.path.join(data_dir, "train.csv")
        elif split == "val":
            path = os.path.join(data_dir, "val.csv")
        elif split == "test":
            path = os.path.join(data_dir, "test.csv")
        else:
            raise ValueError(f"Unknown split: {split}")

        import pandas as pd
        df = pd.read_csv(path)

        self.y = torch.tensor(df["price"].values, dtype=torch.float32).reshape(-1, 1)
        X_df = df.drop(columns=["price"])
        self.X = torch.tensor(X_df.values, dtype=torch.float32)
        self.n_features = self.X.shape[1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
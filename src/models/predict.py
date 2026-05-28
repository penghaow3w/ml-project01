import os
import sys
import numpy as np
import torch
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.neural_net import HousePriceNN

MODEL_PATH = "models/house_price_model.pth"
PROCESSED_DIR = "data/processed"
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler_params.npy")
ENCODERS_PATH = os.path.join(PROCESSED_DIR, "label_encoders.npy")
FEATURE_COLS_PATH = os.path.join(PROCESSED_DIR, "feature_columns.npy")


class PricePredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model(model_path)
        self._load_preprocessing()

    def _load_model(self, model_path):
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.input_dim = checkpoint["input_dim"]
        hidden_dims = checkpoint.get("hidden_dims", [256, 128, 64, 32])

        self.model = HousePriceNN(input_dim=self.input_dim, hidden_dims=hidden_dims).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def _load_preprocessing(self):
        scaler_data = np.load(SCALER_PATH, allow_pickle=True).item()
        self.scaler_mean = scaler_data["mean"]
        self.scaler_scale = scaler_data["scale"]

        self.label_encoders = np.load(ENCODERS_PATH, allow_pickle=True).item()
        self.feature_columns = np.load(FEATURE_COLS_PATH, allow_pickle=True).tolist()

    def predict(self, input_dict):
        X = np.zeros(len(self.feature_columns))

        for i, col in enumerate(self.feature_columns):
            if col in input_dict:
                val = input_dict[col]

                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    val_str = str(val)
                    if val_str in le.classes_:
                        X[i] = le.transform([val_str])[0]
                    else:
                        X[i] = 0
                elif col in ["size_m2", "days_until_available", "deposit"]:
                    val = float(val) if val is not None else 0.0
                    idx = ["size_m2", "days_until_available", "deposit"].index(col)
                    X[i] = (val - self.scaler_mean[idx]) / max(self.scaler_scale[idx], 1e-8)
                else:
                    X[i] = float(val) if val is not None else 0.0
            else:
                X[i] = 0.0

        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prediction = self.model(X_tensor).cpu().item()

        return round(prediction, 2)


_predictor_instance = None


def get_predictor():
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = PricePredictor()
    return _predictor_instance


if __name__ == "__main__":
    predictor = get_predictor()

    sample = {
        "city": "Amsterdam",
        "size_m2": 30,
        "room_type": "room",
        "furnishing": "furnished",
        "includes_utilities": "yes",
        "days_until_available": 30,
    }
    predicted_price = predictor.predict(sample)
    print(f"Sample input: {sample}")
    print(f"Predicted monthly rent: €{predicted_price}")
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.dataset import HousePriceDataset
from models.neural_net import HousePriceNN


MODEL_SAVE_PATH = "models/house_price_model.pth"
BATCH_SIZE = 64
EPOCHS = 300
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 30


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(dataloader.dataset)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            total_loss += loss.item() * X_batch.size(0)

            all_preds.append(predictions.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())

    all_preds = np.concatenate(all_preds).flatten()
    all_targets = np.concatenate(all_targets).flatten()

    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
    mape = np.mean(np.abs((all_targets - all_preds) / (all_targets + 1e-8))) * 100

    return total_loss / len(dataloader.dataset), mae, rmse, mape


def train():
    print("=" * 60)
    print("Training House Price Neural Network")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = HousePriceDataset(split="train")
    val_dataset = HousePriceDataset(split="val")
    test_dataset = HousePriceDataset(split="test")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    input_dim = train_dataset.n_features
    print(f"Input features: {input_dim}")
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    model = HousePriceNN(input_dim=input_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None

    os.makedirs("models", exist_ok=True)

    print("\nStarting training (early stopping on validation set)...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mae, val_rmse, val_mape = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val MAE: €{val_mae:.2f} | "
                f"Val RMSE: €{val_rmse:.2f} | "
                f"Val MAPE: {val_mape:.1f}%"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "hidden_dims": [256, 128, 64, 32],
        },
        MODEL_SAVE_PATH,
    )
    print(f"\nModel saved to: {MODEL_SAVE_PATH}")

    _, final_mae, final_rmse, final_mape = evaluate(
        model, test_loader, criterion, device
    )
    print(f"\nFinal Evaluation on Test Set (never seen during training):")
    print(f"  MAE:  €{final_mae:.2f}")
    print(f"  RMSE: €{final_rmse:.2f}")
    print(f"  MAPE: {final_mape:.1f}%")

    return model


if __name__ == "__main__":
    train()
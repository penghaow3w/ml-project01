"""
End-to-end test: generates synthetic data and runs the full pipeline.
No scraping or Selenium required.
"""
import os
import sys
import csv
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

CITIES = [
    "Amsterdam", "Rotterdam", "The Hague", "Utrecht", "Eindhoven",
    "Groningen", "Tilburg", "Almere", "Breda", "Nijmegen",
]
ROOM_TYPES = ["Room", "Studio", "Apartment", "Anti-squat", "Student Housing"]
FURNISHING = ["Uncarpeted", "Unfurnished", "Furnished"]
FACILITIES = [
    "Private bathroom", "Private kitchen", "Private toilet", "Internet available",
]
STATUSES = ["Student", "Working", "Working student", "Looking for a job"]
OTHER_OPTIONS = ["Smoking inside allowed", "Pets inside allowed"]
ROOMMATES_NUMBERS = ["None", "4 or less", "8 or less", "More than 8"]
ROOMMATES_GENDERS = ["Male", "Female", "Mixed"]
OWNER_TYPES = ["Private owner", "Real estate agent", "Roommate", "Other"]
AVAILABILITIES = ["Indefinite period", "Temporary"]


def generate_synthetic_data(n=500):
    print(f"\n[TEST 1] Generating {n} synthetic listings...")

    city_price_per_m2 = {
        "Amsterdam": 28, "Rotterdam": 20, "The Hague": 20,
        "Utrecht": 19, "Eindhoven": 16, "Groningen": 14,
        "Tilburg": 13, "Almere": 14, "Breda": 13, "Nijmegen": 12,
    }

    rows = []
    for i in range(n):
        city = random.choice(CITIES)
        room_type = random.choice(ROOM_TYPES)
        size = round(random.uniform(8, 100), 1)
        base = city_price_per_m2.get(city, 14)

        if room_type == "Apartment":
            base *= 0.85
        elif room_type == "Studio":
            base *= 1.1
        elif room_type == "Anti-squat":
            base *= 0.4
        elif room_type == "Student Housing":
            base *= 0.7

        price = round(size * base + random.uniform(-60, 90), 2)
        price = max(price, 180)

        furnishing = random.choice(FURNISHING)
        if furnishing == "Furnished":
            price *= random.uniform(1.05, 1.2)

        utils = "yes" if random.random() < 0.35 else "no"
        if utils == "yes":
            price = round(price * random.uniform(1.02, 1.08), 2)

        n_fac = random.randint(0, 3)
        my_facilities = random.sample(FACILITIES, n_fac) if n_fac > 0 else []

        avail = random.choice(AVAILABILITIES) if random.random() < 0.5 else ""

        ideal_count = str(random.randint(1, 5)) if random.random() < 0.4 else ""

        gender = random.choice(["male", "female", ""])

        age_min = str(random.randint(16, 25)) if random.random() < 0.3 else ""
        age_max = str(random.randint(30, 60)) if random.random() < 0.3 and age_min else ""

        n_status = random.randint(0, 2)
        my_statuses = random.sample(STATUSES, n_status) if n_status > 0 else []

        n_other = random.randint(0, 1)
        my_others = random.sample(OTHER_OPTIONS, n_other) if n_other > 0 else []

        roommates_number = random.choice(ROOMMATES_NUMBERS) if random.random() < 0.4 else ""

        roommates_gender = random.choice(ROOMMATES_GENDERS) if random.random() < 0.3 else ""

        owner_type = random.choice(OWNER_TYPES) if random.random() < 0.5 else ""

        avail_days = random.randint(0, 90)
        avail_date = (datetime.now() + timedelta(days=avail_days)).strftime("%d %b %Y")

        rows.append({
            "price": price,
            "size_m2": size,
            "city": city,
            "room_type": room_type,
            "furnishing": furnishing,
            "includes_utilities": utils,
            "available_date": avail_date,
            "facilities": ";".join(my_facilities),
            "availability": avail,
            "ideal_tenant_count": ideal_count,
            "gender": gender,
            "age_min": age_min,
            "age_max": age_max,
            "status": ";".join(my_statuses),
            "other": ";".join(my_others),
            "roommates_number": roommates_number,
            "roommates_gender": roommates_gender,
            "owner_type": owner_type,
            "url": f"https://kamernet.nl/test/{i}",
        })

    os.makedirs("data/raw", exist_ok=True)
    with open("data/raw/listings.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Generated {len(rows)} listings -> data/raw/listings.csv")
    return rows


def test_preprocessing():
    print(f"\n[TEST 2] Testing data preprocessing...")
    from src.data.preprocessing import run_preprocessing
    run_preprocessing("data/raw/listings.csv")

    assert os.path.exists("data/processed/train.csv")
    assert os.path.exists("data/processed/val.csv")
    assert os.path.exists("data/processed/test.csv")
    assert os.path.exists("data/processed/scaler_params.npy")
    assert os.path.exists("data/processed/label_encoders.npy")
    assert os.path.exists("data/processed/feature_columns.npy")

    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    test_df = pd.read_csv("data/processed/test.csv")
    feature_cols = np.load("data/processed/feature_columns.npy", allow_pickle=True)

    print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Price range: {train_df['price'].min():.0f} - {train_df['price'].max():.0f}")


def test_dataset():
    print(f"\n[TEST 3] Testing PyTorch Dataset...")
    from src.data.dataset import HousePriceDataset
    train_ds = HousePriceDataset(split="train")
    val_ds = HousePriceDataset(split="val")
    test_ds = HousePriceDataset(split="test")
    X, y = train_ds[0]
    assert X.shape[0] == train_ds.n_features
    assert y.shape == (1,)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"  {train_ds.n_features} features")
    print(f"  Sample X shape={list(X.shape)}, y={y.item():.2f}")


def test_model():
    print(f"\n[TEST 4] Testing neural network...")
    import torch
    from src.models.neural_net import HousePriceNN
    from src.data.dataset import HousePriceDataset
    train_ds = HousePriceDataset(split="train")
    model = HousePriceNN(input_dim=train_ds.n_features)
    params = sum(p.numel() for p in model.parameters())
    print(f"  Input dim: {train_ds.n_features}, Params: {params:,}")
    out = model(torch.randn(4, train_ds.n_features))
    assert out.shape == (4, 1), f"Bad output shape: {out.shape}"
    print(f"  Forward pass OK: [4, {train_ds.n_features}] -> [4, 1]")


def test_training():
    print(f"\n[TEST 5] Testing training loop...")
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.data.dataset import HousePriceDataset
    from src.models.neural_net import HousePriceNN

    torch.manual_seed(42)
    train_ds = HousePriceDataset(split="train")
    val_ds = HousePriceDataset(split="val")
    test_ds = HousePriceDataset(split="test")
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = HousePriceNN(input_dim=train_ds.n_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    losses = []
    for _ in range(30):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
        losses.append(loss.item())

    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            val_preds.append(model(X_b).numpy())
            val_targets.append(y_b.numpy())

    test_preds, test_targets = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            test_preds.append(model(X_b).numpy())
            test_targets.append(y_b.numpy())

    vp = np.concatenate(val_preds).flatten()
    vt = np.concatenate(val_targets).flatten()
    tp = np.concatenate(test_preds).flatten()
    tt = np.concatenate(test_targets).flatten()
    test_mae = np.mean(np.abs(tp - tt))
    test_mape = np.mean(np.abs((tt - tp) / (tt + 1e-8))) * 100

    print(f"  Loss: {losses[0]:.0f} -> {losses[-1]:.0f} ({(losses[0]-losses[-1])/losses[0]*100:.0f}% reduced)")
    os.makedirs("models", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": train_ds.n_features,
        "hidden_dims": [256, 128, 64, 32],
    }, "models/house_price_model.pth")
    print(f"  Model saved, Val MAE={np.mean(np.abs(vp-vt)):.0f}, Test MAE={test_mae:.0f}, Test MAPE={test_mape:.1f}%")


def test_prediction():
    print(f"\n[TEST 6] Testing prediction...")
    from src.models.predict import get_predictor
    predictor = get_predictor()
    cases = [
        {"city": "Amsterdam", "size_m2": 25, "room_type": "Room", "furnishing": "Furnished"},
        {"city": "Eindhoven", "size_m2": 15, "room_type": "Room", "roommates_number": "None"},
        {"city": "Eindhoven", "size_m2": 25, "room_type": "Room", "roommates_number": "None"},
        {"city": "Rotterdam", "size_m2": 50, "room_type": "Studio"},
    ]
    for c in cases:
        p = predictor.predict(c)
        print(f"  {c['city']:12s} {c['size_m2']:5.0f}m2 {c.get('room_type',''):12s} -> {p:8.2f}")

    city_prices = {}
    for city in ["Amsterdam", "Rotterdam", "Eindhoven", "Groningen"]:
        p = predictor.predict({"city": city, "size_m2": 20})
        city_prices[city] = p
    ams, ein = city_prices["Amsterdam"], city_prices["Eindhoven"]
    if ams > ein:
        print(f"  Sanity check OK: Amsterdam(={ams:.0f}) > Eindhoven(={ein:.0f})")
    else:
        print(f"  Note: Amsterdam(={ams:.0f}) vs Eindhoven(={ein:.0f}) - expected Ams > Ein")


def test_flask_app():
    print(f"\n[TEST 7] Testing Flask app...")
    from src.web.app import app
    with app.test_client() as c:
        resp = c.get("/")
        assert resp.status_code == 200
        print(f"  GET / -> {resp.status_code}")

        resp = c.post("/api/predict", json={"city": "Eindhoven", "size_m2": 15})
        assert resp.status_code == 200
        result = resp.get_json()
        print(f"  POST /api/predict -> {resp.status_code}, price={result['predicted_rent']:.2f}")

        resp = c.post("/api/predict", json={
            "city": "Amsterdam", "size_m2": 40, "room_type": "Apartment",
            "furnishing": "Furnished", "facilities": ["Private bathroom", "Internet available"],
        })
        assert resp.status_code == 200
        print(f"  POST /api/predict (full) -> {resp.status_code}, price={resp.get_json()['predicted_rent']:.2f}")


def test_module_imports():
    print(f"[TEST 0] Testing imports...")
    for mod in [
        "src.scraper.config", "src.data.preprocessing",
        "src.data.dataset", "src.models.neural_net", "src.models.predict",
    ]:
        __import__(mod)
        print(f"  OK {mod}")


if __name__ == "__main__":
    print("=" * 60)
    print("End-to-End Project Test")
    print("=" * 60)

    tests = [
        ("Module Imports", test_module_imports),
        ("Synthetic Data", lambda: generate_synthetic_data(500)),
        ("Preprocessing", test_preprocessing),
        ("PyTorch Dataset", test_dataset),
        ("Model Architecture", test_model),
        ("Training Loop", test_training),
        ("Prediction", test_prediction),
        ("Flask App", test_flask_app),
    ]

    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"\n  FAILED [{name}]: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)

    if failed == 0:
        print("\n  All tests passed!")
        print("\n  Next: scrape real data to get meaningful predictions:")
        print("    venv\\Scripts\\python.exe -m src.scraper.kamernet_scraper")
        print("    venv\\Scripts\\python.exe -m src.data.preprocessing")
        print("    venv\\Scripts\\python.exe -m src.models.train")
        print("    venv\\Scripts\\python.exe -m src.web.app")
    else:
        print(f"\n  {failed} test(s) failed.")
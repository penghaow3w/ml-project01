import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


RAW_PATH = "data/raw/listings.csv"
PROCESSED_DIR = "data/processed"
TRAIN_PATH = os.path.join(PROCESSED_DIR, "train.csv")
VAL_PATH = os.path.join(PROCESSED_DIR, "val.csv")
TEST_PATH = os.path.join(PROCESSED_DIR, "test.csv")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler_params.npy")
ENCODERS_PATH = os.path.join(PROCESSED_DIR, "label_encoders.npy")
FEATURE_COLS_PATH = os.path.join(PROCESSED_DIR, "feature_columns.npy")


FACILITIES_LIST = [
    "private bathroom", "private kitchen", "private toilet", "internet available",
]
STATUS_LIST = ["student", "working", "working student", "looking for a job"]
OTHER_LIST = ["smoking inside allowed", "pets inside allowed"]


def load_raw_data(path=RAW_PATH):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} raw listings")
    return df


def clean_data(df):
    df = df.copy()

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["size_m2"] = pd.to_numeric(df["size_m2"], errors="coerce")

    mask = (
        df["price"].notna()
        & (df["price"] > 50)
        & (df["price"] < 10000)
        & df["size_m2"].notna()
        & (df["size_m2"] >= 5)
        & (df["size_m2"] < 500)
    )
    df = df[mask].copy()

    df["price_per_m2"] = df["price"] / df["size_m2"]

    df["city"] = df["city"].fillna("Unknown")
    df["room_type"] = df["room_type"].fillna("Unknown")
    df["furnishing"] = df["furnishing"].fillna("")
    df["furnishing"] = df["furnishing"].apply(lambda x: x if x else "unspecified")
    df["includes_utilities"] = df["includes_utilities"].fillna("no")
    df["includes_utilities"] = df["includes_utilities"].apply(
        lambda x: "yes" if str(x).lower() == "yes" else "no"
    )

    df["available_date"] = pd.to_datetime(df["available_date"], errors="coerce")
    today = pd.Timestamp.now()
    df["days_until_available"] = (df["available_date"] - today).dt.days
    df["days_until_available"] = df["days_until_available"].fillna(0).clip(-30, 365)

    df["facilities"] = df["facilities"].fillna("")
    for fac in FACILITIES_LIST:
        col_name = f"facility_{fac.replace(' ', '_')}"
        df[col_name] = df["facilities"].apply(
            lambda x, f=fac: 1 if f in str(x).lower() else 0
        )

    df["availability"] = df["availability"].fillna("")
    df["availability_indefinite"] = df["availability"].apply(
        lambda x: 1 if "indefinite" in str(x).lower() else 0
    )
    df["availability_temporary"] = df["availability"].apply(
        lambda x: 1 if "temporary" in str(x).lower() else 0
    )

    df["ideal_tenant_count"] = pd.to_numeric(df.get("ideal_tenant_count", 0), errors="coerce").fillna(0)

    df["gender"] = df.get("gender", "").fillna("")
    df["gender"] = df["gender"].apply(
        lambda x: str(x).strip().lower() if str(x).strip().lower() in ("male", "female") else ""
    )

    df["age_min"] = pd.to_numeric(df.get("age_min", ""), errors="coerce").fillna(0).clip(0, 99)
    df["age_max"] = pd.to_numeric(df.get("age_max", ""), errors="coerce").fillna(0).clip(0, 99)

    df["status"] = df.get("status", "").fillna("")
    for s in STATUS_LIST:
        col_name = f"status_{s.replace(' ', '_')}"
        df[col_name] = df["status"].apply(
            lambda x, st=s: 1 if st in str(x).lower() else 0
        )

    df["other"] = df.get("other", "").fillna("")
    for o in OTHER_LIST:
        col_name = f"other_{o.replace(' ', '_')}"
        df[col_name] = df["other"].fillna("").apply(
            lambda x, ot=o: 1 if ot in str(x).lower() else 0
        )

    df["roommates_number"] = df.get("roommates_number", "").fillna("")
    roommate_order = {"none": 0, "4 or less": 1, "8 or less": 2, "more than 8": 3}
    df["roommates_ordinal"] = (
        df["roommates_number"]
        .str.lower()
        .map(roommate_order)
        .fillna(0)
        .astype(int)
    )

    df["roommates_gender"] = df.get("roommates_gender", "").fillna("")
    df["roommates_gender"] = df["roommates_gender"].apply(
        lambda x: str(x).strip() if str(x).strip() in ("Male", "Female", "Mixed") else ""
    )

    df["owner_type"] = df.get("owner_type", "").fillna("")
    df["owner_type"] = df["owner_type"].apply(
        lambda x: str(x).strip() if str(x).strip() in (
            "Private owner", "Real estate agent", "Roommate", "Other"
        ) else ""
    )

    print(f"After cleaning: {len(df)} listings")
    return df


def encode_features(df, label_encoders=None, scaler=None, fit=True):
    df = df.copy()

    categorical_cols = [
        "city", "room_type", "furnishing", "includes_utilities",
        "gender", "roommates_gender", "owner_type",
    ]
    numerical_cols = [
        "size_m2", "days_until_available", "ideal_tenant_count",
        "age_min", "age_max", "roommates_ordinal",
    ]

    if fit:
        label_encoders = {}
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le
    else:
        for col in categorical_cols:
            if col in df.columns:
                le = label_encoders[col]
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
                df[col] = le.transform(df[col])

    numerical_cols_present = [c for c in numerical_cols if c in df.columns]
    for col in numerical_cols_present:
        df[col] = df[col].fillna(df[col].median() if fit else 0)

    if fit:
        scaler = StandardScaler()
        df[numerical_cols_present] = scaler.fit_transform(df[numerical_cols_present])
    else:
        df[numerical_cols_present] = scaler.transform(df[numerical_cols_present])

    return df, label_encoders, scaler


def prepare_features(df):
    exclude_cols = {
        "price", "price_per_m2", "url", "available_date",
        "facilities", "availability", "status", "other",
        "roommates_number",
    }

    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].copy()
    y = df["price"].values

    return X, y, feature_cols


def run_preprocessing(raw_path=RAW_PATH):
    print("=" * 60)
    print("Data Preprocessing")
    print("=" * 60)

    df = load_raw_data(raw_path)
    df = clean_data(df)

    X, y, feature_cols = prepare_features(df)
    X, label_encoders, scaler = encode_features(X, fit=True)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X.values, y, test_size=0.4, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    print(f"Train set:      {len(X_train)} samples (60%)")
    print(f"Validation set: {len(X_val)} samples (20%)")
    print(f"Test set:       {len(X_test)} samples (20%)")
    print(f"Number of features: {X.shape[1]}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_df = pd.DataFrame(X_train, columns=feature_cols)
    train_df["price"] = y_train
    train_df.to_csv(TRAIN_PATH, index=False)

    val_df = pd.DataFrame(X_val, columns=feature_cols)
    val_df["price"] = y_val
    val_df.to_csv(VAL_PATH, index=False)

    test_df = pd.DataFrame(X_test, columns=feature_cols)
    test_df["price"] = y_test
    test_df.to_csv(TEST_PATH, index=False)

    np.save(SCALER_PATH, {"mean": scaler.mean_, "scale": scaler.scale_}, allow_pickle=True)
    np.save(ENCODERS_PATH, label_encoders, allow_pickle=True)
    np.save(FEATURE_COLS_PATH, feature_cols, allow_pickle=True)

    print(f"\nTrain data saved to: {TRAIN_PATH}")
    print(f"Test data saved to: {TEST_PATH}")
    print(f"Scaler saved to: {SCALER_PATH}")
    print(f"Encoders saved to: {ENCODERS_PATH}")


if __name__ == "__main__":
    run_preprocessing()
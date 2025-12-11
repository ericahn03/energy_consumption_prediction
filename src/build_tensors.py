import torch
import numpy as np
import pandas as pd

ENGINEERED_PATH = "data/engineered_climate_energy.csv"

# Read engineered data
df = pd.read_csv(ENGINEERED_PATH)
df["date"] = pd.to_datetime(df["date"])

# Feature columns (last one is country_id, kept unscaled)
# Keep raw 'year'/'month' in the dataframe for splitting but
# only use engineered & cyclical encodings for the model.
feature_cols = [
    "temperature",
    "humidity",
    "temp_anom",
    "hum_anom",
    "industrial_activity",
    "industrial_activity_lag1",
    "energy_consumption_lag1",
    "energy_roll7",
    "energy_roll30",
    "co2_emissions_lag1",
    "co2_roll7",
    "energy_price_lag1",
    "price_roll7",        
    "price_roll30",       
    "price_vol7",        
    "renewable_share",
    "hdd_18",
    "cdd_22",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "country_id",
]

target_cols = [
    "energy_consumption",
    "co2_emissions",
    "industrial_activity",
    "energy_price",
]

if "energy_price_lag1" not in df.columns:
    df["energy_price_lag1"] = (
        df.groupby("country")["energy_price"].shift(1).fillna(method="bfill")
    )

X_all = df[feature_cols].values.astype(np.float32)
y_all = df[target_cols].values.astype(np.float32)

num_countries = df["country_id"].nunique()
num_features = len(feature_cols)
num_targets = len(target_cols)

print("Shapes:")
print("  X_all:", X_all.shape)
print("  y_all:", y_all.shape)
print("  num_countries:", num_countries)
print("  num_features:", num_features)
print("  num_targets:", num_targets)

# Time-based split: train=2020-22, val=2023, test=2024
train_mask = df["year"] <= 2022
val_mask = df["year"] == 2023
test_mask = df["year"] == 2024

X_train_np = X_all[train_mask].copy()
y_train_np = y_all[train_mask].copy()
X_val_np = X_all[val_mask].copy()
y_val_np = y_all[val_mask].copy()
X_test_np = X_all[test_mask].copy()
y_test_np = y_all[test_mask].copy()

# Continuous feature indices: everything except the last column (country_id)
cont_feat_idx = np.arange(num_features - 1)

feat_mean = X_train_np[:, cont_feat_idx].mean(axis=0)
feat_std = X_train_np[:, cont_feat_idx].std(axis=0)
feat_std[feat_std < 1e-6] = 1.0

# Scale continuous features only
X_train_np[:, cont_feat_idx] = (X_train_np[:, cont_feat_idx] - feat_mean) / feat_std
X_val_np[:, cont_feat_idx] = (X_val_np[:, cont_feat_idx] - feat_mean) / feat_std
X_test_np[:, cont_feat_idx] = (X_test_np[:, cont_feat_idx] - feat_mean) / feat_std

# Target scaling (helps MSE training)
targ_mean = y_train_np.mean(axis=0)
targ_std = y_train_np.std(axis=0)
targ_std[targ_std < 1e-6] = 1.0

y_train_np = (y_train_np - targ_mean) / targ_std
y_val_np = (y_val_np - targ_mean) / targ_std
y_test_np = (y_test_np - targ_mean) / targ_std

# Convert to tensors
X_train = torch.from_numpy(X_train_np)
y_train = torch.from_numpy(y_train_np)
X_val = torch.from_numpy(X_val_np)
y_val = torch.from_numpy(y_val_np)
X_test = torch.from_numpy(X_test_np)
y_test = torch.from_numpy(y_test_np)

print("Train / val / test shapes (after scaling):")
print("  X_train:", X_train.shape)
print("  y_train:", y_train.shape)
print("  X_val:", X_val.shape)
print("  y_val:", y_val.shape)
print("  X_test:", X_test.shape)
print("  y_test:", y_test.shape)

train_years = sorted(df.loc[train_mask, "year"].unique())
val_years = sorted(df.loc[val_mask, "year"].unique())
test_years = sorted(df.loc[test_mask, "year"].unique())
print("  train years:", train_years)
print("  val years:", val_years)
print("  test years:", test_years)

# Expose scaler stats so evaluate_model can unscale predictions and use baselines
feature_mean = torch.from_numpy(feat_mean.astype(np.float32))
feature_std = torch.from_numpy(feat_std.astype(np.float32))
target_mean = torch.from_numpy(targ_mean.astype(np.float32))
target_std = torch.from_numpy(targ_std.astype(np.float32))

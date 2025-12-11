import os
import numpy as np
import pandas as pd
import torch

from build_tensors import (
    X_test,
    y_test,
    X_val,
    y_val,
    num_features,
    num_countries,
    num_targets,
    target_mean,
    target_std,
    feature_mean,
    feature_std,
    X_train,
    y_train,
)
from model_mtl import MultiTaskRegressor

ENGINEERED_PATH = "data/engineered_climate_energy.csv"
MODEL_PATH = "models/mtl_energy_model.pt"
OUT_CSV = "data/test_with_predictions.csv"

# Keep this in sync with build_tensors.py
FEATURE_COLS = [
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


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mc_predict(model, x_tensor, n_samples: int, device):
    """
    Monte Carlo dropout predictions.
    Returns:
      mean_scaled: [N, T]
      std_scaled:  [N, T]
    """
    model.train()  # keep dropout active
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            p = model(x_tensor.to(device)).cpu().numpy()
            preds.append(p)

    preds = np.stack(preds, axis=0)  # [S, N, T]
    mean_scaled = preds.mean(axis=0)
    std_scaled = preds.std(axis=0)
    return mean_scaled, std_scaled


def make_persistence_baseline(
    X_scaled: torch.Tensor,
    feature_mean_np: np.ndarray,
    feature_std_np: np.ndarray,
):
    """
    Persistence baseline: predict each target as its 1-day lag.
    Uses *_lag1 feature columns.
    Returns y_persist in ORIGINAL target units [N, 4].
    """
    X_np = X_scaled.numpy()

    # Map from target name to lag feature name
    lag_map = {
        "energy_consumption": "energy_consumption_lag1",
        "co2_emissions": "co2_emissions_lag1",
        "industrial_activity": "industrial_activity_lag1",
        "energy_price": "energy_price_lag1",
    }
    target_names = list(lag_map.keys())

    y_persist = np.zeros((X_np.shape[0], len(target_names)), dtype=np.float32)

    for t_idx, t_name in enumerate(target_names):
        lag_col = lag_map[t_name]
        if lag_col not in FEATURE_COLS:
            raise ValueError(f"Missing lag column {lag_col} in FEATURE_COLS")

        feat_idx = FEATURE_COLS.index(lag_col)

        scaled_vals = X_np[:, feat_idx]
        raw_vals = scaled_vals * feature_std_np[feat_idx] + feature_mean_np[feat_idx]
        y_persist[:, t_idx] = raw_vals

    return y_persist


def calibrate_alphas(
    mc_mean: np.ndarray,
    mc_std: np.ndarray,
    y_true: np.ndarray,
    target_names,
    nominal: float = 0.95,
):
    """
    Calibrate per-target scale factors alpha_t for MC-dropout std so that
    95% intervals [mu ± 1.96 * alpha_t * sigma] match the desired coverage
    on the validation set (approximately).

    Returns:
        alphas: np.ndarray of shape [T]
    """
    S, T = 1, mc_mean.shape[1]  # just to keep notation consistent
    alphas = np.ones(T, dtype=np.float32)

    print("\n=== Calibrating MC-dropout intervals on validation set ===")
    for t in range(T):
        mean_t = mc_mean[:, t]
        std_t = mc_std[:, t]
        y_t = y_true[:, t]

        if np.all(std_t < 1e-6):
            alphas[t] = 1.0
            print(f"{target_names[t]:20s}: std≈0 everywhere, alpha=1.0")
            continue

        best_alpha = 1.0
        best_diff = 1.0
        best_cov = 0.0

        # Search over a reasonable alpha range
        for alpha in np.linspace(0.5, 3.0, 26):  # 0.5, 0.6, ..., 3.0
            lower = mean_t - 1.96 * alpha * std_t
            upper = mean_t + 1.96 * alpha * std_t
            cov = np.mean((y_t >= lower) & (y_t <= upper))
            diff = abs(cov - nominal)
            if diff < best_diff:
                best_diff = diff
                best_alpha = alpha
                best_cov = cov

        alphas[t] = best_alpha
        print(
            f"{target_names[t]:20s}: alpha={best_alpha:.2f}, "
            f"val coverage≈{best_cov*100:.1f}% (target {nominal*100:.1f}%)"
        )

    return alphas


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskRegressor(
        num_features=num_features,
        num_countries=num_countries,
        num_targets=num_targets,
    ).to(device)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    targ_mean_np = target_mean.numpy()
    targ_std_np = target_std.numpy()
    feature_mean_np = feature_mean.numpy()
    feature_std_np = feature_std.numpy()

    target_names = [
        "energy_consumption",
        "co2_emissions",
        "industrial_activity",
        "energy_price",
    ]

    # Neural net predictions on TEST 
    with torch.no_grad():
        preds_scaled_test = model(X_test.to(device)).cpu().numpy()

    y_test_scaled = y_test.numpy()
    y_true_test = y_test_scaled * targ_std_np + targ_mean_np  # [N_test,4]
    y_pred_test = preds_scaled_test * targ_std_np + targ_mean_np

    print("=== Test metrics (unscaled, neural net) ===")
    for i, name in enumerate(target_names):
        m = mae(y_true_test[:, i], y_pred_test[:, i])
        r = rmse(y_true_test[:, i], y_pred_test[:, i])
        print(f"{name:20s}: MAE={m:.3f} | RMSE={r:.3f}")

    # Baseline 1: Global mean predictor
    global_mean_scaled = y_train.numpy().mean(axis=0)
    global_mean = global_mean_scaled * targ_std_np + targ_mean_np
    y_mean_baseline = np.tile(global_mean[None, :], (y_true_test.shape[0], 1))

    print("\n=== Baseline: Global mean (train-set mean per target) ===")
    for i, name in enumerate(target_names):
        m = mae(y_true_test[:, i], y_mean_baseline[:, i])
        r = rmse(y_true_test[:, i], y_mean_baseline[:, i])
        print(f"{name:20s}: MAE={m:.3f} | RMSE={r:.3f}")

    # Baseline 2: Persistence (lag-1)
    y_persist = make_persistence_baseline(
        X_test,
        feature_mean_np=feature_mean_np,
        feature_std_np=feature_std_np,
    )

    print("\n=== Baseline: Persistence (1-day lag for each target) ===")
    for i, name in enumerate(target_names):
        m = mae(y_true_test[:, i], y_persist[:, i])
        r = rmse(y_true_test[:, i], y_persist[:, i])
        print(f"{name:20s}: MAE={m:.3f} | RMSE={r:.3f}")

    # Uncertainty via Monte Carlo dropout
    print("\n=== Monte Carlo dropout uncertainty ===")
    mc_samples_val = 30
    mc_mean_val_scaled, mc_std_val_scaled = mc_predict(
        model, X_val, mc_samples_val, device
    )
    mc_mean_val = mc_mean_val_scaled * targ_std_np + targ_mean_np
    mc_std_val = mc_std_val_scaled * targ_std_np

    y_val_true = y_val.numpy() * targ_std_np + targ_mean_np

    alphas = calibrate_alphas(
        mc_mean_val,
        mc_std_val,
        y_val_true,
        target_names,
        nominal=0.95,
    )

    # Now evaluate calibrated coverage on the TEST set
    mc_samples_test = 30
    mc_mean_test_scaled, mc_std_test_scaled = mc_predict(
        model, X_test, mc_samples_test, device
    )
    mc_mean_test = mc_mean_test_scaled * targ_std_np + targ_mean_np
    mc_std_test = mc_std_test_scaled * targ_std_np

    print("\n=== Test-set 95% interval coverage (calibrated) ===")
    for i, name in enumerate(target_names):
        mean_i = mc_mean_test[:, i]
        std_i = mc_std_test[:, i]
        alpha_i = alphas[i]
        lower = mean_i - 1.96 * alpha_i * std_i
        upper = mean_i + 1.96 * alpha_i * std_i
        inside = np.logical_and(
            y_true_test[:, i] >= lower, y_true_test[:, i] <= upper
        ).mean()
        print(
            f"{name:20s}: alpha={alpha_i:.2f}, "
            f"test coverage≈{inside*100:.1f}% (target 95.0%)"
        )

    # Load test dataframe and attach predictions
    df = pd.read_csv(ENGINEERED_PATH)
    df["date"] = pd.to_datetime(df["date"])

    test_mask = df["year"] == 2024
    test_df = df[test_mask].reset_index(drop=True)

    # Attach true values
    test_df["true_energy"] = y_true_test[:, 0]
    test_df["true_co2"] = y_true_test[:, 1]
    test_df["true_industrial"] = y_true_test[:, 2]
    test_df["true_energy_price"] = y_true_test[:, 3]

    # Attach model predictions
    test_df["pred_energy"] = y_pred_test[:, 0]
    test_df["pred_co2"] = y_pred_test[:, 1]
    test_df["pred_industrial"] = y_pred_test[:, 2]
    test_df["pred_energy_price"] = y_pred_test[:, 3]

    # Attach epistemic uncertainty (std from MC dropout, uncalibrated and calibrated)
    test_df["pred_energy_std"] = mc_std_test[:, 0]
    test_df["pred_co2_std"] = mc_std_test[:, 1]
    test_df["pred_industrial_std"] = mc_std_test[:, 2]
    test_df["pred_energy_price_std"] = mc_std_test[:, 3]

    test_df["pred_energy_std_calib"] = mc_std_test[:, 0] * alphas[0]
    test_df["pred_co2_std_calib"] = mc_std_test[:, 1] * alphas[1]
    test_df["pred_industrial_std_calib"] = mc_std_test[:, 2] * alphas[2]
    test_df["pred_energy_price_std_calib"] = mc_std_test[:, 3] * alphas[3]

    # Scenario analysis
    X_test_base = X_test.numpy()

    def apply_scenario(
        X_scaled_base: np.ndarray,
        changes: dict,
        feature_mean_np: np.ndarray,
        feature_std_np: np.ndarray,
    ) -> np.ndarray:
        """
        changes: dict mapping feature_name -> (mode, value)
        mode:
          - "add":        raw_feature += value
          - "mult":       raw_feature *= value
          - "add_clip01": raw_feature = clip(raw + value, 0, 1)
        Returns a new scaled feature array.
        """
        X_new = X_scaled_base.copy()
        for feat_name, (mode, val) in changes.items():
            if feat_name not in FEATURE_COLS:
                raise ValueError(f"Scenario feature '{feat_name}' not in FEATURE_COLS.")
            idx = FEATURE_COLS.index(feat_name)

            raw = X_new[:, idx] * feature_std_np[idx] + feature_mean_np[idx]

            if mode == "add":
                raw_new = raw + float(val)
            elif mode == "mult":
                raw_new = raw * float(val)
            elif mode == "add_clip01":
                raw_new = np.clip(raw + float(val), 0.0, 1.0)
            else:
                raise ValueError(f"Unknown scenario mode: {mode}")

            X_new[:, idx] = (raw_new - feature_mean_np[idx]) / feature_std_np[idx]
        return X_new

    scenarios = {
        "temp_plus2": {"temp_anom": ("add", 2.0)},   # +2°C anomaly
        "temp_plus4": {"temp_anom": ("add", 4.0)},   # +4°C anomaly
        "renew_plus10pp": {"renewable_share": ("add_clip01", 0.10)},  # +10pp renewables
    }

    scenario_results = {}

    for scen_name, scen_changes in scenarios.items():
        X_scen_np = apply_scenario(
            X_test_base, scen_changes, feature_mean_np, feature_std_np
        )
        X_scen = torch.from_numpy(X_scen_np.astype(np.float32))

        with torch.no_grad():
            scen_scaled = model(X_scen.to(device)).cpu().numpy()
        scen_unscaled = scen_scaled * targ_std_np + targ_mean_np

        scenario_results[scen_name] = scen_unscaled

    # Attach scenario columns (energy + CO2 only, for clarity)
    for scen_name, scen_vals in scenario_results.items():
        test_df[f"pred_energy_{scen_name}"] = scen_vals[:, 0]
        test_df[f"pred_co2_{scen_name}"] = scen_vals[:, 1]

    # Summaries of scenario effects
    print("\n=== Scenario analysis (average Δ vs. baseline, 2024 only) ===")
    for scen_name, scen_vals in scenario_results.items():
        delta_energy = float(np.mean(scen_vals[:, 0] - y_pred_test[:, 0]))
        delta_co2 = float(np.mean(scen_vals[:, 1] - y_pred_test[:, 1]))
        print(
            f"{scen_name:15s} | "
            f"Δ energy_consumption (mean) = {delta_energy:.2f} "
            f"| Δ co2_emissions (mean) = {delta_co2:.2f}"
        )

    # Country-level error breakdown 
    print("\n=== Country-level MAE (energy_consumption, 2024 test) ===")
    test_df["abs_err_energy"] = (
        test_df["true_energy"] - test_df["pred_energy"]
    ).abs()
    energy_by_country = (
        test_df.groupby("country")["abs_err_energy"].mean().sort_values()
    )
    print("  Best 3 (lowest MAE):")
    for c, v in energy_by_country.head(3).items():
        print(f"    {c:20s}: MAE={v:.2f}")
    print("  Worst 3 (highest MAE):")
    for c, v in energy_by_country.tail(3).items():
        print(f"    {c:20s}: MAE={v:.2f}")

    print("\n=== Country-level MAE (co2_emissions, 2024 test) ===")
    test_df["abs_err_co2"] = (test_df["true_co2"] - test_df["pred_co2"]).abs()
    co2_by_country = (
        test_df.groupby("country")["abs_err_co2"].mean().sort_values()
    )
    print("  Best 3 (lowest MAE):")
    for c, v in co2_by_country.head(3).items():
        print(f"    {c:20s}: MAE={v:.2f}")
    print("  Worst 3 (highest MAE):")
    for c, v in co2_by_country.tail(3).items():
        print(f"    {c:20s}: MAE={v:.2f}")

    # ---------- Save enriched test CSV ----------
    test_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved test predictions (baseline + uncertainty + scenarios) to: {OUT_CSV}")


if __name__ == "__main__":
    main()

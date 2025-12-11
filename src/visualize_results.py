import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ENGINEERED_PATH = "data/engineered_climate_energy.csv"
TEST_PRED_PATH = "data/test_with_predictions.csv"
HIST_PATH = "models/training_history.npz"
FIG_DIR = "figures"


def ensure_fig_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def plot_training_curves():
    """
    Plot train vs validation loss across epochs using models/training_history.npz
    saved by train_model.py.
    """
    if not os.path.exists(HIST_PATH):
        print(f"[training_curves] No history file found at {HIST_PATH}, skipping.")
        return

    data = np.load(HIST_PATH)
    train_loss = data["train_loss"]
    val_loss = data["val_loss"]

    epochs = np.arange(1, len(train_loss) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_loss, label="Train loss")
    plt.plot(epochs, val_loss, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted MSE loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "training_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[training_curves] Saved to {out_path}")


def plot_feature_target_correlation():
    """
    Plot a correlation heatmap between selected features and targets
    from the engineered dataset saved by feature_engineering.py.
    """
    if not os.path.exists(ENGINEERED_PATH):
        print(f"[correlation] No engineered CSV at {ENGINEERED_PATH}, skipping.")
        return

    df = pd.read_csv(ENGINEERED_PATH)

    # Choose a subset of features + all targets for readability
    features = [
        "temperature",
        "humidity",
        "temp_anom",
        "hum_anom",
        "industrial_activity",
        "energy_price",
        "renewable_share",
        "hdd_18",
        "cdd_22",
        "energy_roll7",
        "co2_roll7",
    ]
    targets = [
        "energy_consumption",
        "co2_emissions",
        "industrial_activity",
        "energy_price",
    ]

    cols = [c for c in features + targets if c in df.columns]
    df_corr = df[cols].corr()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(df_corr.values, vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(ticks=np.arange(len(cols)), labels=cols, rotation=90)
    plt.yticks(ticks=np.arange(len(cols)), labels=cols)
    plt.title("Feature / Target Correlation (Engineered Dataset)")
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "feature_target_correlation.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[correlation] Saved to {out_path}")


def plot_true_vs_pred_scatter():
    """
    For each target, plot true vs predicted values on the 2024 test set,
    using data/test_with_predictions.csv produced by evaluate_model.py.

    Each scatter includes:
      - y = x reference line (perfect predictions)
      - Least-squares best-fit line (pred = a * true + b)
      - R^2, slope, and intercept annotated on the plot
    """
    if not os.path.exists(TEST_PRED_PATH):
        print(f"[true_vs_pred] No test predictions CSV at {TEST_PRED_PATH}, skipping.")
        return

    df = pd.read_csv(TEST_PRED_PATH)

    pairs = [
        ("true_energy", "pred_energy", "Energy consumption"),
        ("true_co2", "pred_co2", "CO₂ emissions"),
        ("true_industrial", "pred_industrial", "Industrial activity"),
        ("true_energy_price", "pred_energy_price", "Energy price"),
    ]

    for true_col, pred_col, title in pairs:
        if true_col not in df.columns or pred_col not in df.columns:
            print(f"[true_vs_pred] Columns {true_col} / {pred_col} missing, skipping.")
            continue

        y_true = df[true_col].values
        y_pred = df[pred_col].values

        plt.figure(figsize=(5, 5))
        plt.scatter(y_true, y_pred, s=5, alpha=0.3)

        # y = x reference line (perfect predictions)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=1)

        # Best-fit line: pred ≈ a * true + b
        # Use numpy.polyfit for simple OLS
        a, b = np.polyfit(y_true, y_pred, 1)
        x_fit = np.array([min_val, max_val])
        y_fit = a * x_fit + b
        plt.plot(x_fit, y_fit, linewidth=1.5)

        # R^2 (coefficient of determination)
        # Compute from correlation coefficient between y_true and y_pred
        if np.std(y_true) > 0 and np.std(y_pred) > 0:
            r = np.corrcoef(y_true, y_pred)[0, 1]
            r2 = r ** 2
        else:
            r2 = np.nan

        # Annotation with slope, intercept, R^2 in axes coordinates
        annotation = f"slope = {a:.2f}\nintercept = {b:.1f}\n$R^2$ = {r2:.2f}"
        ax = plt.gca()
        ax.text(
            0.05,
            0.95,
            annotation,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round", alpha=0.2),
        )

        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title(f"True vs Predicted – {title}")
        plt.tight_layout()

        # Make filename safe
        safe_name = (
            title.lower()
            .replace(" ", "_")
            .replace("₀", "0")
            .replace("₁", "1")
            .replace("₂", "2")
            .replace("₃", "3")
        )
        out_path = os.path.join(FIG_DIR, f"true_vs_pred_{safe_name}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[true_vs_pred] Saved {title} scatter to {out_path}")


def plot_country_target_error_heatmap():
    """
    Build a heatmap of MAE per (country, target) for the 2024 test set.
    This uses the true/pred columns written by evaluate_model.py.
    """
    if not os.path.exists(TEST_PRED_PATH):
        print(f"[country_heatmap] No test predictions CSV at {TEST_PRED_PATH}, skipping.")
        return

    df = pd.read_csv(TEST_PRED_PATH)

    # Ensure required columns exist
    needed = [
        "country",
        "true_energy",
        "pred_energy",
        "true_co2",
        "pred_co2",
        "true_industrial",
        "pred_industrial",
        "true_energy_price",
        "pred_energy_price",
    ]
    if any(c not in df.columns for c in needed):
        print("[country_heatmap] Some required columns missing, skipping.")
        return

    df_err = pd.DataFrame()
    df_err["country"] = df["country"]
    df_err["MAE_energy"] = (df["true_energy"] - df["pred_energy"]).abs()
    df_err["MAE_co2"] = (df["true_co2"] - df["pred_co2"]).abs()
    df_err["MAE_industrial"] = (df["true_industrial"] - df["pred_industrial"]).abs()
    df_err["MAE_price"] = (df["true_energy_price"] - df["pred_energy_price"]).abs()

    grouped = df_err.groupby("country").mean()

    # Order countries by average MAE across all targets
    grouped["MAE_avg"] = grouped.mean(axis=1)
    grouped = grouped.sort_values("MAE_avg")
    grouped = grouped.drop(columns=["MAE_avg"])

    targets = grouped.columns.tolist()
    countries = grouped.index.tolist()
    mat = grouped.values  # shape [num_countries, num_targets]

    plt.figure(figsize=(7, max(4, len(countries) * 0.35)))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(ticks=np.arange(len(targets)), labels=targets, rotation=45, ha="right")
    plt.yticks(ticks=np.arange(len(countries)), labels=countries)
    plt.title("MAE by Country and Target (2024 Test Set)")
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "country_target_mae_heatmap.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[country_heatmap] Saved to {out_path}")


def main():
    ensure_fig_dir()
    plot_training_curves()
    plot_feature_target_correlation()
    plot_true_vs_pred_scatter()
    plot_country_target_error_heatmap()
    print("[visualize_results] All visualizations generated.")


if __name__ == "__main__":
    main()

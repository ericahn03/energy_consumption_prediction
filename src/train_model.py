import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from build_tensors import (
    X_train,
    y_train,
    X_val,
    y_val,
    num_features,
    num_countries,
    num_targets,
)

from model_mtl import MultiTaskRegressor

MODEL_PATH = "models/mtl_energy_model.pt"
HIST_PATH = "models/training_history.npz"


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)

    batch_size = 256
    max_epochs = 60
    lr = 1e-3
    patience = 8           # early stopping patience on validation loss
    max_grad_norm = 5.0    # gradient clipping

    # Upweight industrial_activity AND energy-related targets a bit:
    # [energy_consumption, co2_emissions, industrial_activity, energy_price]
    task_weights_np = np.array([1.5, 1.0, 2.0, 1.5], dtype=np.float32)

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskRegressor(
        num_features=num_features,
        num_countries=num_countries,
        num_targets=num_targets,
    ).to(device)

    # Small L2 weight decay to combat mild underfitting / over-smoothing
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Convert weights to a tensor on the right device
    task_weights = torch.from_numpy(task_weights_np).to(device)

    best_val_loss = float("inf")
    best_state_dict = None
    best_epoch = -1
    no_improve = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(max_epochs):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            preds = model(xb)  # [batch, 4]

            # Weighted MSE across tasks
            diff_sq = (preds - yb) ** 2  # [batch, 4]
            weighted_diff_sq = diff_sq * task_weights  # broadcast over batch
            loss = weighted_diff_sq.mean()

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            train_losses.append(loss.item())

        # Validation pass (same weighted objective)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                diff_sq = (preds - yb) ** 2
                weighted_diff_sq = diff_sq * task_weights
                loss = weighted_diff_sq.mean()
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch+1:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f}"
        )

        # Early stopping check
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state_dict = model.state_dict()
            best_epoch = epoch + 1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}.")
                break

    if best_state_dict is None:
        best_state_dict = model.state_dict()

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(best_state_dict, MODEL_PATH)
    print(
        f"Saved best model to: {MODEL_PATH} "
        f"(best val_loss={best_val_loss:.4f} at epoch {best_epoch})"
    )

    # Save training curves for analysis / plotting
    np.savez(
        HIST_PATH,
        train_loss=np.array(history["train_loss"]),
        val_loss=np.array(history["val_loss"]),
    )
    print(f"Saved training history to: {HIST_PATH}")


if __name__ == "__main__":
    main()

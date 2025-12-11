import torch
import torch.nn as nn


class MultiTaskRegressor(nn.Module):
    """
    Multi-task regressor with a shared representation and
    a country embedding. Dropout is used both for regularization
    and (optionally) Monte Carlo dropout–based uncertainty estimates.

    This version uses task-specific heads for each target:
      - energy_consumption
      - co2_emissions
      - industrial_activity
      - energy_price
    in that exact order.
    """

    def __init__(
        self,
        num_features: int,
        num_countries: int,
        num_targets: int,
        embed_dim: int = 16,
        hidden_dim: int = 192,   # slightly larger shared capacity
        dropout_p: float = 0.2,
    ):
        super().__init__()

        # Keep for clarity; the architecture assumes 4 targets in fixed order.
        self.num_targets = num_targets

        # Country id is the last feature
        self.country_embed = nn.Embedding(num_countries, embed_dim)

        # Input MLP: all features except country_id, plus embedding
        self.fc = nn.Sequential(
            nn.Linear(num_features - 1 + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
        )

        # Task-specific heads, matching target order:
        # [energy_consumption, co2_emissions, industrial_activity, energy_price]
        self.head_energy = nn.Linear(hidden_dim, 1)
        self.head_co2 = nn.Linear(hidden_dim, 1)
        self.head_industrial = nn.Linear(hidden_dim, 1)
        self.head_price = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, num_features]
        country_ids = x[:, -1].long()
        country_vec = self.country_embed(country_ids)

        other_feats = x[:, :-1]
        h_in = torch.cat([other_feats, country_vec], dim=1)

        h = self.fc(h_in)

        # Concatenate in the exact order of target_cols / target_names
        energy = self.head_energy(h)
        co2 = self.head_co2(h)
        industrial = self.head_industrial(h)
        price = self.head_price(h)

        preds = torch.cat([energy, co2, industrial, price], dim=1)  # [batch, 4]
        return preds

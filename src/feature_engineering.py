import pandas as pd
import numpy as np
import os

RAW_PATH = "data/global_climate_energy_2020_2024.csv"
OUT_PATH = "data/engineered_climate_energy.csv"


def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Could not find input CSV at: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)

    # Rename a few columns so names are shorter and consistent
    df = df.rename(
        columns={
            "avg_temperature": "temperature",
            "co2_emission": "co2_emissions",
            "industrial_activity_index": "industrial_activity",
        }
    )

    # Parse date and sort so lags/rolling are time-consistent
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["country", "date"]).reset_index(drop=True)

    # Basic calendar features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.weekday  # Monday=0

    # Map countries to integer ids for embeddings
    country_to_id = {c: i for i, c in enumerate(df["country"].unique())}
    df["country_id"] = df["country"].map(country_to_id)

    # 1-day lag features per country
    lag_cols = [
        "energy_consumption",
        "co2_emissions",
        "industrial_activity",
        "energy_price",
    ]
    for col in lag_cols:
        df[f"{col}_lag1"] = df.groupby("country")[col].shift(1)

    # 7-day rolling mean of energy consumption per country
    df["energy_roll7"] = (
        df.groupby("country")["energy_consumption"]
        .rolling(window=7, min_periods=3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 30-day rolling mean of energy consumption per country (longer-term trend)
    df["energy_roll30"] = (
        df.groupby("country")["energy_consumption"]
        .rolling(window=30, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 7-day rolling mean of CO2 emissions per country
    df["co2_roll7"] = (
        df.groupby("country")["co2_emissions"]
        .rolling(window=7, min_periods=3)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # ---- NEW: richer structure for energy_price ----
    # 7- and 30-day rolling means
    df["price_roll7"] = (
        df.groupby("country")["energy_price"]
        .rolling(window=7, min_periods=3)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["price_roll30"] = (
        df.groupby("country")["energy_price"]
        .rolling(window=30, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
    )
    # 7-day rolling std as a simple volatility proxy
    df["price_vol7"] = (
        df.groupby("country")["energy_price"]
        .rolling(window=7, min_periods=3)
        .std()
        .reset_index(level=0, drop=True)
    )

    # Monthly climatology for temperature and humidity per country
    monthly_clim = (
        df.groupby(["country", "month"])[["temperature", "humidity"]]
        .mean()
        .rename(
            columns={
                "temperature": "temp_monthly_mean",
                "humidity": "hum_monthly_mean",
            }
        )
        .reset_index()
    )

    df = df.merge(monthly_clim, on=["country", "month"], how="left")

    # Anomalies: deviation from each country's monthly mean
    df["temp_anom"] = df["temperature"] - df["temp_monthly_mean"]
    df["hum_anom"] = df["humidity"] - df["hum_monthly_mean"]

    # Drop early rows where lags/rolling stats are not available
    df_model = df.dropna().reset_index(drop=True)

    # Cyclical encodings for seasonality and day-of-week
    df_model["doy_sin"] = np.sin(2 * np.pi * df_model["day_of_year"] / 365.0)
    df_model["doy_cos"] = np.cos(2 * np.pi * df_model["day_of_year"] / 365.0)
    df_model["dow_sin"] = np.sin(2 * np.pi * df_model["dow"] / 7.0)
    df_model["dow_cos"] = np.cos(2 * np.pi * df_model["dow"] / 7.0)

    # Simple heating/cooling degree day proxies
    df_model["hdd_18"] = np.clip(18.0 - df_model["temperature"], 0.0, None)  # heating
    df_model["cdd_22"] = np.clip(df_model["temperature"] - 22.0, 0.0, None)  # cooling

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df_model.to_csv(OUT_PATH, index=False)
    print(f"Saved engineered dataset to: {OUT_PATH}")
    print(f"Final shape: {df_model.shape}")


if __name__ == "__main__":
    main()

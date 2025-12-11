# Energy Consumption Prediction

This repository contains a full end to end pipeline for building a multi target neural regression model that predicts daily energy consumption, CO2 emissions, industrial activity, and energy price across 50 countries. The workflow includes feature engineering, tensor construction, model training, evaluation, and visualization. 

Here's the steps below:

## 1. Activate Virtual Environment

Like any other project, use a Python virtual environment.

Here's how to initialize:
```bash
python -m venv .venv
.venv\Scripts\activate
```

## 2. Install Dependencies

You can do it via:
```bash
pip install -r requirements.txt
```

## 3. Run via:

Whole workflow can be executed using this in terminal:
```bash
python src/feature_engineering.py; python src/build_tensors.py; python src/train_model.py; python src/evaluate_model.py; python src/visualize_results.py
```
## Additional Notes:
After running, you'll find generated data of:
- data/engineered_climate_energy.csv
- data/test_with_predictions.csv

with model artifacts of:
- models/mtl_energy_model.pt
- models/training_history.npz

and the following figures generated:
- figures/training_curves.png
- figures/feature_target_correlation.png
- figures/country_target_mae_heatmap.png
- figures/true_vs_pred_energy_consumption.png
- figures/true_vs_pred_co2_emissions.png
- figures/true_vs_pred_industrial_activity.png
- figures/true_vs_pred_energy_price.png
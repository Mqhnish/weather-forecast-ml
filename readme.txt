# Weather Prediction System

A machine learning weather forecasting project built using over 116,000 meteorological observations.

The system predicts:

* Temperature (Regression)
* Rainfall Occurrence (Classification)

using engineered atmospheric features and Random Forest models.

## Results

| Metric            | Value   |
| ----------------- | ------- |
| Temperature MAE   | 0.591°C |
| Temperature RMSE  | 0.810°C |
| Temperature R²    | 0.970   |
| Rainfall Accuracy | 96.8%   |

## Key Findings

Feature importance analysis revealed that humidity, time of day, UV index, and atmospheric pressure were the strongest predictors of temperature.

The Random Forest model substantially outperformed a Linear Regression baseline:

* Linear Regression R²: 0.775
* Random Forest R²: 0.970
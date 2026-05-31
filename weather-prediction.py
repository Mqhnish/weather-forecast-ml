#!/usr/bin/env python
# coding: utf-8

# In[ ]:


""""
Weather Prediction System

Author: Mohnish Singh Rawat

Description:
Machine learning weather forecasting system using
Random Forest models to predict temperature and
rainfall occurrence from atmospheric conditions.

Dataset:
Historical meteorological observations
(116,136 weather records)

Models:
- Linear Regression
- Random Forest Regressor
- Random Forest Classifier
"""


# In[ ]:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================================
# WEATHER PREDICTION SYSTEM
# ==========================================================

print("Downloading dataset...")

dataset_path = kagglehub.dataset_download(
    "dipakdeshmukh/weather-data-of-punemaharashtraindia2008-2022"
)

csv_path = next(Path(dataset_path).glob("*.csv"))

print(f"Dataset loaded from:\n{csv_path}")

# ==========================================================
# LOAD DATA
# ==========================================================

print("\nLoading dataset...")

df = pd.read_csv(csv_path)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

print("\nPerforming feature engineering...")

df["date_time"] = pd.to_datetime(df["date_time"])

df["month"] = df["date_time"].dt.month
df["hour"] = df["date_time"].dt.hour

df["winddir_sin"] = np.sin(
    np.radians(df["winddirDegree"])
)

df["winddir_cos"] = np.cos(
    np.radians(df["winddirDegree"])
)

# ==========================================================
# FEATURES
# ==========================================================

features = [
    "humidity",
    "pressure",
    "windspeedKmph",
    "WindGustKmph",
    "cloudcover",
    "visibility",
    "DewPointC",
    "uvIndex",
    "sunHour",
    "moon_illumination",
    "winddir_sin",
    "winddir_cos",
    "month",
    "hour"
]

print("\nCleaning data...")

df = df.dropna(
    subset=features + ["tempC", "precipMM"]
)

print(f"Rows after cleaning: {len(df)}")

# ==========================================================
# TARGETS
# ==========================================================

df["rain"] = (df["precipMM"] > 0).astype(int)

X = df[features]
y_temp = df["tempC"]
y_rain = df["rain"]

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

print("\nCreating train-test split...")

X_train, X_test, y_temp_train, y_temp_test = train_test_split(
    X,
    y_temp,
    test_size=0.2,
    random_state=42
)

_, _, y_rain_train, y_rain_test = train_test_split(
    X,
    y_rain,
    test_size=0.2,
    random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# ==========================================================
# MODELS
# ==========================================================

print("\nCreating models...")

linear_model = LinearRegression()

temp_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rain_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

# ==========================================================
# TRAINING
# ==========================================================

print("\nTraining Linear Regression...")
linear_model.fit(X_train, y_temp_train)

print("Training Random Forest Regressor...")
temp_model.fit(X_train, y_temp_train)

print("Training Random Forest Classifier...")
rain_model.fit(X_train, y_rain_train)

print("Training complete.")

# ==========================================================
# PREDICTIONS
# ==========================================================

print("\nMaking predictions...")

linear_predictions = linear_model.predict(X_test)

temp_predictions = temp_model.predict(X_test)

rain_predictions = rain_model.predict(X_test)

print("Predictions complete.")

# ==========================================================
# REGRESSION METRICS
# ==========================================================

temp_mae = mean_absolute_error(
    y_temp_test,
    temp_predictions
)

temp_rmse = np.sqrt(
    mean_squared_error(
        y_temp_test,
        temp_predictions
    )
)

temp_r2 = r2_score(
    y_temp_test,
    temp_predictions
)

linear_r2 = r2_score(
    y_temp_test,
    linear_predictions
)

# ==========================================================
# CLASSIFICATION METRICS
# ==========================================================

rain_acc = accuracy_score(
    y_rain_test,
    rain_predictions
)

# ==========================================================
# RESULTS
# ==========================================================

print("\n===================================")
print("TEMPERATURE PREDICTION RESULTS")
print("===================================")

print(f"MAE  : {temp_mae:.3f}")
print(f"RMSE : {temp_rmse:.3f}")
print(f"R²   : {temp_r2:.3f}")

print("\n===================================")
print("MODEL COMPARISON")
print("===================================")

print(f"Linear Regression R² : {linear_r2:.3f}")
print(f"Random Forest R²     : {temp_r2:.3f}")

print("\n===================================")
print("RAINFALL CLASSIFICATION")
print("===================================")

print(f"Accuracy : {rain_acc:.3f}")

print("\nConfusion Matrix")
print(confusion_matrix(
    y_rain_test,
    rain_predictions
))

print("\nClassification Report")
print(classification_report(
    y_rain_test,
    rain_predictions
))

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

importance = pd.Series(
    temp_model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\n===================================")
print("FEATURE IMPORTANCE")
print("===================================")

print(importance)

# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

Path("images").mkdir(
    exist_ok=True
)

# ==========================================================
# PLOT 1
# ACTUAL VS PREDICTED
# ==========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_temp_test,
    temp_predictions,
    alpha=0.5
)

plt.plot(
    [y_temp_test.min(), y_temp_test.max()],
    [y_temp_test.min(), y_temp_test.max()],
    "r--",
    linewidth=2
)

plt.xlabel("Actual Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")
plt.title("Actual vs Predicted Temperature")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "images/temperature_prediction.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================================
# PLOT 2
# FEATURE IMPORTANCE
# ==========================================================

plt.figure(figsize=(10, 6))

importance.sort_values().plot(
    kind="barh"
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================================
# PLOT 3
# RESIDUAL ANALYSIS
# ==========================================================

residuals = y_temp_test - temp_predictions

plt.figure(figsize=(8, 6))

plt.scatter(
    temp_predictions,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Temperature")
plt.ylabel("Residual Error")
plt.title("Residual Analysis")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "images/residual_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n===================================")
print("PROGRAM COMPLETED SUCCESSFULLY")
print("===================================")


# In[ ]:





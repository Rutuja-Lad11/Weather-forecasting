import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    r"C:\Users\diksh\OneDrive\Documents\all project\Mega Project\weatherProject\maharashtra_daily_prepared.csv"
)   # replace with your dataset name

print("Dataset Columns:\n")
print(df.columns)

# =========================================================
# RAIN PREDICTION MODEL (CLASSIFICATION)
# =========================================================

print("\n================ RAIN MODEL ================\n")

# input features
X_rain = df[[
    'temp_min',
    'temp_max',
    'temp_avg',
    'humidity_avg',
    'pressure_avg',
    'day_of_week',
    'month',
    'day_of_year'
]]

# target column
y_rain = df['is_rain']

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_rain,
    y_rain,
    test_size=0.2,
    random_state=42
)

# load trained model
rain_model = joblib.load(
    r"C:\Users\diksh\OneDrive\Documents\all project\Mega Project\weatherProject\rain_model.pkl"
)


# prediction
rain_pred = rain_model.predict(X_test)

# accuracy
accuracy = accuracy_score(y_test, rain_pred)

print(f"Accuracy : {accuracy * 100:.2f}%")

# confusion matrix
cm = confusion_matrix(y_test, rain_pred)

print("\nConfusion Matrix:\n")
print(cm)

# classification report
print("\nClassification Report:\n")
print(classification_report(y_test, rain_pred))


# =========================================================
# TEMPERATURE MODEL (REGRESSION)
# =========================================================
# =====================================================
# TEMPERATURE MODEL
# =====================================================

print("\n================ TEMPERATURE MODEL ================\n")

temp_model = joblib.load(
    r"C:\Users\diksh\OneDrive\Documents\all project\Mega Project\weatherProject\temp_model.pkl"
)

X_temp = df[[
    'temp_min',
    'temp_max',
    'temp_avg',
    'humidity_avg',
    'pressure_avg',
    'day_of_week',
    'month',
    'day_of_year'
]]

y_temp = df['target_temp_max_6d']

temp_pred = temp_model.predict(X_temp)

print("MAE  :", round(mean_absolute_error(y_temp, temp_pred), 2))

print("MSE  :", round(mean_squared_error(y_temp, temp_pred), 2))

print("RMSE :", round(np.sqrt(mean_squared_error(y_temp, temp_pred)), 2))

print("R2 Score :", round(r2_score(y_temp, temp_pred), 2))

# =========================================================
# HUMIDITY MODEL (REGRESSION)
# =========================================================
# =====================================================
# HUMIDITY MODEL
# =====================================================

print("\n================ HUMIDITY MODEL ================\n")

hum_model = joblib.load(
    r"C:\Users\diksh\OneDrive\Documents\all project\Mega Project\weatherProject\humidity_model.pkl"
)

# create future humidity target
df['target_humidity_6d'] = df['humidity_avg'].shift(-6)

df = df.dropna()

X_hum = df[[
    'temp_min',
    'temp_max',
    'temp_avg',
    'humidity_avg',
    'pressure_avg',
    'day_of_week',
    'month',
    'day_of_year'
]]

y_hum = df['target_humidity_6d']

hum_pred = hum_model.predict(X_hum)

print("MAE  :", round(mean_absolute_error(y_hum, hum_pred), 2))

print("MSE  :", round(mean_squared_error(y_hum, hum_pred), 2))

print("RMSE :", round(np.sqrt(mean_squared_error(y_hum, hum_pred)), 2))

print("R2 Score :", round(r2_score(y_hum, hum_pred), 2))

print("\n=========== MODEL EVALUATION COMPLETED ===========")
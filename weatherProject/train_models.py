import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from xgboost import XGBClassifier


# =========================================================
# LOAD DATASET
# =========================================================

csv_path = r"C:\Users\diksh\OneDrive\Documents\all project\Mega Project\weatherProject\maharashtra_daily_prepared.csv"

data = pd.read_csv(csv_path)

# clean dataset
data = data.dropna()
data = data.drop_duplicates()


# =========================================================
# RAIN PREDICTION MODEL (XGBOOST)
# =========================================================

X_rain = data[[
    'temp_min',
    'temp_max',
    'temp_avg',
    'humidity_avg',
    'pressure_avg',
    'day_of_week',
    'month',
    'day_of_year'
]]

y_rain = data['is_rain']


X_train, X_test, y_train, y_test = train_test_split(
    X_rain,
    y_rain,
    test_size=0.2,
    random_state=42
)

rain_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

# train model
rain_model.fit(X_train, y_train)

# save model
# save model
joblib.dump(rain_model, "rain_model.pkl")

# save xgboost native model
rain_model.get_booster().save_model("rain_model.json")

print("Rain model trained and saved")


# =========================================================
# IMPROVED TEMPERATURE MODEL
# =========================================================

X_temp = data[[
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
y_temp = data['target_temp_max_6d']

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.2,
    random_state=42
)

# Linear Regression model
temp_model = LinearRegression()

# train model
temp_model.fit(X_train, y_train)

# save model
joblib.dump(temp_model, "temp_model.pkl")

print("Temperature model trained and saved")


# =========================================================
# IMPROVED HUMIDITY MODEL
# =========================================================

# create future humidity target
data['target_humidity_6d'] = data['humidity_avg'].shift(-6)

# remove null rows
data = data.dropna()

X_hum = data[[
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
y_hum = data['target_humidity_6d']

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_hum,
    y_hum,
    test_size=0.2,
    random_state=42
)

# Linear Regression model
hum_model = LinearRegression()

# train model
hum_model.fit(X_train, y_train)

# save model
joblib.dump(hum_model, "humidity_model.pkl")

print("Humidity model trained and saved")


print("All models trained successfully!")
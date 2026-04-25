# ============================================
# ENERGY CONSUMPTION PREDICTION + MODEL COMPARISON
# ============================================

# ==============================
# STEP 1 — Import Libraries
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import joblib

print("Libraries Loaded Successfully!")


# ==============================
# STEP 2 — Load Dataset
# ==============================

print("\nLoading datasets...")

df_A = pd.read_csv("db_building_A.csv")
df_B = pd.read_csv("db_building_B.csv")

df_A['Building_ID'] = 'A'
df_B['Building_ID'] = 'B'

df = pd.concat([df_A, df_B], ignore_index=True)

print("Datasets Combined Successfully!")
print("Shape:", df.shape)


# ==============================
# STEP 3 — Data Cleaning
# ==============================

print("\nCleaning Data...")

df.rename(columns={'DATE': 'Timestamp'}, inplace=True)
df['ENERGY'] = pd.to_numeric(df['ENERGY'], errors='coerce')

df.dropna(inplace=True)

print("Data Cleaned!")


# ==============================
# STEP 4 — Feature Engineering
# ==============================

df['Datetime'] = pd.to_datetime(df['Timestamp'])

# Time Features
df['hour'] = df['Datetime'].dt.hour
df['dayofweek'] = df['Datetime'].dt.dayofweek
df['month'] = df['Datetime'].dt.month
df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)

# Weather Derived Feature
df['temp_range'] = df['T2M_MAX'] - df['T2M_MIN']

# Sort data
df = df.sort_values(by=['Building_ID', 'Datetime'])

# Reduce size (optional)
df = df.groupby('Building_ID').tail(20000)

# Lag + Rolling Features
df['lag_1'] = df.groupby('Building_ID')['ENERGY'].shift(1)

df['rolling_mean_3'] = df.groupby('Building_ID')['ENERGY'] \
                        .rolling(3).mean().reset_index(0, drop=True)

df.dropna(inplace=True)

print("Feature Engineering Done!")


# ==============================
# STEP 5 — Encoding
# ==============================

df = pd.get_dummies(df, columns=['Building_ID'], drop_first=True)


# ==============================
# STEP 6 — Feature Selection
# ==============================

X = df[['T2M',
        'RH2M',
        'PRECTOT',
        'HDD18_3',
        'CDD0',
        'CDD10',
        'hour',
        'dayofweek',
        'month',
        'is_weekend',
        'temp_range',
        'lag_1',
        'rolling_mean_3'] +
       [col for col in df.columns if 'Building_ID_' in col]]

y = df['ENERGY']


# ==============================
# STEP 7 — Time-Based Split
# ==============================

print("\nApplying Time-based Split...")

df = df.sort_values('Datetime')

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


# ==============================
# STEP 8 — Train Models
# ==============================

print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=120,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

print("Random Forest Training Complete!")


print("\nTraining Decision Tree...")

dt_model = DecisionTreeRegressor(
    max_depth=12,
    min_samples_leaf=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

print("Decision Tree Training Complete!")


# ==============================
# STEP 9 — Predictions
# ==============================

y_pred_rf = rf_model.predict(X_test)
y_pred_dt = dt_model.predict(X_test)


# ==============================
# SAMPLE PREDICTIONS
# ==============================

comparison_sample = pd.DataFrame({
    'Actual': y_test.iloc[:10].values,
    'RF_Predicted': np.round(y_pred_rf[:10], 2),
    'DT_Predicted': np.round(y_pred_dt[:10], 2)
})

print("\nSample Predictions:")
print(comparison_sample.to_string(index=False))


# ==============================
# STEP 10 — Evaluation
# ==============================

rf_mae = mean_absolute_error(y_test, y_pred_rf)
rf_r2 = r2_score(y_test, y_pred_rf)

dt_mae = mean_absolute_error(y_test, y_pred_dt)
dt_r2 = r2_score(y_test, y_pred_dt)

print("\nModel Performance:")
print(f"Random Forest -> MAE: {rf_mae:.2f}, R2: {rf_r2:.4f}")
print(f"Decision Tree -> MAE: {dt_mae:.2f}, R2: {dt_r2:.4f}")


# ==============================
# STEP 11 — Comparison Table
# ==============================

comparison_df = pd.DataFrame({
    'Model': ['Random Forest', 'Decision Tree'],
    'MAE': [rf_mae, dt_mae],
    'R2 Score': [rf_r2, dt_r2]
})

print("\nComparison Table:")
print(comparison_df)


# ==============================
# GRAPH 1 — Actual vs Predicted (RF)
# ==============================

plt.figure()
plt.scatter(y_test[:300], y_pred_rf[:300])
plt.xlabel("Actual Energy")
plt.ylabel("Predicted Energy")
plt.title("Random Forest: Actual vs Predicted")
plt.grid()
plt.savefig("rf_scatter.png")
plt.show()


# ==============================
# GRAPH 2 — Feature Importance (RF)
# ==============================

importance = rf_model.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance (Random Forest)")
plt.grid()
plt.savefig("feature_importance.png")
plt.show()


# ==============================
# GRAPH 3 — Correlation Heatmap
# ==============================

plt.figure()
sns.heatmap(df[X.columns.tolist() + ['ENERGY']].corr(), annot=False)
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()


# ==============================
# GRAPH 4 — Model Comparison
# ==============================

plt.figure()
plt.bar(comparison_df['Model'], comparison_df['R2 Score'])
plt.title("Model Comparison (R2 Score)")
plt.xlabel("Model")
plt.ylabel("R2 Score")
plt.grid()
plt.savefig("model_comparison.png")
plt.show()


# ==============================
# STEP 12 — Save Models
# ==============================

joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(dt_model, "dt_model.pkl")

print("\nBoth models saved successfully!")

# Optional: also save best model
if rf_r2 > dt_r2:
    print("Random Forest selected as best model!")
else:
    print("Decision Tree selected as best model!")
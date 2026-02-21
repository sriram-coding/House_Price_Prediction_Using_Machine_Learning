"""
House Price Prediction - Classic ML Models
==========================================
Models: Linear Regression, Ridge, Lasso, Decision Tree,
        Random Forest, Gradient Boosting, SVR, KNN
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ─────────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────────
df = pd.read_csv('../data/house_data.csv')
print("="*60)
print("HOUSE PRICE PREDICTION - CLASSIC ML")
print("="*60)
print(f"\nDataset Shape : {df.shape}")
print(f"Price Stats:\n{df['price'].describe()}\n")

# ─────────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────────
df['age']           = 2023 - df['yr_built']
df['renovated']     = (df['yr_renovated'] > 0).astype(int)
df['sqft_per_room'] = df['sqft_living'] / (df['bedrooms'] + df['bathrooms'] + 1)
df['bath_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)

FEATURES = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
    'floors', 'waterfront', 'view', 'condition', 'grade',
    'age', 'renovated', 'sqft_per_room', 'bath_bed_ratio',
    'lat', 'long', 'zipcode'
]

X = df[FEATURES]
y = df['price']

# ─────────────────────────────────────────────
# 3. Train / Test Split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# Scale features
scaler   = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 4. Models
# ─────────────────────────────────────────────
models = {
    "Linear Regression"   : LinearRegression(),
    "Ridge"               : Ridge(alpha=1.0),
    "Lasso"               : Lasso(alpha=100),
    "ElasticNet"          : ElasticNet(alpha=100, l1_ratio=0.5),
    "Decision Tree"       : DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest"       : RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting"   : GradientBoostingRegressor(n_estimators=100, random_state=42),
    "KNN"                 : KNeighborsRegressor(n_neighbors=5),
    "SVR"                 : SVR(kernel='rbf', C=1e5, epsilon=5000),
}

results = []

print("\n" + "="*60)
print(f"{'Model':<22} {'MAE':>10} {'RMSE':>12} {'R²':>8}")
print("-"*60)

for name, model in models.items():
    # Tree-based models use unscaled; others use scaled
    if name in ("Decision Tree", "Random Forest", "Gradient Boosting"):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    else:
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    print(f"{name:<22} {mae:>10,.0f} {rmse:>12,.0f} {r2:>8.4f}")

print("="*60)

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
results_df.to_csv('../data/model_results.csv', index=False)

# ─────────────────────────────────────────────
# 5. Best Model Details
# ─────────────────────────────────────────────
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
print(f"\n🏆 Best Model: {best_name}  (R² = {results_df.iloc[0]['R2']:.4f})")

# Save best model
joblib.dump(best_model, '../models/best_model.pkl')
joblib.dump(scaler,     '../models/scaler.pkl')
print("✅ Model saved to models/")

# ─────────────────────────────────────────────
# 6. Visualizations
# ─────────────────────────────────────────────
os.makedirs('../plots', exist_ok=True)

# 6a. Model Comparison Bar Chart
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Comparison", fontsize=15, fontweight='bold')

for ax, metric in zip(axes, ['R2', 'MAE', 'RMSE']):
    data = results_df.sort_values(metric, ascending=(metric != 'R2'))
    colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(data))]
    if metric != 'R2': colors = colors[::-1]
    ax.barh(data['Model'], data[metric], color=colors)
    ax.set_title(metric)
    ax.set_xlabel(metric)

plt.tight_layout()
plt.savefig('../plots/model_comparison.png', dpi=120, bbox_inches='tight')
plt.close()

# 6b. Actual vs Predicted (best model)
if best_name in ("Decision Tree", "Random Forest", "Gradient Boosting"):
    preds_best = best_model.predict(X_test)
else:
    preds_best = best_model.predict(X_test_s)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_test, preds_best, alpha=0.5, color='steelblue')
lims = [min(y_test.min(), preds_best.min()), max(y_test.max(), preds_best.max())]
axes[0].plot(lims, lims, 'r--', lw=2)
axes[0].set_xlabel("Actual Price")
axes[0].set_ylabel("Predicted Price")
axes[0].set_title(f"Actual vs Predicted — {best_name}")

residuals = y_test.values - preds_best
axes[1].hist(residuals, bins=40, color='steelblue', edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_xlabel("Residual")
axes[1].set_title("Residuals Distribution")

plt.tight_layout()
plt.savefig('../plots/actual_vs_predicted.png', dpi=120, bbox_inches='tight')
plt.close()

# 6c. Feature Importance (Random Forest)
rf = models["Random Forest"]
fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 7))
fi.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title("Feature Importances — Random Forest", fontweight='bold')
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig('../plots/feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()

# 6d. Correlation Heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr = df[FEATURES + ['price']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, linewidths=0.5)
ax.set_title("Correlation Heatmap", fontweight='bold')
plt.tight_layout()
plt.savefig('../plots/correlation_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()

print("✅ Plots saved to plots/")

# ─────────────────────────────────────────────
# 7. Prediction Function Demo
# ─────────────────────────────────────────────
def predict_price(features_dict):
    """Predict house price from a feature dictionary."""
    sample = pd.DataFrame([features_dict])
    sample['age']           = 2023 - sample['yr_built']
    sample['renovated']     = (sample['yr_renovated'] > 0).astype(int)
    sample['sqft_per_room'] = sample['sqft_living'] / (sample['bedrooms'] + sample['bathrooms'] + 1)
    sample['bath_bed_ratio'] = sample['bathrooms'] / (sample['bedrooms'] + 1)
    X_s = scaler.transform(sample[FEATURES])
    return best_model.predict(X_s)[0]

sample_house = {
    'bedrooms': 3, 'bathrooms': 2, 'sqft_living': 1800, 'sqft_lot': 5000,
    'floors': 1, 'waterfront': 0, 'view': 0, 'condition': 3, 'grade': 7,
    'yr_built': 1995, 'yr_renovated': 0, 'zipcode': 98003,
    'lat': 47.5, 'long': -122.2
}

if best_name not in ("Decision Tree", "Random Forest", "Gradient Boosting"):
    predicted = predict_price(sample_house)
    print(f"\n🏠 Sample Prediction: ${predicted:,.0f}")

print("\n✅ All done!")

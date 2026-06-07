"""
House Price Prediction - End-to-End Machine Learning Project
============================================================
Author : CS Undergraduate Portfolio Project
Dataset: California Housing Dataset (Ageron / StatLib, 1990 Census)
         Source: https://github.com/ageron/handson-ml
Goal   : Predict median house values using regression models

ML Pipeline:
  1.  Data Loading
  2.  Data Cleaning
  3.  Exploratory Data Analysis (EDA)
  4.  Feature Engineering
  5.  Train-Test Split + Feature Scaling
  6.  Model Training  (Linear Regression + Random Forest)
  7.  Model Evaluation (MAE, MSE, RMSE, R²)
  8.  Visualizations  (Heatmap, Distributions, Actual vs Predicted,
                       Feature Importance, Model Comparison)
"""

# ─────────────────────────────────────────────────────────────
# SECTION 1: Import Libraries
# ─────────────────────────────────────────────────────────────
# pandas        → data manipulation (tabular data, think Excel in Python)
# numpy         → numerical operations and array math
# matplotlib    → base plotting library
# seaborn       → statistical visualizations built on matplotlib
# sklearn       → machine learning: models, preprocessing, metrics

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")              # Save plots to files (no display window)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Fix random seed → every run gives the same results (reproducibility)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Create output directories
os.makedirs("images", exist_ok=True)
os.makedirs("data",   exist_ok=True)

print("=" * 65)
print("   HOUSE PRICE PREDICTION — END-TO-END ML PIPELINE")
print("=" * 65)


# ─────────────────────────────────────────────────────────────
# SECTION 2: Data Loading
# ─────────────────────────────────────────────────────────────
# We load the California Housing CSV (20,640 rows × 10 columns).
#
# Key Columns:
#   longitude / latitude     → geographic coordinates of block
#   housing_median_age       → median age of houses in that block
#   total_rooms              → total number of rooms in block
#   total_bedrooms           → total bedrooms (has 207 missing values)
#   population               → number of people in block
#   households               → number of households
#   median_income            → median income in $10,000s
#   ocean_proximity          → categorical distance from ocean
#   median_house_value       → TARGET: what we want to predict ($)

print("\n[1/7] Loading Dataset...")

DATA_PATH = "data/housing.csv"
df = pd.read_csv(DATA_PATH)

print(f"  ✓ Rows × Columns  : {df.shape[0]:,} × {df.shape[1]}")
print(f"  ✓ Target column   : median_house_value")
print(f"  ✓ Columns         : {list(df.columns)}")
print(f"\n  First 5 rows:")
print(df.head().to_string())
print(f"\n  Data Types:")
print(df.dtypes.to_string())


# ─────────────────────────────────────────────────────────────
# SECTION 3: Data Cleaning
# ─────────────────────────────────────────────────────────────
# Real-world data has problems. We address three common ones:
#
#  (a) MISSING VALUES
#      207 rows in total_bedrooms are NaN.
#      Strategy: fill with the median (robust to skewed distributions).
#      Why not mean? Outliers pull the mean, median stays stable.
#
#  (b) CATEGORICAL ENCODING
#      ocean_proximity has text labels (e.g., "INLAND").
#      ML models need numbers → LabelEncoder converts to 0,1,2,...
#
#  (c) OUTLIER CAPPING (IQR Method)
#      Values beyond Q1 - 1.5×IQR or Q3 + 1.5×IQR are extreme.
#      We clip them to the fence boundaries (don't remove rows).

print("\n[2/7] Data Cleaning...")

# (a) Fill missing values
missing_before = df.isnull().sum().sum()
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
print(f"  ✓ Filled {missing_before} missing values in total_bedrooms with median")

# (b) Duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"  ✓ Duplicate rows removed: {before - len(df)}")

# (c) Encode categorical feature
le = LabelEncoder()
df["ocean_proximity_enc"] = le.fit_transform(df["ocean_proximity"])
df = df.drop(columns=["ocean_proximity"])
print(f"  ✓ Encoded ocean_proximity → ocean_proximity_enc")
print(f"    Classes: {list(le.classes_)}")

# (d) Outlier capping via IQR
def cap_outliers(series: pd.Series) -> pd.Series:
    """Clip values to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] fences."""
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    return series.clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    df[col] = cap_outliers(df[col])

print(f"  ✓ Outlier capping applied to {len(numeric_cols)} numeric columns")
print(f"  ✓ Final dataset shape: {df.shape}")
print(f"\n  Summary Statistics (after cleaning):")
print(df.describe().round(2).to_string())


# ─────────────────────────────────────────────────────────────
# SECTION 4: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────────────────
# EDA = understanding the data before building any model.
# Good EDA reveals patterns, anomalies, and useful features.

print("\n[3/7] Exploratory Data Analysis...")

# ── 4a. Correlation Heatmap ──────────────────────────────────
# Pearson correlation: how linearly related two variables are.
# -1 = perfectly negatively correlated
#  0 = no linear relationship
# +1 = perfectly positively correlated
#
# KEY INSIGHT: median_income (r ≈ 0.69) is the strongest predictor!
# This makes sense: wealthier neighborhoods → higher house prices.

fig, ax = plt.subplots(figsize=(12, 9))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))   # hide upper triangle

sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
    linewidths=0.6, linecolor="white",
    cbar_kws={"shrink": 0.75, "label": "Pearson r"},
    annot_kws={"size": 8}, ax=ax,
)
ax.set_title(
    "Feature Correlation Heatmap — California Housing Dataset",
    fontsize=13, fontweight="bold", pad=12,
)
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: images/correlation_heatmap.png")

# Print textual correlation summary
target_corr = corr["median_house_value"].drop("median_house_value")
target_corr = target_corr.sort_values(ascending=False)
print(f"\n  Top correlations with median_house_value (target):")
for feat, val in target_corr.items():
    bar = "█" * int(abs(val) * 20)
    sign = "+" if val >= 0 else "-"
    print(f"    {feat:25s}  {sign}{abs(val):.3f}  {bar}")

# ── 4b. Feature Distribution Plots ───────────────────────────
# Histograms show the "shape" of each feature.
# Normal distribution → bell curve → good for linear models.
# Right-skewed → most values are low but a few are very high
#              → common for income and price data.

cols_to_plot = df.columns.tolist()
n_cols_grid  = 3
n_rows_grid  = (len(cols_to_plot) + n_cols_grid - 1) // n_cols_grid

fig = plt.figure(figsize=(16, 3.5 * n_rows_grid))
fig.suptitle("Feature Distributions (After Cleaning)",
             fontsize=14, fontweight="bold", y=1.01)

palette = plt.cm.tab20.colors
gs = gridspec.GridSpec(n_rows_grid, n_cols_grid, figure=fig,
                       hspace=0.6, wspace=0.35)

for i, col in enumerate(cols_to_plot):
    ax = fig.add_subplot(gs[i // n_cols_grid, i % n_cols_grid])
    ax.hist(df[col], bins=40, color=palette[i % len(palette)],
            edgecolor="white", alpha=0.88)
    ax.axvline(df[col].mean(),   color="crimson", linestyle="--",
               linewidth=1.4, label=f"Mean = {df[col].mean():.2f}")
    ax.axvline(df[col].median(), color="navy",    linestyle=":",
               linewidth=1.4, label=f"Median = {df[col].median():.2f}")
    ax.set_title(col, fontsize=9, fontweight="bold")
    ax.set_xlabel("Value", fontsize=8)
    ax.set_ylabel("Count",  fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper right")

plt.savefig("images/feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: images/feature_distributions.png")


# ─────────────────────────────────────────────────────────────
# SECTION 5: Feature Engineering
# ─────────────────────────────────────────────────────────────
# Raw features are sometimes less informative than derived ones.
# We create 5 new features that capture meaningful relationships:
#
#   rooms_per_household      → spaciousness of each home
#   bedrooms_per_room        → bedroom density (affects pricing)
#   population_per_household → how crowded each household is
#   income_rooms_interaction → wealthy area × large home (premium signal)
#   distance_to_SF           → proximity to San Francisco (economic hub)
#
# After engineering, we fill any residual NaN (can appear from
# division operations) with column medians.

print("\n[4/7] Feature Engineering...")

df["rooms_per_household"]       = df["total_rooms"]    / df["households"].clip(lower=1)
df["bedrooms_per_room"]         = df["total_bedrooms"] / df["total_rooms"].clip(lower=1)
df["population_per_household"]  = df["population"]     / df["households"].clip(lower=1)
df["income_rooms_interaction"]  = df["median_income"]  * df["rooms_per_household"]

# Geographic distance from San Francisco (lat: 37.77, lon: -122.42)
SF_LAT, SF_LON = 37.77, -122.42
df["distance_to_SF"] = np.sqrt(
    (df["latitude"]  - SF_LAT) ** 2 +
    (df["longitude"] - SF_LON) ** 2
)

# Fill any NaN introduced by division or capping operations
df = df.fillna(df.median(numeric_only=True))

new_feats = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
    "income_rooms_interaction",
    "distance_to_SF",
]
print(f"  ✓ Created {len(new_feats)} engineered features:")
for f in new_feats:
    print(f"    • {f}")
print(f"  ✓ New dataset shape : {df.shape}")
print(f"  ✓ Remaining NaN     : {df.isnull().sum().sum()}")


# ─────────────────────────────────────────────────────────────
# SECTION 6: Train-Test Split + Feature Scaling
# ─────────────────────────────────────────────────────────────
# Train-Test Split (80/20):
#   We never evaluate a model on data it trained on — that
#   would give an overly optimistic, misleading score.
#   80% training data + 20% held-out test data is the standard.
#
# StandardScaler:
#   Transforms each feature so mean=0, std=1.
#   Formula: z = (x − μ) / σ
#   Why? Linear Regression treats all features equally by scale.
#   A feature with range [0, 1,000,000] dominates one with [0, 1].
#
# IMPORTANT: We fit the scaler on TRAINING data only, then
# transform both train and test. Fitting on test would "leak"
# information (we'd be cheating — test stats help fit the model).

print("\n[5/7] Train-Test Split & Scaling...")

X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit on train + transform
X_test_sc  = scaler.transform(X_test)         # transform test only

print(f"  ✓ Training samples : {X_train.shape[0]:,} (80%)")
print(f"  ✓ Testing samples  : {X_test.shape[0]:,} (20%)")
print(f"  ✓ Total features   : {X_train.shape[1]}")
print(f"  ✓ Scaling          : StandardScaler applied (no data leakage)")


# ─────────────────────────────────────────────────────────────
# SECTION 7: Model Training
# ─────────────────────────────────────────────────────────────
# MODEL A — LINEAR REGRESSION
#   Finds a weighted combination of features:
#     ŷ = β₀ + β₁x₁ + β₂x₂ + ... + β₁₄x₁₄
#   Minimizes Sum of Squared Residuals (OLS).
#   Assumptions: linearity, no multicollinearity, residuals ~ N(0,σ²)
#   Pros: Fast, interpretable, good baseline.
#   Cons: Underfits complex non-linear data.
#
# MODEL B — RANDOM FOREST REGRESSOR
#   An "ensemble" of 200 decision trees.
#   Each tree is trained on a random bootstrap sample of data,
#   and at each split only considers √n_features at random.
#   Final prediction = average of all 200 tree predictions.
#   Pros: Captures non-linearities, robust, gives feature importance.
#   Cons: Slower, less interpretable (black-box).
#
# 5-Fold Cross-Validation:
#   Splits training data into 5 equal parts. Trains on 4, validates
#   on 1, rotates. Gives a more reliable R² estimate than one split.

print("\n[6/7] Model Training...")

# ── Linear Regression ────────────────────────────────────────
lr = LinearRegression(n_jobs=-1)
lr.fit(X_train_sc, y_train)
y_pred_lr = lr.predict(X_test_sc)

lr_cv = cross_val_score(lr, X_train_sc, y_train, cv=5, scoring="r2", n_jobs=-1)
print(f"  ✓ Linear Regression trained")
print(f"    5-Fold CV R² = {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")

# ── Random Forest ────────────────────────────────────────────
rf = RandomForestRegressor(
    n_estimators=200,          # 200 trees: good accuracy vs speed trade-off
    max_depth=15,              # cap tree depth → prevents overfitting
    min_samples_split=5,       # need ≥ 5 samples to split a node
    min_samples_leaf=2,        # each leaf must have ≥ 2 samples
    max_features="sqrt",       # each tree sees √n_features: reduces tree correlation
    n_jobs=-1,                 # use all CPU cores
    random_state=RANDOM_STATE,
)
rf.fit(X_train_sc, y_train)
y_pred_rf = rf.predict(X_test_sc)

rf_cv = cross_val_score(rf, X_train_sc, y_train, cv=5, scoring="r2", n_jobs=-1)
print(f"  ✓ Random Forest trained (200 trees, max_depth=15)")
print(f"    5-Fold CV R² = {rf_cv.mean():.4f} ± {rf_cv.std():.4f}")


# ─────────────────────────────────────────────────────────────
# SECTION 8: Model Evaluation
# ─────────────────────────────────────────────────────────────
# METRICS EXPLAINED (regression metrics):
#
#   MAE  (Mean Absolute Error):
#     MAE = Σ|yᵢ - ŷᵢ| / n
#     Average absolute difference between true and predicted.
#     Same unit as target → intuitive: "on average, off by $X".
#
#   MSE  (Mean Squared Error):
#     MSE = Σ(yᵢ - ŷᵢ)² / n
#     Squares errors → large errors penalized much more heavily.
#     Sensitive to outliers.
#
#   RMSE (Root Mean Squared Error):
#     RMSE = √MSE
#     Back in the original dollar unit, but more sensitive than MAE.
#
#   R²   (Coefficient of Determination):
#     R² = 1 - SS_res / SS_tot
#     Fraction of variance in target explained by the model.
#     R² = 0.80 → model explains 80% of house price variation.
#     R² = 1.00 → perfect model.  R² = 0 → no better than mean.

print("\n[7/7] Model Evaluation...")

def evaluate(name: str, y_true, y_pred) -> dict:
    """Compute and print MAE, MSE, RMSE, R² for a model."""
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    sep = "─" * 50
    print(f"\n  ┌{sep}┐")
    print(f"  │  {name:<48}│")
    print(f"  ├{sep}┤")
    print(f"  │  MAE  (Mean Absolute Error)   : ${mae:>12,.2f}  │")
    print(f"  │  MSE  (Mean Squared Error)    : ${mse:>12,.2f}  │")
    print(f"  │  RMSE (Root MSE)              : ${rmse:>12,.2f}  │")
    print(f"  │  R²   (R-Squared Score)       : {r2:>13.4f}  │")
    print(f"  └{sep}┘")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

m_lr = evaluate("Linear Regression",       y_test, y_pred_lr)
m_rf = evaluate("Random Forest Regressor", y_test, y_pred_rf)

print(f"\n  ► Random Forest improvement over Linear Regression:")
print(f"    R² gain:              +{m_rf['R2'] - m_lr['R2']:.4f}")
print(f"    RMSE reduction:       -${m_lr['RMSE'] - m_rf['RMSE']:,.2f}")
print(f"    MAE  reduction:       -${m_lr['MAE']  - m_rf['MAE']:,.2f}")


# ─────────────────────────────────────────────────────────────
# SECTION 9: Visualization — Actual vs Predicted
# ─────────────────────────────────────────────────────────────
# Scatter plot of true prices (x-axis) vs model's predictions (y-axis).
# Perfect model → all points fall on the red dashed diagonal (y = x).
# Spread around the diagonal quantifies prediction error.
# Random Forest scatter should cluster tighter → higher R².

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs. Predicted House Prices",
             fontsize=15, fontweight="bold", y=1.01)

plot_cfg = [
    ("Linear Regression",    y_pred_lr, m_lr, "#1565C0"),
    ("Random Forest",        y_pred_rf, m_rf, "#2E7D32"),
]

for ax, (name, y_pred, metrics, color) in zip(axes, plot_cfg):
    ax.scatter(y_test, y_pred, alpha=0.25, s=8,
               color=color, label="Predictions", rasterized=True)

    lo = min(float(y_test.min()), float(y_pred.min()))
    hi = max(float(y_test.max()), float(y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.8, label="Perfect Fit")

    info = (f"R²   = {metrics['R2']:.4f}\n"
            f"RMSE = ${metrics['RMSE']:>10,.0f}\n"
            f"MAE  = ${metrics['MAE']:>10,.0f}")
    ax.text(0.05, 0.93, info, transform=ax.transAxes,
            fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFDE7",
                      alpha=0.9, edgecolor="grey"))

    ax.set_xlabel("Actual Price ($)",    fontsize=11)
    ax.set_ylabel("Predicted Price ($)", fontsize=11)
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, ls="--", alpha=0.3)

plt.tight_layout()
plt.savefig("images/actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ Saved: images/actual_vs_predicted.png")


# ─────────────────────────────────────────────────────────────
# SECTION 10: Feature Importance (Random Forest)
# ─────────────────────────────────────────────────────────────
# Random Forest tracks how much each feature reduces MSE across
# all 200 trees. Higher score = feature contributes more to accuracy.
# This helps answer: "Which variables drive house prices most?"

imp_df = pd.DataFrame({
    "Feature":    X.columns,
    "Importance": rf.feature_importances_,
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
bar_colors = plt.cm.RdYlGn(np.linspace(0.15, 0.9, len(imp_df)))
bars = ax.barh(imp_df["Feature"], imp_df["Importance"],
               color=bar_colors, edgecolor="white", height=0.65)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{w:.4f}", va="center", ha="left", fontsize=9)

ax.set_xlabel("Feature Importance Score", fontsize=11)
ax.set_title("Random Forest — Feature Importance\n"
             "(Higher = Greater Predictive Power)",
             fontsize=13, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", ls="--", alpha=0.4)
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: images/feature_importance.png")


# ─────────────────────────────────────────────────────────────
# SECTION 11: Model Comparison Chart
# ─────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Model Comparison: Linear Regression vs Random Forest",
             fontsize=14, fontweight="bold")

# Left: error metrics side-by-side
err_labels = ["MAE", "RMSE"]
lr_err  = [m_lr["MAE"] / 1000, m_lr["RMSE"] / 1000]  # in $1000s for readability
rf_err  = [m_rf["MAE"] / 1000, m_rf["RMSE"] / 1000]

x  = np.arange(len(err_labels))
bw = 0.35
b1 = ax1.bar(x - bw/2, lr_err, bw, label="Linear Regression", color="#1565C0", alpha=0.85)
b2 = ax1.bar(x + bw/2, rf_err, bw, label="Random Forest",     color="#2E7D32", alpha=0.85)
for bar in list(b1) + list(b2):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f"${bar.get_height():.1f}k", ha="center", va="bottom", fontsize=9)
ax1.set_xticks(x)
ax1.set_xticklabels(err_labels)
ax1.set_ylabel("Error in $1,000s")
ax1.set_title("Error Metrics (Lower is Better)")
ax1.legend()
ax1.grid(axis="y", ls="--", alpha=0.4)

# Right: R² bar chart
r2_vals = [m_lr["R2"], m_rf["R2"]]
mdl_names = ["Linear\nRegression", "Random\nForest"]
bars = ax2.bar(mdl_names, r2_vals, color=["#1565C0", "#2E7D32"],
               alpha=0.85, width=0.45)
for b, v in zip(bars, r2_vals):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
             f"{v:.4f}", ha="center", va="bottom", fontweight="bold")
ax2.set_ylim(0, 1.08)
ax2.set_ylabel("R² Score")
ax2.set_title("R² Score (Higher = More Variance Explained)")
ax2.grid(axis="y", ls="--", alpha=0.4)

plt.tight_layout()
plt.savefig("images/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Saved: images/model_comparison.png")


# ─────────────────────────────────────────────────────────────
# SECTION 12: Save Cleaned Dataset
# ─────────────────────────────────────────────────────────────
df.to_csv("data/california_housing_cleaned.csv", index=False)
print("  ✓ Saved: data/california_housing_cleaned.csv")


# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("   PIPELINE COMPLETE — All outputs saved successfully")
print("=" * 65)
print(f"""
  Results Summary
  ─────────────────────────────────────────────────────────
  Dataset    : California Housing ({len(df):,} samples, {X.shape[1]} features)

  Linear Regression
    R²   = {m_lr['R2']:.4f}
    RMSE = ${m_lr['RMSE']:>10,.2f}
    MAE  = ${m_lr['MAE']:>10,.2f}

  Random Forest Regressor  ← Best Model
    R²   = {m_rf['R2']:.4f}
    RMSE = ${m_rf['RMSE']:>10,.2f}
    MAE  = ${m_rf['MAE']:>10,.2f}

  Saved Visualizations
  ─────────────────────────────────────────────────────────
  📊 images/correlation_heatmap.png
  📊 images/feature_distributions.png
  📊 images/actual_vs_predicted.png
  📊 images/feature_importance.png
  📊 images/model_comparison.png
  📁 data/california_housing_cleaned.csv
""")

# 🏡 House Price Prediction — End-to-End ML Project

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A complete, production-quality **Machine Learning pipeline** for predicting California median house prices. Built as a portfolio project demonstrating end-to-end ML engineering — from raw data to evaluated models with rich visualizations.

---

## 📌 Project Overview

This project implements a supervised regression pipeline on the **California Housing Dataset** (StatLib / Ageron, 1990 US Census). It compares two models:

| Model | R² Score | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.5859 | $72,362 | $50,908 |
| **Random Forest** ✅ | **0.8139** | **$48,506** | **$32,386** |

The Random Forest model explains **~81% of the variance** in house prices with an average error of ~$48,500.

---

## 📂 Project Structure

```
House-Price-Prediction/
│
├── data/
│   ├── housing.csv                      # Raw California Housing dataset
│   └── california_housing_cleaned.csv  # Cleaned + feature-engineered data
│
├── images/
│   ├── correlation_heatmap.png          # Feature correlation matrix
│   ├── feature_distributions.png       # Distribution of each feature
│   ├── actual_vs_predicted.png         # True vs predicted scatter plots
│   ├── feature_importance.png          # Random Forest feature importance
│   └── model_comparison.png            # Side-by-side model metrics
│
├── notebooks/
│   └── (Jupyter notebook — optional exploration)
│
├── src/
│   └── (Modular helper functions — for production extension)
│
├── house_price_prediction.py           # Main pipeline script
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

---

## 📊 Dataset Information

**Source:** Ageron's Hands-On ML repository (originally from StatLib)  
**Original Source:** 1990 US Census, California housing blocks  
**Rows:** 20,640 | **Columns:** 10 (+ 5 engineered)

| Feature | Description |
|---|---|
| `longitude` | Geographic longitude of block |
| `latitude` | Geographic latitude of block |
| `housing_median_age` | Median age of houses in block |
| `total_rooms` | Total rooms in block |
| `total_bedrooms` | Total bedrooms (207 missing → filled with median) |
| `population` | Block population |
| `households` | Number of households |
| `median_income` | Median income ($10,000s) — **strongest predictor (r=0.69)** |
| `ocean_proximity` | Categorical: INLAND, NEAR BAY, NEAR OCEAN, <1H OCEAN, ISLAND |
| `median_house_value` | **TARGET**: Median house value ($) |

**Engineered Features:**
- `rooms_per_household` — spaciousness proxy
- `bedrooms_per_room` — bedroom density
- `population_per_household` — occupancy density
- `income_rooms_interaction` — wealth × space interaction
- `distance_to_SF` — Euclidean distance from San Francisco

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/House-Price-Prediction.git
cd House-Price-Prediction
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the complete ML pipeline
```bash
python house_price_prediction.py
```

This will:
1. Load and clean the dataset
2. Perform EDA and save visualizations to `images/`
3. Engineer new features
4. Train Linear Regression and Random Forest models
5. Evaluate both models and print metrics
6. Save all plots and the cleaned dataset

### Expected output
```
[1/7] Loading Dataset...       ✓ 20,640 rows × 10 columns
[2/7] Data Cleaning...         ✓ Filled 207 NaNs, encoded categories
[3/7] Exploratory Data Analysis... ✓ 2 plots saved
[4/7] Feature Engineering...   ✓ 5 new features created
[5/7] Train-Test Split...      ✓ 16,512 train / 4,128 test
[6/7] Model Training...        ✓ LR + RF trained with 5-fold CV
[7/7] Model Evaluation...      ✓ Metrics printed + 3 plots saved
```

---

## 📈 Results

### Model Comparison

| Metric | Linear Regression | Random Forest |
|---|---|---|
| MAE | $50,908 | **$32,386** |
| MSE | $5.24B | **$2.35B** |
| RMSE | $72,362 | **$48,506** |
| R² Score | 0.5859 | **0.8139** |
| 5-Fold CV R² | 0.6753 ± 0.0074 | **0.8195 ± 0.0024** |

### Key Findings
- **Median income** is the most important feature (r = 0.69 with target)
- Random Forest outperforms Linear Regression by **+0.23 R²** points
- Feature engineering (especially `income_rooms_interaction`) contributed meaningfully
- The model generalizes well: low variance between CV folds (±0.0024)

---

## 🖼️ Visualizations

| Plot | Description |
|---|---|
| `correlation_heatmap.png` | Pearson correlation between all features |
| `feature_distributions.png` | Histogram of every feature with mean/median |
| `actual_vs_predicted.png` | Scatter plot of ground truth vs model predictions |
| `feature_importance.png` | Ranked feature importance from Random Forest |
| `model_comparison.png` | Bar charts comparing MAE, RMSE, R² across models |

---

## 🔮 Future Improvements

- [ ] **Hyperparameter Tuning** — `GridSearchCV` or `RandomizedSearchCV` for RF
- [ ] **Additional Models** — XGBoost, LightGBM, Ridge/Lasso Regression
- [ ] **Log Transformation** — Apply `log1p` to skewed features (income, price)
- [ ] **Geographic Features** — Add distance to nearest city, coastline distance
- [ ] **SHAP Values** — Explainability: per-prediction feature contributions
- [ ] **Pipeline API** — Wrap with `sklearn.pipeline.Pipeline` for production
- [ ] **Web App** — Deploy with Streamlit for interactive predictions
- [ ] **Docker** — Containerize for reproducible deployment

---

## 🧠 ML Concepts Demonstrated

- Supervised Learning (Regression)
- Exploratory Data Analysis (EDA)
- Feature Engineering & Selection
- Missing Value Imputation
- Outlier Detection & Capping (IQR method)
- Label Encoding for Categorical Variables
- Train-Test Split (Data Leakage Prevention)
- Feature Scaling (StandardScaler)
- Cross-Validation (5-Fold)
- Ensemble Learning (Bagging — Random Forest)
- Regression Metrics: MAE, MSE, RMSE, R²
- Feature Importance Interpretation

---

## 📚 References

- [Hands-On Machine Learning with Scikit-Learn (Aurélien Géron)](https://github.com/ageron/handson-ml)
- [Scikit-Learn Documentation](https://scikit-learn.org/stable/)
- [California Housing Dataset — StatLib](https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html)

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built with ❤️ as a CS undergraduate portfolio project targeting Amazon ML Summer School applications.*

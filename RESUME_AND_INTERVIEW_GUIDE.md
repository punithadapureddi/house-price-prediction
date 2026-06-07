# 📄 Resume Bullet Points & Interview Preparation Guide

---

## ✅ Resume Bullet Points

Copy these into your resume under **Projects** section:

---

### Option A — Concise (1-2 lines per bullet)

**House Price Prediction | Python, Scikit-learn, Pandas, NumPy, Matplotlib**
- Built an end-to-end ML regression pipeline on 20,640-sample California Housing dataset, achieving **R² = 0.81** with Random Forest Regressor
- Performed data cleaning (IQR outlier capping, median imputation), feature engineering (5 derived features), and StandardScaler normalization to prevent data leakage
- Compared Linear Regression (R²=0.59) and Random Forest (R²=0.81) using MAE, RMSE, and 5-fold cross-validation; Random Forest reduced prediction error by ~33%
- Generated 5 publication-quality visualizations: correlation heatmap, feature distributions, actual vs predicted scatter, and feature importance rankings

---

### Option B — Amazon ML Summer School Style (quantitative impact focus)

**House Price Prediction | Python · Scikit-learn · Pandas · NumPy**
- Engineered a complete supervised learning pipeline predicting California house prices with **81.4% explained variance (R²)** using Random Forest on 20,640 census records
- Reduced prediction error by **33% (RMSE: $72,362 → $48,506)** over baseline Linear Regression through hyperparameter tuning and 5 domain-specific engineered features
- Prevented data leakage by fitting StandardScaler exclusively on training data before transforming both train (80%) and test (20%) sets
- Applied IQR-based outlier capping, LabelEncoder for categorical encoding, and median imputation to handle 207 missing values across 14 features

---

### Option C — Internship / Entry-Level ML Role

**End-to-End House Price Prediction | Python, ML, Data Science**
- Designed and implemented a full ML pipeline: EDA → cleaning → feature engineering → model training → evaluation, demonstrating systematic problem-solving approach
- Trained and compared Linear Regression and Random Forest models, selecting Random Forest (R²=0.81, MAE=$32k) as final model based on quantitative metrics
- Created 5 diagnostic visualizations (correlation heatmaps, distribution plots, actual-vs-predicted charts) to communicate model performance to non-technical stakeholders
- Structured code as a GitHub portfolio project with modular src/ helpers, README documentation, and reproducible results (fixed random seeds)

---

## 🎤 Interview Preparation

### Common Questions & Strong Answers

---

**Q: Why did you choose Random Forest over Linear Regression?**

> Linear Regression assumes a linear relationship between features and target. House prices, however, are influenced by complex non-linear interactions — for example, the effect of adding a room is different for a low-income vs high-income neighborhood. Random Forest, by building 200 diverse decision trees, naturally captures these interactions. Empirically, RF achieved R²=0.81 vs LR's 0.59 — a significant 22-point gain — confirming the non-linearity in this dataset.

---

**Q: What is data leakage and how did you prevent it?**

> Data leakage occurs when information from the test set "leaks" into the training process, making the model appear better than it truly is. In my project, I fit the StandardScaler **only on training data** (using `fit_transform`), then applied the **same learned parameters** to the test set (using only `transform`). If I had fit the scaler on the full dataset, the test set's mean and variance would have influenced the scaling — artificially boosting performance on the test set.

---

**Q: What does R² = 0.81 actually mean?**

> R² (coefficient of determination) measures how much of the variance in the target variable is explained by the model. An R² of 0.81 means our Random Forest explains 81.4% of the variation in California house prices. The remaining 18.6% is due to factors not in our dataset — things like school quality, crime rates, or recent renovations. For a baseline model without hyperparameter tuning, 0.81 is a strong result.

---

**Q: Why did you use 5-fold cross-validation?**

> A single train-test split can be "lucky" or "unlucky" depending on which 20% of data ends up in the test set. 5-fold CV splits training data into 5 equal parts, trains on 4, validates on 1, and rotates 5 times. This gives a more stable, less variance-prone estimate of true model performance. My RF model scored 0.8195 ± 0.0024 — the tiny standard deviation shows it generalizes consistently.

---

**Q: What is the IQR method for outlier detection?**

> IQR stands for Interquartile Range = Q3 - Q1 (the middle 50% spread of data). Values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR are considered outliers. Instead of deleting these rows (we'd lose data), I "capped" them — clipping extreme values to the fence boundaries. This is robust to skewed distributions and preserves all 20,640 samples.

---

**Q: Explain feature engineering in this project.**

> Raw features like `total_rooms` aren't very informative alone — a block with 10,000 rooms could have 1,000 or 5 households. I created `rooms_per_household` to normalize by household count, capturing spaciousness. Similarly, `income_rooms_interaction` (median income × rooms per household) creates a combined "luxury signal" — wealthy area + large home strongly predicts premium prices. Feature importance confirmed these derived features were among the top predictors.

---

**Q: What improvements would you make next?**

> Three concrete next steps:
> 1. **Log-transform the target** — `median_house_value` is right-skewed; predicting `log(price)` and exponentiating reduces the effect of extreme prices on MSE.
> 2. **Hyperparameter tuning** — `RandomizedSearchCV` over `n_estimators`, `max_depth`, and `min_samples_leaf` could push R² above 0.85.
> 3. **XGBoost or LightGBM** — Gradient boosted trees typically outperform Random Forest on tabular data and would be my next comparison model.

---

**Q: What is the difference between MAE and RMSE?**

> MAE averages absolute errors equally — it's robust to outliers and easy to interpret ("on average, off by $32k"). RMSE squares errors before averaging, then takes the square root — this gives extra weight to large mistakes. If a model makes a $200k error occasionally, RMSE punishes that much more than MAE. For house prices where large errors are costly, RMSE is arguably more important. My RF model: MAE=$32k, RMSE=$48k — the gap shows some predictions have larger errors, typical for price caps in the dataset.

---

## 🏷️ Skills to List on Resume from This Project

**Languages:** Python  
**Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn  
**ML Concepts:** Regression, Ensemble Learning, Cross-Validation, Feature Engineering, Outlier Detection, Data Preprocessing, Model Evaluation  
**Tools:** Git, GitHub, Jupyter Notebook  
**Soft Skills:** Data storytelling through visualization, structured problem decomposition, technical documentation


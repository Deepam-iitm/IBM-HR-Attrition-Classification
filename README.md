# 🧠 IBM HR Analytics — Employee Attrition Prediction
### End-to-End Machine Learning Classification Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-✓-green)
![LightGBM](https://img.shields.io/badge/LightGBM-✓-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Colab](https://img.shields.io/badge/Google%20Colab-Ready-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

Employee attrition costs organizations **33%–200% of an employee's annual salary** in recruitment, onboarding, and lost productivity. This project builds a **production-grade, end-to-end ML pipeline** to predict whether an employee will leave the company — enabling HR teams to intervene proactively with targeted retention strategies.

> **Task**: Binary Classification — Predict `Attrition: Yes / No`
> **Dataset**: IBM HR Analytics Employee Attrition & Performance (1,470 employees, 35 features)
> **Best Model**: Logistic Regression (tuned) — **ROC-AUC: 0.8153 | F1: 0.51 | Recall: 0.49**

---

## 📊 Dataset Description

| Property | Details |
|---|---|
| **Source** | IBM HR Analytics / Kaggle / Watson Analytics |
| **Rows** | 1,470 employees |
| **Features** | 35 columns → 44 after engineering & encoding |
| **Target** | `Attrition` — Yes (left) / No (stayed) |
| **Class Balance** | 83.7% No · 16.3% Yes (**imbalanced**, 5.2:1 ratio) |
| **Missing Values** | None |

### Feature Categories

| Category | Features |
|---|---|
| **Demographics** | Age, Gender, MaritalStatus, Education, EducationField |
| **Job Details** | JobRole, Department, JobLevel, BusinessTravel, OverTime |
| **Compensation** | MonthlyIncome, DailyRate, HourlyRate, PercentSalaryHike, StockOptionLevel |
| **Satisfaction** | JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction, WorkLifeBalance, JobInvolvement |
| **Career History** | TotalWorkingYears, NumCompaniesWorked, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion |
| **Dropped (leakage/constant)** | EmployeeCount, StandardHours, Over18, EmployeeNumber |

---

## 🔬 Pipeline Architecture

```
Raw Data
   │
   ├── 1. EDA (distributions, box plots, heatmaps, significance tests)
   │
   ├── 2. Feature Engineering (9 domain-informed features)
   │
   ├── 3. Preprocessing
   │       ├── Drop zero-variance & leakage columns
   │       ├── Ordinal encoding (BusinessTravel)
   │       ├── One-Hot Encoding (remaining categoricals)
   │       ├── Stratified train / val / test split (65/15/20)
   │       ├── SMOTE oversampling (train set only — no leakage)
   │       └── RobustScaler (fit on train, transform val & test)
   │
   ├── 4. Feature Importance & Selection
   │       ├── Mutual Information (non-linear dependency)
   │       ├── Random Forest Importance (model-based)
   │       ├── Combined Borda rank aggregation
   │       └── VIF — multicollinearity detection
   │
   ├── 5. Model Training — 7 algorithms (Stratified 5-Fold CV)
   │
   ├── 6. Hyperparameter Tuning (RandomizedSearchCV)
   │       ├── XGBoost  (60 iterations)
   │       ├── LightGBM (60 iterations)
   │       ├── Random Forest (40 iterations)
   │       └── Logistic Regression (30 iterations)
   │
   ├── 7. Ensemble Methods
   │       ├── Soft Voting Classifier
   │       └── Stacking Classifier (LR meta-learner)
   │
   ├── 8. Decision Threshold Optimization (F1-optimal on val set)
   │
   ├── 9. Final Evaluation on Held-Out Test Set
   │       ├── ROC-AUC, PR-AUC, F1, Recall, Precision
   │       ├── MCC, Brier Score, Calibration Curve
   │       ├── Learning Curves & Confusion Matrix
   │       └── Per-model optimal threshold evaluation
   │
   └── 10. SHAP Explainability (XAI)
           ├── Beeswarm (global, direction + magnitude)
           ├── Bar (mean absolute SHAP)
           ├── Dependence plot (feature interaction)
           ├── Waterfall (single employee explanation)
           └── Force plot (interactive)
```

---

## ⚙️ Feature Engineering

Raw features rarely tell the full story. 9 domain-informed features were created to capture **latent HR signals** a domain expert would naturally consider:

| Feature | Formula | Signal Captured |
|---|---|---|
| `SatisfactionScore` | Mean of 4 survey scores | Single composite reduces noise from 4 individual scores |
| `PromotionVelocity` | YearsAtCompany / (YearsSincePromotion + 1) | Stagnating employees leave more |
| `LoyaltyIndex` | YearsAtCompany / (TotalWorkingYears + 1) | Low loyalty = higher flight risk |
| `CompanyHopping` | NumCompaniesWorked / (TotalWorkingYears + 1) | Past behavior predicts future behavior |
| `ManagerStability` | YearsWithManager / (YearsAtCompany + 1) | Frequent manager changes → dissatisfaction |
| `IncomePerYearExperience` | MonthlyIncome / (TotalWorkingYears + 1) | Underpaid relative to experience = risk |
| `IsStagnant` | Flag: >3yrs no promotion AND >5yrs at company | Binary career stagnation signal |
| `UnderPaid` | Flag: income below dataset median | Simple but powerful binary signal |
| `RoleTenure` | YearsInCurrentRole + YearsWithCurrManager | Combined stability/stagnation proxy |

> **+1 in all denominators** — prevents division by zero for employees with 0 years experience.

---

## 📌 Feature Selection — Three Complementary Methods

No single importance metric tells the full story. Each method captures a different aspect:

| Method | What It Measures | Strength |
|---|---|---|
| **Mutual Information** | Statistical dependency between feature and target | Captures non-linear relationships that correlation misses |
| **RF Importance** | Mean decrease in impurity across all trees | Captures feature interactions naturally |
| **VIF** | How much a feature is explained by other features | Detects multicollinearity between inputs |

Rankings from MI and RF are aggregated using **Borda count** (mean rank) — a feature must score well on *both* to rank highly, which reduces the effect of each method's individual bias.

**VIF note**: High-VIF features are kept for tree models (naturally immune to multicollinearity) and handled by elastic net regularization in Logistic Regression — making manual removal less critical here.

---

## 🤖 Model Selection Rationale

| Model | Why Included |
|---|---|
| **Logistic Regression** | Linear baseline; strong on small datasets; interpretable; benefits most from regularization tuning |
| **Decision Tree** | Non-linear baseline; shows if simple rules suffice |
| **Random Forest** | Bagging ensemble; robust to outliers; handles interactions well |
| **Gradient Boosting** | Sequential boosting; sklearn's native implementation |
| **XGBoost** | Regularized boosting; industry standard for tabular ML |
| **LightGBM** | Leaf-wise boosting; faster than XGBoost; handles imbalance well |
| **Extra Trees** | Randomized splits; lower variance than RF; fast training |

Primary CV metric: **ROC-AUC** — preferred over accuracy for imbalanced classes.

---

## 🎛️ Hyperparameter Tuning — Key Decisions

**Why RandomizedSearchCV over GridSearchCV?**
GridSearch on 9 parameters would require thousands of fits. RandomizedSearch with 60 iterations samples the space efficiently — studies show it finds near-optimal configurations with ~5% of the compute cost.

### XGBoost Key Parameters

| Parameter | Range | Rationale |
|---|---|---|
| `max_depth` | 3–6 | Shallow trees prevent overfitting on small datasets |
| `learning_rate` | 0.01–0.2 | Lower LR + more trees generalizes better |
| `subsample` | 0.6–1.0 | Row sampling per tree — reduces overfitting like dropout |
| `colsample_bytree` | 0.6–1.0 | Feature sampling — adds diversity, reduces tree correlation |
| `reg_alpha / lambda` | L1 + L2 | Regularization for sparse, correlated feature sets |

### LightGBM Key Parameters

| Parameter | Range | Rationale |
|---|---|---|
| `num_leaves` | 20–70 | Primary complexity control; must stay < 2^max_depth to avoid overfitting |
| `min_child_samples` | 10–30 | Prevents overfitting on small leaf groups |

> **LightGBM vs XGBoost**: LightGBM grows trees **leaf-wise** (best leaf first — faster, often more accurate) vs XGBoost's **level-wise** growth. Leaf-wise can overfit more on small datasets, hence the tighter `num_leaves` constraint.

### Logistic Regression Key Parameters

| Parameter | Range | Rationale |
|---|---|---|
| `C` | 0.001–100 | Inverse regularization strength — smaller = simpler model |
| `penalty` | l1, l2, elasticnet | ElasticNet = feature selection (L1) + weight stability (L2) |
| `l1_ratio` | 0.0–1.0 | Controls the L1/L2 mix in ElasticNet |

> With 44 features (many correlated), ElasticNet performs implicit feature selection while maintaining numerical stability — best of both worlds for this dataset size.

---

## 🏗️ Ensemble Strategy

**Soft Voting** — averages predicted probabilities from all 4 tuned models. Works best when individual models make *different* errors — their mistakes cancel out. Uses `voting='soft'` (probability averaging) rather than `voting='hard'` (majority vote) to leverage confidence levels, not just binary decisions.

**Stacking** — trains a Logistic Regression meta-learner on top of base model predictions. The meta-learner learns *which* base models to trust for which types of employees. A simple LR is used as the final estimator to prevent meta-level overfitting.

---

## 🎯 Decision Threshold Optimization

The default threshold of **0.5 is arbitrary** — never designed for imbalanced classification.

**Business logic**: HR retention programs are cheap relative to replacement costs → we bias toward **higher recall** (catch more at-risk employees, accept some false alarms).

- Thresholds swept from 0.10 → 0.90 on the **validation set**
- F1-maximizing threshold selected
- Applied to the **test set only** — tuning on the test set would be data leakage

---

## 📈 Results

### Model Comparison — Held-Out Test Set (Per-Model Optimal Thresholds)

| Model | Threshold | ROC-AUC | F1 | Recall | Precision |
|---|---|---|---|---|---|
| **Logistic Regression (tuned)** | 0.40 | **0.8153** | **0.5111** | 0.4894 | 0.5349 |
| Soft Voting Ensemble | 0.32 | 0.8064 | 0.4524 | 0.4043 | 0.5135 |
| Stacking Classifier | 0.27 | 0.7913 | 0.4301 | 0.4255 | 0.4348 |
| XGBoost (tuned) | 0.36 | 0.7909 | 0.4337 | 0.3830 | 0.5000 |
| Random Forest (tuned) | 0.43 | 0.7896 | 0.4545 | 0.4255 | 0.4878 |
| LightGBM (tuned) | 0.25 | 0.7694 | 0.4337 | 0.3830 | 0.5000 |

> **Why did Logistic Regression win?** This is a well-known result on this dataset. With only 1,470 rows and largely linear relationships between satisfaction scores, income, overtime and attrition — a well-regularized LR generalizes better than tree ensembles that need more data to avoid overfitting the hyperparameter search. ROC-AUC of 0.815 is competitive with published benchmarks (typical range: 0.78–0.85).

### Best Model — Classification Report

```
                 precision    recall  f1-score   support

  No Attrition       0.91      0.91      0.91       247
     Attrition       0.55      0.55      0.55        47

      accuracy                           0.86       294
     macro avg       0.73      0.73      0.73       294
  weighted avg       0.86      0.86      0.86       294
```

---

## 🧩 SHAP Explainability

SHAP (SHapley Additive exPlanations) — rooted in cooperative game theory — provides **mathematically fair, directional feature attributions** at both global and individual employee level. Unlike standard feature importance, SHAP shows *direction* of impact and works at the individual prediction level.

| Plot | What It Shows |
|---|---|
| **Beeswarm** | Every feature × every sample — direction + magnitude of SHAP impact |
| **Bar** | Mean absolute SHAP — global feature ranking |
| **Dependence** | How one feature's SHAP value shifts across its value range |
| **Waterfall** | Why the model predicted a specific employee's attrition probability |
| **Force** | Interactive version of the waterfall plot |

---

## 💼 Business Insights

### Top Attrition Drivers (SHAP)

1. **OverTime** — Strongest single predictor; employees required to work overtime are far more likely to leave
2. **MonthlyIncome / JobLevel** — Below-median compensation significantly increases attrition risk
3. **TotalWorkingYears / Age** — Younger, early-career employees have higher attrition rates
4. **SatisfactionScore** — Low composite satisfaction is a strong leading indicator
5. **DistanceFromHome** — Long commutes correlate with attrition, especially beyond 15 miles
6. **StockOptionLevel** — Employees with no equity (Level 0) leave at higher rates
7. **YearsAtCompany** — Risk peaks at the 2–3 year mark (critical retention window)

### Risk Tier Segmentation

| Tier | Probability | Recommended HR Action |
|---|---|---|
| 🟢 Low | < 30% | Standard engagement |
| 🟡 Medium | 30–55% | Pulse survey + manager check-in |
| 🟠 High | 55–75% | Compensation review + career path discussion |
| 🔴 Critical | > 75% | Immediate HR intervention |

---

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| **Data** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **ML Models** | scikit-learn, XGBoost, LightGBM |
| **Imbalanced Data** | imbalanced-learn (SMOTE) |
| **Explainability** | SHAP |
| **Statistics** | scipy, statsmodels |
| **Environment** | Google Colab (T4 GPU recommended) |

---

## 🔑 Key Takeaways

- **Class imbalance** (5.2:1) handled with SMOTE applied only to the training set — preventing data leakage into validation/test
- **Threshold optimization** on the validation set improved F1 significantly over the default 0.5 cutoff
- **Logistic Regression outperformed gradient boosting** — model selection should be driven by dataset characteristics, not algorithm popularity
- **Three-method feature selection** (MI + RF + VIF) gives a more reliable importance signal than any single method alone
- **SHAP explainability** transforms black-box predictions into actionable HR decisions
- **ROC-AUC 0.815** is competitive with published benchmarks on this exact dataset (0.78–0.85 range)

---

## 📄 License

This project is licensed under the MIT License.

---

*Dataset: [IBM HR Analytics Employee Attrition & Performance — Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)*

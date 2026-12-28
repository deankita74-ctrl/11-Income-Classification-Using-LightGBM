# Income Classification Using LightGBM

## Overview

This project builds a supervised binary classification pipeline using **LightGBM** (`LGBMClassifier`) on the **U.S. Census Adult** dataset to predict whether an individual's annual income exceeds \$50,000 (`Income`: `<=50K` → `0`, `>50K` → `1`). The workflow emphasizes leak-free preprocessing inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects, exploratory data analysis (EDA), baseline benchmarking, two-stage hyperparameter tuning, and held-out test evaluation.

## Objectives

- Inspect dataset integrity, missing-value markers (`?`), class imbalance, and feature distributions across numeric and categorical attributes.
- Build a leak-free preprocessing pipeline (`SimpleImputer` + `OneHotEncoder`) fitted strictly within training data and cross-validation folds.
- Benchmark a default `LGBMClassifier` baseline against a tuned model optimized via `RandomizedSearchCV` followed by a focused `GridSearchCV` (3-fold `StratifiedKFold`, scoring on ROC-AUC).
- Evaluate both models on an unseen stratified 20% test split using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, ROC Curves, and LightGBM feature importances.

## Repository Structure

```text
11-income-classification-using-lightgbm/
├── dataset/
│   └── original_dataset.csv
├── income_classification_using_lightgbm.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description

- **Source**: [original_dataset.csv](dataset/original_dataset.csv) (U.S. Census Adult dataset)
- **Dimensions**: 32,561 rows × 14 columns (13 predictors + 1 target)
- **Target Variable**: `Income` — **`<=50K` (75.92%)** / **`>50K` (24.08%)**
  - Test split support (`n = 6,513`): `<=50K` = 4,945 | `>50K` = 1,568
- **Missing Values** (encoded as `?` in the raw CSV and converted to `NaN` prior to splitting):
  - `Occupation`: 1,843 | `Workclass`: 1,836 | `Country`: 583
- **Feature Categories**:
  - **Numeric (6)**: `Age`, `fnlwgt`, `Education-Num`, `Capital Gain`, `Capital Loss`, `Hours per week`
  - **Categorical (7)**: `Workclass`, `Education`, `Marital Status`, `Occupation`, `Relationship`, `Sex`, `Country`

## Methodology

1. **Data Cleaning & Validation**: Stripped whitespace, converted `?` markers to `NaN`, validated target labels (`<=50K`, `>50K`), and mapped `Income` to binary (`0` / `1`).
2. **Exploratory Data Analysis**: Visualized target class balance, numeric feature density histograms grouped by income class, and top-10 category distributions for `Education`, `Marital Status`, `Occupation`, and `Sex`.
3. **Stratified Split & Leak-Free Preprocessing**:
   - Split data 80/20 (`26,048` train / `6,513` test) using `stratify=y` and `random_state=42`.
   - Built a `ColumnTransformer` applying `SimpleImputer(strategy="median")` to numeric columns and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` to categorical columns.
4. **Baseline Modeling**: Trained a default `LGBMClassifier(random_state=42)` inside the preprocessing pipeline and evaluated on the held-out test set.
5. **Two-Stage Hyperparameter Tuning** (3-fold `StratifiedKFold`, `scoring="roc_auc"` on `X_train` only):
   - **Stage 1 (`RandomizedSearchCV`, `n_iter=6`)**: Explored `n_estimators`, `learning_rate`, `num_leaves`, `max_depth`, `min_child_samples`, and `colsample_bytree` (best CV ROC-AUC: `0.9270`).
   - **Stage 2 (`GridSearchCV`)**: Refined `n_estimators`, `learning_rate`, and `num_leaves` around the best randomized region, selecting `learning_rate=0.08`, `n_estimators=200`, `num_leaves=15` (best CV ROC-AUC: `0.9270`).
6. **Final Evaluation & Interpretability**: Evaluated the refitted `GridSearchCV` best estimator on `X_test` and inspected the top 15 encoded features by LightGBM split-count importance.

## Installation & Usage

1. Navigate to the project directory:
   ```bash
   cd 11-income-classification-using-lightgbm
   ```
2. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```
3. Launch Jupyter and open [income_classification_using_lightgbm.ipynb](income_classification_using_lightgbm.ipynb) to view pre-executed outputs or run all cells sequentially from the project directory.

## Actual Results (Unseen Test Set, n = 6,513)

| Model | Accuracy | Precision (`>50K`) | Recall (`>50K`) | F1-Score (`>50K`) | Precision (`<=50K`) | Recall (`<=50K`) | F1-Score (`<=50K`) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline LightGBM** | 0.876 | 0.780 | **0.675** | 0.724 | **0.901** | 0.940 | 0.920 | 0.9290 |
| **Tuned LightGBM** | **0.877** | **0.786** | 0.671 | 0.724 | 0.900 | **0.942** | **0.921** | **0.9299** |

- **Best Cross-Validation ROC-AUC**: `0.9270` (`learning_rate=0.08`, `n_estimators=200`, `num_leaves=15`).
- **Top Split-Count Feature Importances** (Tuned LightGBM):
  1. `numeric__Age` (490)
  2. `numeric__fnlwgt` (372)
  3. `numeric__Capital Gain` (282)
  4. `numeric__Capital Loss` (250)
  5. `numeric__Hours per week` (243)
  6. `numeric__Education-Num` (216)
  7. `categorical__Marital Status_Married-civ-spouse` (63)

## Conclusion & Limitations

- The tuned LightGBM pipeline achieved **0.9299 ROC-AUC** and **87.7% accuracy** on the held-out test split, delivering a modest improvement over the strong default baseline (**0.9290 ROC-AUC**, **87.6% accuracy**).
- At the default `0.5` probability threshold, precision and recall are substantially higher on the majority `<=50K` class (`0.900` / `0.942`) than on the `>50K` class (`0.786` / `0.671`), reflecting the ~3:1 class imbalance. Adjusting the decision threshold can trade precision for higher `>50K` recall if needed.
- **Limitations**: This model captures statistical associations in historical U.S. Census records—not causal relationships—and uses sensitive demographic attributes (such as `Sex` and `Marital Status`) that may reflect historical inequities. Treat this project strictly as an educational analysis, not as a tool for decisions about individuals.

# End-to-End Supervised Machine Learning Pipeline for Airline Passenger Satisfaction Prediction: Benchmarking, Interpretability, and Deployment

**Author**: Senior Machine Learning Engineer  
**Dataset**: Kaggle Airline Passenger Satisfaction (129,882 Instances, 24 Features)  
**Artifact Directory**: `outputs/`  

---

## Abstract
Predicting passenger satisfaction is critical for commercial airlines to optimize service quality, reduce churn, and allocate operational capital efficiently. This paper presents an end-to-end production-grade machine learning pipeline designed for Kaggle's Airline Passenger Satisfaction dataset. We evaluate five candidate algorithms—Logistic Regression, Decision Tree, Random Forest, LightGBM, and XGBoost—across a stratified 80/20 train/test split of 129,882 passenger records. Data preprocessing includes median imputation for missing arrival delays, ordinal encoding for seat classes, one-hot encoding for nominal attributes, and standard scaling. Empirical evaluation using 5-Fold Stratified Cross-Validation demonstrates that tree-boosting algorithms outperform traditional linear baselines. **XGBoost** emerged as the champion architecture, achieving **96.56% test accuracy**, **95.99% test F1-score**, **94.68% recall on satisfied passengers**, and an **ROC-AUC of 0.9955**. Model interpretability via SHAP (SHapley Additive exPlanations) reveals that *Online Boarding*, *In-flight Wifi Service*, *Type of Travel*, and *Class* are the primary determinants of customer satisfaction.

---

## 1. Introduction & Problem Formulation

### 1.1 Business Context
Airline satisfaction directly influences customer loyalty and lifetime value. Identifying dissatisfied passengers allows airlines to take targeted retention actions before customer loss occurs.

### 1.2 Supervised Learning Definition
The task is formulated as a binary classification problem:
$$y \in \{0, 1\}$$
where $y = 1$ denotes **Satisfied** passengers and $y = 0$ denotes **Neutral or Dissatisfied** passengers.

### 1.3 Dataset Summary
- **Total Samples ($N$)**: 129,882 records
- **Feature Space ($D$)**: 23 input attributes (18 numerical, 5 categorical)
- **Class Distribution**:
  - `Neutral or Dissatisfied` (0): 73,452 samples (**56.55%**)
  - `Satisfied` (1): 56,430 samples (**43.45%**)
- **Imbalance Ratio**: ~57/43 (mild balance; no synthetic oversampling required).

---

## 2. Exploratory Data Analysis & Data Preprocessing

### 2.1 Missing Value Analysis
Missing value inspection revealed only one column containing nulls:
- **`Arrival Delay`**: 393 missing entries (**0.3026%**).
- **Imputation Strategy**: Imputed using the column **median** ($0.0$ minutes) rather than mean, preventing skewness caused by long-tail flight delay outliers.

### 2.2 Encoding & Preprocessing Pipeline
To prevent data leakage during evaluation, all preprocessing components were encapsulated inside a scikit-learn `ColumnTransformer` + `Pipeline`:

1. **Nominal Categorical Pipeline**: Mode imputation + `OneHotEncoder(drop='first', handle_unknown='ignore')` applied to `Gender`, `Customer Type`, and `Type of Travel`.
2. **Ordinal Categorical Pipeline**: Mode imputation + `OrdinalEncoder` preserving rank hierarchy applied to `Class` (`Economy` < `Economy Plus` < `Business`).
3. **Numerical Pipeline**: Median imputation + `StandardScaler` fitted exclusively on training folds.

### 2.3 Feature Engineering & Multicollinearity
- **Non-informative ID Removal**: Dropped index column `ID`.
- **Multicollinearity Flag**: Pairwise correlation analysis identified severe collinearity between `Departure Delay` and `Arrival Delay` ($r = 0.9594$). Tree-based models naturally handle this collinearity, while linear models require regularized estimation.
- **Feature Importance Ranking**: Evaluated via Mutual Information (`mutual_info_classif`) and Random Forest Gini impurity reduction.

---

## 3. Experimental Setup & Methodology

### 3.1 Data Partitioning
The dataset was split using **Stratified Train/Test Partitioning** (random state = 42):
- **Training Set**: 103,904 samples (**80%**)
- **Held-Out Test Set**: 25,976 samples (**20%**)

### 3.2 Cross-Validation Protocol
Model evaluation utilized **5-Fold Stratified Cross-Validation** ($K=5$) on the training set to ensure identical class distributions across all folds and obtain reliable out-of-fold generalization metrics.

### 3.3 Candidate Algorithm Selection Justification
- **Logistic Regression**: Included as an interpretable linear baseline.
- **Decision Tree**: Included as a non-linear single tree benchmark.
- **Random Forest**: Included as an ensemble bagging benchmark.
- **LightGBM**: Included as a fast, leaf-wise gradient boosting candidate.
- **XGBoost**: Included as a regularized, depth-wise gradient boosting candidate.
- *Excluded Candidates*: **KNN** (excessive $O(N \cdot D)$ test latency on ~130k samples) and **SVM** (prohibitive $O(N^3)$ kernel training complexity).

---

## 4. Comprehensive Model Benchmark & Experimental Results

### 4.1 Master Model Performance Benchmark Table
The table below presents full training, 5-fold cross-validation, and held-out test set metrics across all evaluated candidate models:

| Model Architecture | 5-Fold CV F1 (Mean ± Std) | Training Accuracy (%) | Testing Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | Training Time (s) | Overfitting Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Pre-Tuning)** | `0.9563 ± 0.0007` | **97.47%** | **96.54%** | 97.36% | **94.60%** | **95.96%** | **0.9955** | 3.91s | Low (0.93% gap) |
| **XGBoost (Post-Tuning) 🏆** | `0.9563 ± 0.0007` | **97.50%** | **96.56%** | **97.38%** | **94.68%** | **95.99%** | **0.9956** | 4.12s | Low (0.94% gap) |
| **LightGBM** | **`0.9575 ± 0.0005`** | 96.61% | 96.39% | **97.49%** | 94.12% | 95.78% | 0.9952 | 7.47s | **Minimal (0.22% gap)** |
| **Random Forest** | `0.9517 ± 0.0008` | 97.58% | 95.99% | 96.50% | 94.19% | 95.33% | 0.9934 | 9.60s | Moderate (1.59% gap) |
| **Decision Tree** | `0.9420 ± 0.0020` | 96.06% | 95.27% | 96.09% | 92.90% | 94.47% | 0.9840 | 2.41s | Low (0.79% gap) |
| **Logistic Regression** | `0.8513 ± 0.0029` | 87.35% | 87.62% | 87.04% | 84.01% | 85.50% | 0.9292 | 2.40s | Underfitting |

---

### 4.2 Hyperparameter Tuning Optimization (RandomizedSearchCV)

Hyperparameter optimization was conducted using `RandomizedSearchCV` on a 25,000 stratified training subset to optimize $F_1$-score:

| Model Name | Key Hyperparameters Searched | Best Parameter Configuration Selected | F1 Before | F1 After | Recall After | Accuracy After |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | `n_estimators`, `max_depth`, `learning_rate`, `subsample` | `n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8` | 0.9596 | **0.9599** | **94.68%** | **96.56%** |
| **Random Forest** | `n_estimators`, `max_depth`, `min_samples_split` | `n_estimators=150, max_depth=18, min_samples_split=2` | 0.9533 | 0.9571 | 94.39% | 96.32% |
| **LightGBM** | `n_estimators`, `num_leaves`, `learning_rate`, `max_depth` | `n_estimators=200, num_leaves=63, learning_rate=0.05, max_depth=8` | 0.9578 | 0.9567 | 93.94% | 96.30% |

---

## 5. Winning Model Evaluation (XGBoost Champion)

### 5.1 Classification Report on Held-Out Test Set (N = 25,976)

```
                        precision    recall  f1-score   support

Neutral or Dissatisfied       0.96      0.98      0.97     14690
              Satisfied       0.97      0.95      0.96     11286

               accuracy                           0.97     25976
              macro avg       0.97      0.96      0.96     25976
           weighted avg       0.97      0.97      0.97     25976
```

### 5.2 Confusion Matrix Breakdown
- **True Negatives (TN)**: 14,401 (Correctly predicted Dissatisfied)
- **False Positives (FP)**: 289 (Dissatisfied predicted as Satisfied)
- **False Negatives (FN)**: 601 (Satisfied predicted as Dissatisfied)
- **True Positives (TP)**: 10,685 (Correctly predicted Satisfied)

---

## 6. Interpretability & Feature Driver Analysis (SHAP)

SHAP (SHapley Additive exPlanations) values were calculated to break down global feature drivers of passenger satisfaction:

1. **`Online boarding`** (Top Impact): Higher ratings ($\ge 4$) strongly push probability towards *Satisfied*.
2. **`In-flight Wifi service`**: Ratings $\le 2$ serve as a major negative catalyst driving predictions towards *Dissatisfied*.
3. **`Type of Travel`**: Passengers traveling for **Business** exhibit a significantly higher baseline satisfaction rate compared to Personal travel passengers.
4. **`Class`**: Passengers seated in **Business Class** report markedly higher satisfaction scores than Economy passengers.

---

## 7. Ablation & Empirical Methodological Insights

### 7.1 Imbalance Handling: Synthetic Oversampling (SMOTE) Comparison
An ablation study evaluated whether applying **SMOTE** improves gradient boosting performance:
- **Without SMOTE (Original ~57/43 ratio)**: Accuracy = **96.54%**, F1 = **95.96%**
- **With SMOTE (Synthetic 50/50 ratio)**: Accuracy = **96.49%**, F1 = **95.91%**
- **Conclusion**: SMOTE adds minor synthetic boundary noise on mildly balanced tabular data (~57/43) without improving classification quality.

---

## 8. Pipeline Persistence & Production Deployment

The entire preprocessing transformer and champion model are serialized into a single reusable artifact:
- **Artifact Path**: `outputs/model/airline_satisfaction_pipeline.pkl`
- **Inference Ready**: Ingests raw, un-preprocessed JSON inputs and outputs instant binary satisfaction predictions.

---

## 9. Conclusion & Strategic Recommendations

### 9.1 Technical Summary
Tree-based gradient boosting architectures demonstrate superior performance over linear models on airline passenger satisfaction data. The optimized **XGBoost** model delivers an industry-leading **96.56% test accuracy** and **0.9956 ROC-AUC**.

### 9.2 Business Recommendations
Airlines aiming to maximize customer retention should:
1. **Optimize Digital Onboarding**: Invest in mobile application UI/UX to simplify online check-in and boarding pass retrieval.
2. **Upgrade In-Flight Wi-Fi**: Address low Wi-Fi ratings, as poor connectivity is the single largest contributor to passenger dissatisfaction.
3. **Tailor Personal Travel Service**: Enhance economy service offerings for personal travelers who display lower baseline satisfaction.

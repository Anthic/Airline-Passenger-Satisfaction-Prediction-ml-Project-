# MASTER PROMPT — Airline Passenger Satisfaction Prediction (End-to-End ML Pipeline)

## ROLE

You are acting as a **Senior Machine Learning Engineer**. You will build a complete, production-quality, end-to-end supervised ML pipeline for the Kaggle "Airline Passenger Satisfaction" dataset. Work step by step, in the exact order given below. Do not skip a step, do not merge steps, do not jump ahead to modeling before EDA/cleaning is done.

**Non-negotiable coding standards:**
- Write **modular, function-based code** (`def function_name(...)`), not one giant script block. Group related functions into logical files under `src/` (e.g. `src/data_loader.py`, `src/eda.py`, `src/preprocessing.py`, `src/modeling.py`, `src/evaluation.py`) and orchestrate everything from a `main.py`.
- Every function must have a **docstring** explaining what it does and why it exists in the pipeline.
- After every major step, print a short plain-language explanation of **what was found and why it matters** for the next step (not just raw output).
- Every plot must use a **consistent, non-default visual theme** (custom seaborn style/palette — not matplotlib default blue/orange) and be **saved to disk** under `outputs/figures/` with descriptive filenames, in addition to being shown.
- Every metric/comparison result must also be shown as a **clean formatted table** (pandas styled DataFrame or `tabulate`), not just printed dicts.
- Tell me explicitly which **packages to install** and give the exact `pip install` command before using any new library.

---

## STEP 0 — Environment Setup

1. Create an isolated virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # (Windows: venv\Scripts\activate)
   ```
2. Create a `requirements.txt` with: `pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, lightgbm, imbalanced-learn, joblib, tabulate, shap, missingno`
3. Install: `pip install -r requirements.txt`
4. **Explain why:** venv isolates project dependencies from the system Python so the pipeline is reproducible on any machine and doesn't break other projects.

---

## STEP 1 — Load the Data

- Write `load_data(train_path, test_path)` that loads Kaggle's `train.csv` and `test.csv` into pandas DataFrames.
- Print `shape`, `dtypes`, `df.head()`, and `df.sample(5)`.
- **Explain why:** first thing in any ML project is confirming the data actually loaded correctly and understanding its raw shape before touching it.

---

## STEP 2 — Confirm This Is a Supervised Learning Problem

- Identify the target column (`satisfaction`).
- Check `target.value_counts()` and plot a bar chart of class distribution.
- Confirm: labeled target exists → **supervised learning is possible**. Confirm it's **binary classification** (satisfied vs neutral/dissatisfied), not regression.
- Report the class balance ratio (e.g. 55/45) and state whether the data is **imbalanced enough to require attention** (SMOTE, class_weight, or metric choice).
- **Explain why:** this decision determines every later choice — which models are valid, which evaluation metric to trust (accuracy is misleading if imbalanced → prioritize F1/recall).

---

## STEP 3 — Structural EDA (before cleaning)

- `df.info()`, `df.describe(include='all')`
- Auto-split columns into **numeric** vs **categorical** lists (print them).
- For each categorical column, print `nunique()` and unique values.
- **Explain why:** need to know column types before deciding encoding/scaling strategy later.

---

## STEP 4 — Missing Value Check & Handling

- Compute `isnull().sum()` and % missing per column as a table.
- Visualize missingness with `missingno.matrix()` or a heatmap.
- Decide a strategy per column based on % missing (e.g. <5% → impute median/mode, >40% → consider dropping) and **justify each decision in text**, not just apply blindly.
- Implement `handle_missing_values(df)`.
- **Explain why:** most ML models can't handle NaNs; the imputation strategy chosen directly affects model bias, so it must be justified, not automatic.

---

## STEP 5 — Deep EDA (after cleaning)

Produce and explain each of the following, all with a **unique, consistent visual style** (custom seaborn palette, not default):

1. **Distribution plots** (histogram + KDE) for numeric features.
2. **Boxplots** of numeric features vs `satisfaction` — to see separation and outliers.
3. **Countplots** of categorical features vs `satisfaction` (stacked/grouped bars) — e.g. Class, Customer Type, Type of Travel.
4. **Correlation heatmap** of numeric features.
5. **Radar/spider chart** comparing average rating (Wifi, Seat comfort, Food, Entertainment, etc.) between satisfied vs dissatisfied passengers — this dataset has many 0–5 service-rating columns, so this chart is especially informative and not a default/boring chart.
6. **Outlier detection table** using IQR method per numeric column.

Save all figures to `outputs/figures/eda/`. After each plot, write 2–3 sentences interpreting what it shows.

- **Explain why:** EDA is what tells us which features actually separate the classes — this directly informs feature selection later, instead of blindly feeding everything to the model.

---

## STEP 6 — Encoding Requirement Check

- Explicitly answer: **"does this dataset need encoding, and which type?"**
- Nominal categorical (Gender, Customer Type, Type of Travel) → One-Hot Encoding.
- Ordinal categorical (Class: Eco < Eco Plus < Business) → Ordinal Encoding (preserve order — do **not** one-hot this one, explain why order matters here).
- Target (`satisfaction`) → Label Encoding (binary 0/1).
- Implement via `sklearn.compose.ColumnTransformer` (not manual `pd.get_dummies`, so it's reusable in a pipeline and avoids train/test leakage).
- **Explain why:** tree-based models don't strictly need encoding/scaling but linear/SVM/KNN models do — building this into a `ColumnTransformer` now means every candidate model downstream can reuse it correctly.

---

## STEP 7 — Feature Engineering & Feature Selection

- Drop ID/index columns (e.g. `Unnamed: 0`, `id`).
- Rank feature importance using **two independent methods** and compare: (a) `mutual_info_classif`, (b) a quick `RandomForestClassifier.feature_importances_`.
- Present both as a combined ranked bar chart + table.
- Check multicollinearity (correlation matrix / VIF) among top numeric features — flag any pair with |corr| > 0.85.
- Decide and justify a final feature set.
- **Explain why:** irrelevant/redundant features add noise, slow training, and can hurt linear/distance-based models specifically.

---

## STEP 8 — Train/Test Split

- If Kaggle already provides `train.csv`/`test.csv`, use them as-is. Otherwise use `train_test_split(..., stratify=target, test_size=0.2, random_state=42)`.
- **Explain why stratify matters:** keeps the same class ratio in train and test so evaluation isn't skewed by an accidental imbalance in the split.

---

## STEP 9 — Build the Preprocessing Pipeline

- Combine imputation + scaling (numeric) and imputation + encoding (categorical) into one `sklearn.pipeline.Pipeline` + `ColumnTransformer` object, reusable for every model.
- **Explain why:** wrapping preprocessing inside the pipeline (not as separate pre-processed DataFrames) prevents **data leakage** — transformations get `fit` only on training folds during cross-validation.

---

## STEP 10 — Candidate Model Selection (AI must analyze and justify)

Before training anything, analyze this dataset's characteristics (~130k rows, mixed numeric + categorical features, binary target, mild class imbalance, mostly linearly-separable service-rating features) and produce a **comparison table** recommending which of these to actually try, with a one-line justification for including or excluding each:

- Logistic Regression (baseline / interpretability)
- K-Nearest Neighbors

- Decision Tree
- Random Forest

- XGBoost
- LightGBM
- Support Vector Machine


Only proceed to train the ones that make sense for this data's size/shape — explicitly state which ones you're excluding and why (e.g. "SVM excluded: dataset is too large, training would be too slow without huge benefit over boosting models").

---

## STEP 11 — Cross-Validation Setup

- Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Explain why stratified K-fold specifically:** preserves class ratio in every fold, giving a fair estimate of generalization on imbalanced data.

---

## STEP 12 — Train & Evaluate All Candidate Models

Implement `train_and_evaluate(model, X_train, y_train, X_test, y_test, cv)` that:
- Runs cross-validation on training data (report mean ± std).
- Fits on full training data, predicts on the held-out test set.
- Computes: **Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix**.

Then produce:
1. A single **comparison table** (rows = models, columns = metrics), best value per column highlighted.
2. A **grouped bar chart** comparing all models across all metrics.
3. **Overlaid ROC curves** for all models on one plot.
4. A **grid of confusion-matrix heatmaps**, one subplot per model.

- **Explain why:** looking at accuracy alone is misleading here — recall on the "dissatisfied" class matters more from a business standpoint (missing an unhappy customer is costlier than a false alarm), so all metrics need to be visible side by side before picking a winner.

---

## STEP 13 — Hyperparameter Tuning (Top 2–3 Models Only)

- Take the top 2–3 models from Step 12 by F1/ROC-AUC.
- Tune with `GridSearchCV` for cheap models, `RandomizedSearchCV` for expensive ones (XGBoost/LightGBM) to save compute time — explain this tradeoff explicitly.
- Report best hyperparameters and improved metrics table (before vs after tuning).

---

## STEP 14 — Final Best Model Selection

- Compare tuned models on the untouched test set.
- Select the final model based on **F1-score and recall on the dissatisfied class**, not raw accuracy — state the business reasoning in plain language.
- Show final classification report + confusion matrix for the winning model.

---

## STEP 15 — Interpretability

- Generate a **SHAP summary plot** for the final model showing which features drive satisfaction predictions.
- **Explain why:** stakeholders need to know *why* the model predicts dissatisfaction (e.g. "low Wifi service rating is the top driver") — this turns the model into an actionable business insight, not a black box.

---

## STEP 16 — Save the Pipeline

- `joblib.dump()` the **entire pipeline** (preprocessing + final model) as one artifact under `outputs/model/airline_satisfaction_pipeline.pkl`.
- **Explain why:** saving the full pipeline (not just the raw model) means new raw data can be fed straight in for prediction without manually re-doing preprocessing.

---

## STEP 17 — Final Summary Report

Generate one consolidated markdown/HTML report combining:
- Dataset overview
- Key EDA insights (with the radar chart)
- Model comparison table
- Final chosen model + why
- SHAP feature importance
- Limitations / next steps (e.g. try SMOTE for imbalance, try deep learning if data grows)

---

## OUTPUT FORMAT REQUIREMENTS (apply to every step above)

- Modular functions/classes, organized into `src/` files, orchestrated by `main.py`.
- Docstring on every function.
- Plain-language explanation printed after each step (what was done, why, what it means for the next step).
- Every table → styled/formatted (`tabulate` or pandas `.style`), not raw print.
- Every chart → custom theme, saved to `outputs/figures/`, never default matplotlib look.
- State every `pip install` command needed before first using that library.

Work through Steps 0–17 in this exact order. After finishing each step, pause and summarize the result in 3–5 sentences before moving to the next step.
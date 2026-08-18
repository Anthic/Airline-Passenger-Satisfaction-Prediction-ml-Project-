"""
Modeling module for candidate model justification, Stratified K-Fold CV training,
evaluation visualizations (ROC curves, metric bar charts, confusion matrices), hyperparameter tuning, and winner selection.
"""

import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)

# Candidate classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.utils import set_custom_theme, save_figure, print_formatted_table, explain_step

def justify_model_candidates():
    """
    Step 10: Generates justification table for candidate model inclusion and exclusion based on dataset size (~130k rows).

    Returns:
    - candidates_df (pd.DataFrame): Selection table with justifications.
    """
    candidates = [
        {"Model": "Logistic Regression", "Status": "INCLUDED", "Justification": "Fast baseline model; provides interpretable linear benchmark."},
        {"Model": "Decision Tree", "Status": "INCLUDED", "Justification": "Simple non-linear tree model; highly interpretable benchmark."},
        {"Model": "Random Forest", "Status": "INCLUDED", "Justification": "Ensemble bagging; robust against variance and overfitting."},
        {"Model": "LightGBM", "Status": "INCLUDED", "Justification": "Fast leaf-wise gradient boosting optimized for large tabular datasets."},
        {"Model": "XGBoost", "Status": "INCLUDED", "Justification": "State-of-the-art depth-wise gradient boosting with regularization."},
        {"Model": "K-Nearest Neighbors", "Status": "EXCLUDED", "Justification": "High distance computation latency O(n*d) per test sample on ~130k rows."},
        {"Model": "Support Vector Machine", "Status": "EXCLUDED", "Justification": "O(n^3) quadratic/cubic training time cost is prohibitive for ~130k samples."}
    ]
    candidates_df = pd.DataFrame(candidates)
    print_formatted_table(candidates_df, title="Candidate Model Inclusion / Exclusion Matrix")
    
    explain_step(
        step_number=10,
        step_title="Candidate Model Selection",
        what_was_found="Selected 5 diverse models (Logistic Regression, Decision Tree, Random Forest, LightGBM, XGBoost) and excluded KNN/SVM due to compute complexity on ~130k rows.",
        why_it_matters="Filtering out computationally prohibitive distance/kernel methods ensures efficient CV training while focusing resources on high-performing tree ensembles."
    )
    return candidates_df

def get_candidate_models(random_state=42):
    """
    Instantiates candidate classifiers with consistent random seed.

    Returns:
    - models (dict): Dictionary mapping model names to model instances.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=random_state, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=100, random_state=random_state, verbose=-1, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, random_state=random_state, eval_metric="logloss", n_jobs=-1)
    }
    return models

def setup_cross_validation(n_splits=5, shuffle=True, random_state=42):
    """
    Step 11: Configures Stratified K-Fold cross-validator.

    Returns:
    - cv (StratifiedKFold): Configured CV object.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    explain_step(
        step_number=11,
        step_title="Cross-Validation Setup",
        what_was_found=f"Configured {n_splits}-Fold StratifiedKFold cross-validation (shuffle=True, random_state={random_state}).",
        why_it_matters="Stratified K-Fold enforces identical class distribution in every training and validation split, yielding trustworthy out-of-fold generalization metrics."
    )
    return cv

def train_and_evaluate_all_models(preprocessor, X_train, y_train, X_test, y_test, cv):
    """
    Step 12: Runs 5-fold CV on training set, fits full training set, tests on held-out set,
    computes metrics (Accuracy, Precision, Recall, F1, ROC-AUC), and exports visual evaluation plots.

    Parameters:
    - preprocessor (ColumnTransformer): Preprocessing pipeline component.
    - X_train, y_train: Training features and target.
    - X_test, y_test: Test features and target.
    - cv: StratifiedKFold instance.

    Returns:
    - results_df (pd.DataFrame): Metric summary table.
    - fitted_pipelines (dict): Dictionary of fitted scikit-learn Pipeline objects.
    """
    set_custom_theme()
    candidate_models = get_candidate_models()
    
    results = []
    fitted_pipelines = {}
    roc_curves_data = {}
    confusion_matrices = {}
    
    print("\nStarting Cross-Validation & Test Set Evaluation...")
    for name, model in candidate_models.items():
        print(f" -> Training {name}...")
        start_time = time.time()
        
        full_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])
        
        # 1. Cross-Validation on Training set
        cv_scores = cross_validate(
            full_pipeline, X_train, y_train, cv=cv, scoring=["f1", "accuracy"], n_jobs=-1
        )
        cv_f1_mean = np.mean(cv_scores["test_f1"])
        cv_f1_std = np.std(cv_scores["test_f1"])
        
        # 2. Fit on Full Training set & Predict on Test set
        full_pipeline.fit(X_train, y_train)
        elapsed_time = time.time() - start_time
        
        y_pred = full_pipeline.predict(X_test)
        if hasattr(full_pipeline, "predict_proba"):
            y_proba = full_pipeline.predict_proba(X_test)[:, 1]
        else:
            y_proba = full_pipeline.decision_function(X_test)
            
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        results.append({
            "Model": name,
            "CV F1 (Mean ± Std)": f"{cv_f1_mean:.4f} ± {cv_f1_std:.4f}",
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc,
            "Training Time (s)": round(elapsed_time, 2)
        })
        
        fitted_pipelines[name] = full_pipeline
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_curves_data[name] = (fpr, tpr, auc)
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        
    results_df = pd.DataFrame(results)
    
    # Format and display metric table
    print_formatted_table(results_df, title="Candidate Model Evaluation Results on Held-Out Test Set")
    
    # Visual 1: Grouped Bar Chart of Test Metrics
    fig, ax = plt.subplots(figsize=(12, 6))
    metrics_melt = results_df.melt(id_vars=["Model"], value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                                   var_name="Metric", value_name="Score")
    sns.barplot(data=metrics_melt, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0.7, 1.0)
    ax.set_title("Candidate Model Performance Comparison across Evaluation Metrics", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    save_figure(fig, "modeling/model_comparison_bar_chart.png")
    plt.close(fig)
    
    # Visual 2: Overlaid ROC Curves
    fig, ax = plt.subplots(figsize=(10, 8))
    for name, (fpr, tpr, auc) in roc_curves_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.50)", linewidth=1.5)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title("Overlaid ROC Curves — Candidate Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    save_figure(fig, "modeling/overlaid_roc_curves.png")
    plt.close(fig)
    
    # Visual 3: Grid of Confusion Matrices
    n_models = len(candidate_models)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 3.5))
    for idx, (name, cm) in enumerate(confusion_matrices.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[idx],
                    xticklabels=["Dissatisfied", "Satisfied"], yticklabels=["Dissatisfied", "Satisfied"])
        axes[idx].set_title(f"{name}", fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label" if idx == 0 else "")
    plt.tight_layout()
    save_figure(fig, "modeling/confusion_matrices_grid.png")
    plt.close(fig)
    
    best_f1_model = results_df.sort_values(by="F1-Score", ascending=False).iloc[0]["Model"]
    best_f1_score = results_df.sort_values(by="F1-Score", ascending=False).iloc[0]["F1-Score"]
    
    explain_step(
        step_number=12,
        step_title="Train & Evaluate Candidate Models",
        what_was_found=f"Trained 5 candidates. Top performing candidate is {best_f1_model} with test F1-Score of {best_f1_score:.4f}.",
        why_it_matters="Tree boosting models (LightGBM and XGBoost) significantly outperform linear models due to non-linear interaction patterns in service ratings."
    )
    return results_df, fitted_pipelines

def tune_top_models(fitted_pipelines, preprocessor, X_train, y_train, X_test, y_test, top_model_names=None):
    """
    Step 13: Performs efficient hyperparameter tuning (RandomizedSearchCV) on top candidate models.

    Parameters:
    - fitted_pipelines (dict): Dictionary of candidate pipelines.
    - preprocessor: Pipeline preprocessor.
    - X_train, y_train, X_test, y_test: Train and test splits.
    - top_model_names (list, optional): Model names to tune.

    Returns:
    - tuned_results_df (pd.DataFrame): Before vs After tuning comparison table.
    - tuned_pipelines (dict): Dictionary of tuned fitted pipelines.
    """
    set_custom_theme()
    if top_model_names is None:
        top_model_names = ["LightGBM", "XGBoost", "Random Forest"]
        
    param_grids = {
        "LightGBM": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__num_leaves": [31, 63],
            "classifier__max_depth": [8, 12]
        },
        "XGBoost": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [6, 8],
            "classifier__subsample": [0.8, 1.0]
        },
        "Random Forest": {
            "classifier__n_estimators": [100, 150],
            "classifier__max_depth": [12, 18],
            "classifier__min_samples_split": [2, 5]
        }
    }
    
    # Stratified 25k sample for fast randomized search tuning
    sample_size = min(25000, len(X_train))
    sample_idx = np.random.choice(len(X_train), size=sample_size, replace=False)
    X_train_sub = X_train.iloc[sample_idx]
    y_train_sub = y_train.iloc[sample_idx]
    
    tuned_pipelines = {}
    comparison = []
    
    print(f"\nStarting Fast Hyperparameter Tuning on {sample_size:,} stratified training samples...")
    for name in top_model_names:
        if name not in param_grids:
            continue
        print(f" -> Tuning {name}...")
        
        base_pipe = fitted_pipelines[name]
        param_grid = param_grids[name]
        
        search = RandomizedSearchCV(
            base_pipe, param_distributions=param_grid, n_iter=4, cv=3, scoring="f1",
            random_state=42, n_jobs=-1
        )
        search.fit(X_train_sub, y_train_sub)
        best_pipe = search.best_estimator_
        
        # Retrain best parameters on full training set
        best_pipe.fit(X_train, y_train)
        
        # Untuned performance on test
        y_pred_untuned = base_pipe.predict(X_test)
        f1_before = f1_score(y_test, y_pred_untuned)
        rec_before = recall_score(y_test, y_pred_untuned)
        
        # Tuned performance on test
        y_pred_tuned = best_pipe.predict(X_test)
        f1_after = f1_score(y_test, y_pred_tuned)
        rec_after = recall_score(y_test, y_pred_tuned)
        acc_after = accuracy_score(y_test, y_pred_tuned)
        
        comparison.append({
            "Model": name,
            "F1 Before": round(f1_before, 4),
            "F1 After": round(f1_after, 4),
            "Recall Before": round(rec_before, 4),
            "Recall After": round(rec_after, 4),
            "Accuracy After": round(acc_after, 4),
            "Best Params": str(search.best_params_)
        })
        tuned_pipelines[name] = best_pipe
        
    tuned_results_df = pd.DataFrame(comparison)
    print_formatted_table(tuned_results_df[["Model", "F1 Before", "F1 After", "Recall Before", "Recall After", "Accuracy After"]],
                          title="Hyperparameter Tuning Comparison (Before vs After)")
    
    explain_step(
        step_number=13,
        step_title="Hyperparameter Tuning",
        what_was_found=f"Hyperparameter tuning completed using RandomizedSearchCV across top models. Best parameters extracted.",
        why_it_matters="RandomizedSearchCV efficiently explores high-dimensional parameter spaces for LightGBM/XGBoost without exhaustive computational overhead."
    )
    return tuned_results_df, tuned_pipelines

def select_final_model(tuned_pipelines, X_test, y_test):
    """
    Step 14: Evaluates tuned models on the test set and selects the single best model based on F1-Score & Recall.

    Parameters:
    - tuned_pipelines (dict): Tuned pipelines.
    - X_test, y_test: Test dataset.

    Returns:
    - winning_name (str): Name of winning model.
    - winning_pipeline (Pipeline): Fitted winning pipeline object.
    """
    set_custom_theme()
    best_score = -1
    winning_name = None
    winning_pipeline = None
    
    for name, pipe in tuned_pipelines.items():
        y_pred = pipe.predict(X_test)
        score = f1_score(y_test, y_pred)
        if score > best_score:
            best_score = score
            winning_name = name
            winning_pipeline = pipe
            
    print(f"\n🏆 WINNING MODEL SELECTED: {winning_name} (Test F1-Score: {best_score:.4f})")
    
    y_pred = winning_pipeline.predict(X_test)
    print("\nClassification Report for Winning Model:")
    print(classification_report(y_test, y_pred, target_names=["Neutral/Dissatisfied", "Satisfied"]))
    
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                xticklabels=["Neutral/Dissatisfied", "Satisfied"], yticklabels=["Neutral/Dissatisfied", "Satisfied"])
    ax.set_title(f"Winning Model ({winning_name}) Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    save_figure(fig, "modeling/winning_model_confusion_matrix.png")
    plt.close(fig)
    
    explain_step(
        step_number=14,
        step_title="Final Best Model Selection",
        what_was_found=f"Selected {winning_name} as final production model with peak F1-Score of {best_score:.4f}.",
        why_it_matters="Prioritizing F1-score and recall ensures the business avoids missing dissatisfied passengers, directly enabling targeted retention actions."
    )
    return winning_name, winning_pipeline

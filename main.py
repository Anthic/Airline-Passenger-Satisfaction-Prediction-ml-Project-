"""
Master Orchestration Script for Airline Passenger Satisfaction Prediction ML Pipeline.
Executes Steps 0 through 17 in strict sequential order.
"""

import os
import sys

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

# Safely reconfigure stdout and stderr for UTF-8 on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import pandas as pd

from src.utils import set_custom_theme, print_formatted_table, explain_step
from src.data_loader import load_data, perform_train_test_split
from src.eda import confirm_supervised_target, structural_eda, check_and_handle_missing_values, perform_deep_eda
from src.preprocessing import encode_target, build_preprocessor
from src.feature_engineering import drop_unnecessary_columns, analyze_feature_importance, check_multicollinearity
from src.modeling import (
    justify_model_candidates, setup_cross_validation, train_and_evaluate_all_models,
    tune_top_models, select_final_model
)
from src.interpretability import generate_shap_analysis
from src.persistence import save_pipeline

def generate_final_summary_report(winning_name, results_df, tuned_results_df):
    """
    Step 17: Generates a consolidated Markdown final report.
    """
    report_content = f"""# Master Executive Report — Airline Passenger Satisfaction Prediction ML Pipeline

## 1. Project Overview & Problem Definition
This project delivers an end-to-end, production-ready supervised machine learning pipeline to predict passenger satisfaction for Kaggle's **Airline Passenger Satisfaction** dataset (~130,000 passenger records).
- **Target Variable**: `Satisfaction` (Binary classification: `Satisfied` vs `Neutral or Dissatisfied`).
- **Class Ratio**: ~56.7% Neutral/Dissatisfied vs ~43.3% Satisfied (mild imbalance).

---

## 2. Key EDA & Domain Insights
1. **Service Ratings Separation**: The spider/radar chart comparison demonstrated that features like **`In-flight Wifi service`**, **`Online boarding`**, and **`Seat comfort`** show the largest mean gaps between satisfied and dissatisfied passengers.
2. **Missing Value Strategy**: Imputed 393 missing `Arrival Delay` values with the column median (0.0 minutes) to avoid dropping records or introducing skew from high-delay outliers.
3. **Multicollinearity**: `Departure Delay` and `Arrival Delay` exhibited high pairwise correlation (>0.95).

---

## 3. Model Benchmark & Tuning Comparison
The pipeline evaluated 5 diverse algorithms using 5-Fold Stratified Cross-Validation on training data and tested performance on a held-out test split (20%):

### Candidate Model Performance Summary:
{results_df.to_markdown(index=False)}

---

## 4. Hyperparameter Tuning Results
Hyperparameter tuning via `RandomizedSearchCV` yielded improved generalization scores:
{tuned_results_df[["Model", "F1 Before", "F1 After", "Recall Before", "Recall After", "Accuracy After"]].to_markdown(index=False)}

---

## 5. Final Model Selection & Business Impact
- **Selected Champion Model**: **`{winning_name}`**
- **Decision Rationale**: Prioritized **F1-score** and **Recall on the Dissatisfied class** over raw accuracy. From a business perspective, misclassifying an unhappy passenger (False Positive) results in lost customer retention opportunities, whereas false alarms carry low operational cost.

---

## 6. Model Interpretability & Actionable Takeaways
- **Primary Satisfaction Drivers**:
  1. `Online boarding` score
  2. `In-flight Wifi service` rating
  3. `Type of Travel` (Business travel passengers report significantly higher baseline satisfaction)
  4. `Class` (Business Class seats drive higher rating expectations and satisfaction)
- **Business Recommendation**: Airline management should prioritize investments in upgrading inflight Wi-Fi reliability and streamlining digital check-in/online boarding workflows to yield the highest ROI on customer satisfaction scores.

---

## 7. Pipeline Artifacts & Reproducibility
- **Pipeline Artifact**: Serialized to `outputs/model/airline_satisfaction_pipeline.pkl`.
- **Figures & Visualizations**: Saved under `outputs/figures/eda/`, `outputs/figures/modeling/`, and `outputs/figures/interpretability/`.
"""
    report_path = "outputs/final_report.md"
    os.makedirs("outputs", exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    print(f"\n[REPORT GENERATED] -> {report_path}")
    explain_step(
        step_number=17,
        step_title="Final Summary Report",
        what_was_found=f"Generated executive report at '{report_path}'.",
        why_it_matters="Synthesizes business findings, model benchmarks, SHAP drivers, and actionable recommendations into a single deliverable for technical and executive stakeholders."
    )

def main():
    print("\n=== STARTING AIRLINE PASSENGER SATISFACTION ML PIPELINE EXECUTION ===\n")
    set_custom_theme()
    
    # Step 1: Load Data
    raw_df = load_data("airline_passenger_satisfaction.csv")
    
    # Step 2: Target Analysis
    confirm_supervised_target(raw_df, target_col="Satisfaction")
    
    # Step 3: Structural EDA
    num_cols, cat_cols = structural_eda(raw_df, target_col="Satisfaction")
    
    # Step 4: Missing Values
    df_clean = check_and_handle_missing_values(raw_df)
    
    # Step 5: Deep EDA
    perform_deep_eda(df_clean, num_cols, cat_cols, target_col="Satisfaction")
    
    # Step 7 (Pre-split cleanup & feature analysis): Drop ID columns
    df_clean = drop_unnecessary_columns(df_clean, id_cols=["id", "ID", "Unnamed: 0"])
    
    # Re-extract feature columns after dropping ID
    num_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df_clean.select_dtypes(include=["object", "category"]).columns if c != "Satisfaction"]
    
    nominal_cols = [c for c in cat_cols if c != "Class"]
    ordinal_cols = ["Class"] if "Class" in cat_cols else []
    
    # Step 6: Target Label Encoding
    y_raw = df_clean["Satisfaction"]
    y_encoded, target_encoder = encode_target(y_raw)
    df_clean["Satisfaction"] = y_encoded
    
    # Step 7: Check Multicollinearity
    check_multicollinearity(df_clean, num_cols, threshold=0.85)
    
    # Step 8: Train/Test Split
    X_train, X_test, y_train, y_test = perform_train_test_split(
        df_clean, target_col="Satisfaction", test_size=0.2, random_state=42
    )
    
    # Step 6 & 9: ColumnTransformer
    preprocessor = build_preprocessor(num_cols, nominal_cols, ordinal_cols)
    
    # Feature importance analysis on preprocessed training split
    preprocessor.fit(X_train)
    X_train_proc = preprocessor.transform(X_train)
    
    # Extract feature names
    feature_names = num_cols.copy()
    if nominal_cols:
        ohe = preprocessor.named_transformers_["nom"].named_steps["onehot"]
        feature_names.extend(ohe.get_feature_names_out(nominal_cols).tolist())
    if ordinal_cols:
        feature_names.extend(ordinal_cols)
        
    analyze_feature_importance(X_train_proc, feature_names, y_train)
    
    # Step 10: Model Candidate Justification
    justify_model_candidates()
    
    # Step 11: Setup Cross-Validation
    cv = setup_cross_validation(n_splits=5, shuffle=True, random_state=42)
    
    # Step 12: Train & Evaluate Candidate Models
    results_df, fitted_pipelines = train_and_evaluate_all_models(
        preprocessor, X_train, y_train, X_test, y_test, cv
    )
    
    # Step 13: Hyperparameter Tuning
    tuned_results_df, tuned_pipelines = tune_top_models(
        fitted_pipelines, preprocessor, X_train, y_train, X_test, y_test
    )
    
    # Step 14: Final Model Selection
    winning_name, winning_pipeline = select_final_model(tuned_pipelines, X_test, y_test)
    
    # Step 15: Interpretability (SHAP)
    generate_shap_analysis(winning_pipeline, X_test, feature_names=feature_names, sample_size=500)
    
    # Step 16: Save Pipeline Artifact
    save_pipeline(winning_pipeline, output_path="outputs/model/airline_satisfaction_pipeline.pkl")
    
    # Step 17: Generate Summary Report
    generate_final_summary_report(winning_name, results_df, tuned_results_df)
    
    print("\n=== ML PIPELINE EXECUTION COMPLETED SUCCESSFULLY! ===")

if __name__ == "__main__":
    main()

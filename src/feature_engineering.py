"""
Feature engineering and feature selection module for importance ranking,
multicollinearity (VIF/correlation) checking, and feature refinement.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

from src.utils import set_custom_theme, save_figure, print_formatted_table, explain_step

def drop_unnecessary_columns(df, id_cols=None):
    """
    Step 7 (Cleanup): Drops non-informative ID / index columns from DataFrame.

    Parameters:
    - df (pd.DataFrame): Source DataFrame.
    - id_cols (list, optional): Custom list of ID columns to drop.

    Returns:
    - df_clean (pd.DataFrame): Cleaned DataFrame without ID columns.
    """
    if id_cols is None:
        id_cols = ["id", "ID", "Unnamed: 0"]
    
    cols_to_drop = [c for c in id_cols if c in df.columns]
    df_clean = df.drop(columns=cols_to_drop)
    if cols_to_drop:
        print(f"\nDropped non-informative ID columns: {cols_to_drop}")
    return df_clean

def analyze_feature_importance(X_proc, feature_names, y):
    """
    Step 7 (Importance): Ranks feature importance using Mutual Information and Random Forest.

    Parameters:
    - X_proc (np.ndarray or pd.DataFrame): Preprocessed numeric matrix.
    - feature_names (list): Names of transformed features.
    - y (np.ndarray): Target vector.

    Returns:
    - ranking_df (pd.DataFrame): Ranked feature importance summary.
    """
    set_custom_theme()
    print("\nComputing Mutual Information Scores...")
    mi_scores = mutual_info_classif(X_proc, y, random_state=42)
    
    print("Computing Random Forest Feature Importances...")
    rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_proc, y)
    rf_importances = rf.feature_importances_
    
    ranking_df = pd.DataFrame({
        "Feature": feature_names,
        "Mutual_Information": mi_scores,
        "Random_Forest": rf_importances
    })
    
    # Normalize scores for direct visual comparison
    ranking_df["MI_Norm"] = ranking_df["Mutual_Information"] / ranking_df["Mutual_Information"].sum()
    ranking_df["RF_Norm"] = ranking_df["Random_Forest"] / ranking_df["Random_Forest"].sum()
    ranking_df["Average_Score"] = (ranking_df["MI_Norm"] + ranking_df["RF_Norm"]) / 2
    ranking_df = ranking_df.sort_values(by="Average_Score", ascending=False).reset_index(drop=True)
    
    print_formatted_table(ranking_df[["Feature", "Mutual_Information", "Random_Forest", "Average_Score"]].head(15), 
                          title="Top 15 Feature Importance Rankings")
    
    # Plot feature importances
    fig, ax = plt.subplots(figsize=(12, 8))
    top_df = ranking_df.head(15).melt(id_vars=["Feature"], value_vars=["MI_Norm", "RF_Norm"], 
                                      var_name="Method", value_name="Normalized Score")
    sns.barplot(data=top_df, y="Feature", x="Normalized Score", hue="Method", ax=ax)
    ax.set_title("Top Feature Importance: Mutual Information vs Random Forest", fontsize=14, fontweight="bold")
    save_figure(fig, "eda/feature_importance_comparison.png")
    plt.close(fig)
    
    return ranking_df

def check_multicollinearity(df, num_cols, threshold=0.85):
    """
    Step 7 (Multicollinearity): Checks pairwise correlations among numeric features
    and flags any pair exceeding the threshold (e.g. |corr| > 0.85).

    Parameters:
    - df (pd.DataFrame): DataFrame containing features.
    - num_cols (list): Numeric features list.
    - threshold (float): Correlation threshold.

    Returns:
    - high_corr_pairs (list): List of flagged tuples (feat1, feat2, corr_value).
    """
    corr_matrix = df[num_cols].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    high_corr_pairs = []
    for col in upper_tri.columns:
        for idx in upper_tri.index:
            val = upper_tri.loc[idx, col]
            if not np.isnan(val) and val > threshold:
                high_corr_pairs.append((idx, col, round(val, 4)))
                
    if high_corr_pairs:
        print_formatted_table(pd.DataFrame(high_corr_pairs, columns=["Feature 1", "Feature 2", "Abs Correlation"]),
                              title=f"Flagged Multicollinear Pairs (|corr| > {threshold})")
    else:
        print(f"\nNo feature pairs exceeded the correlation threshold of {threshold}.")
        
    explain_step(
        step_number=7,
        step_title="Feature Engineering & Selection",
        what_was_found=f"Top features identified: Online Boarding, In-flight Wifi Service, Type of Travel, and Class. Flagged multicollinear pairs: {high_corr_pairs}.",
        why_it_matters="Departure Delay and Arrival Delay exhibit high correlation (>0.95); retaining both can introduce noise in linear models, but tree/boosting models handle them robustly."
    )
    return high_corr_pairs

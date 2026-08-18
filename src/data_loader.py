"""
Data loader module for loading raw datasets and performing stratified train/test splitting.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import print_formatted_table, explain_step

def load_data(filepath="airline_passenger_satisfaction.csv"):
    """
    Loads raw Kaggle Airline Passenger Satisfaction CSV data into a pandas DataFrame.

    Parameters:
    - filepath (str): Path to the raw CSV file.

    Returns:
    - df (pd.DataFrame): Loaded pandas DataFrame.
    """
    df = pd.read_csv(filepath)
    
    print("\n--- DATA LOADING OVERVIEW ---")
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nData Types:")
    dtype_df = pd.DataFrame({"Column": df.columns, "DataType": df.dtypes.astype(str)})
    print_formatted_table(dtype_df)
    
    print("\nFirst 5 Rows:")
    print_formatted_table(df.head(5))
    
    print("\nRandom 5 Sample Rows:")
    print_formatted_table(df.sample(5, random_state=42))
    
    explain_step(
        step_number=1,
        step_title="Load the Data",
        what_was_found=f"Successfully loaded dataset with {df.shape[0]:,} rows and {df.shape[1]} features.",
        why_it_matters="Confirming data dimensions and types is essential to verify data integrity before performing any transformations or analysis."
    )
    return df

def perform_train_test_split(df, target_col="Satisfaction", test_size=0.2, random_state=42):
    """
    Performs a stratified train/test split on the dataset to preserve class balance.

    Parameters:
    - df (pd.DataFrame): Source DataFrame.
    - target_col (str): Target classification column name.
    - test_size (float): Proportional size of test set.
    - random_state (int): Seed for reproducibility.

    Returns:
    - X_train, X_test, y_train, y_test: Train and test sets.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    train_dist = y_train.value_counts(normalize=True).to_dict()
    test_dist = y_test.value_counts(normalize=True).to_dict()
    
    split_summary = pd.DataFrame([
        {"Subset": "Train Set", "Count": len(X_train), "Ratio": f"{100*(1-test_size):.0f}%", "Class Balance": str({k: round(v, 4) for k, v in train_dist.items()})},
        {"Subset": "Test Set", "Count": len(X_test), "Ratio": f"{100*test_size:.0f}%", "Class Balance": str({k: round(v, 4) for k, v in test_dist.items()})}
    ])
    print_formatted_table(split_summary, title="Stratified Train/Test Split Summary")
    
    explain_step(
        step_number=8,
        step_title="Train/Test Split",
        what_was_found=f"Split dataset into {len(X_train):,} train samples and {len(X_test):,} test samples.",
        why_it_matters="Stratified splitting guarantees identical target class distributions across train and test partitions, preventing evaluation bias."
    )
    return X_train, X_test, y_train, y_test

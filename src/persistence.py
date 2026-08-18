"""
Pipeline serialization and persistence module using joblib.
"""

import os
import joblib
from src.utils import explain_step

def save_pipeline(pipeline, output_path="outputs/model/airline_satisfaction_pipeline.pkl"):
    """
    Step 16: Serializes and saves the complete end-to-end sklearn Pipeline artifact.

    Parameters:
    - pipeline (Pipeline): Trained scikit-learn Pipeline instance.
    - output_path (str): Filepath destination.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"\n[PIPELINE SAVED] -> {output_path}")
    
    explain_step(
        step_number=16,
        step_title="Save the Pipeline Artifact",
        what_was_found=f"Serialized complete preprocessing + model pipeline to '{output_path}'.",
        why_it_matters="Bundling imputation, encoding, scaling, and classification inside a single pickle file allows production services to ingest raw, un-preprocessed JSON payloads directly without manual feature transformations."
    )

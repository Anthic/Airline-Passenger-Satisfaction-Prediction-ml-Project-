"""
Preprocessing module defining scikit-learn ColumnTransformer and Pipeline objects
to handle imputation, ordinal/nominal encoding, and numerical scaling without data leakage.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from src.utils import explain_step

def encode_target(y):
    """
    Step 6 (Target Encoding): Converts string target labels into binary 0/1 integers.

    Parameters:
    - y (pd.Series): Target series.

    Returns:
    - y_encoded (np.ndarray): Binary encoded array (1 = Satisfied, 0 = Neutral or Dissatisfied).
    - le (LabelEncoder): Fitted LabelEncoder instance.
    """
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"\nTarget Label Encoding Mapping: {mapping}")
    
    return y_encoded, le

def build_preprocessor(num_cols, nominal_cols, ordinal_cols, ordinal_categories=None):
    """
    Step 6 & 9: Builds a unified ColumnTransformer for numeric scaling and categorical encoding.

    Parameters:
    - num_cols (list): Numeric features.
    - nominal_cols (list): Nominal features (Gender, Customer Type, Type of Travel).
    - ordinal_cols (list): Ordinal features (Class).
    - ordinal_categories (list of lists): Explicit hierarchy order for ordinal encoder.

    Returns:
    - preprocessor (ColumnTransformer): Configured transformer ready for pipeline integration.
    """
    if ordinal_categories is None:
        # Match exact string labels present in Class column
        ordinal_categories = [["Economy", "Economy Plus", "Business"]]

    # Numeric Pipeline: Median Imputation + Standard Scaling
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Nominal Pipeline: Mode Imputation + One-Hot Encoding
    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"))
    ])

    # Ordinal Pipeline: Mode Imputation + Ordinal Encoding (Preserves Economy < Economy Plus < Business order)
    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=ordinal_categories, handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if nominal_cols:
        transformers.append(("nom", nominal_pipeline, nominal_cols))
    if ordinal_cols:
        transformers.append(("ord", ordinal_pipeline, ordinal_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    explain_step(
        step_number=6,
        step_title="Encoding Requirement Check & ColumnTransformer Setup",
        what_was_found="Categoricals split into Nominal (Gender, Customer Type, Type of Travel -> OHE) and Ordinal (Class -> OrdinalEncoder preserving Economy < Economy Plus < Business hierarchy).",
        why_it_matters="Using ColumnTransformer prevents data leakage by ensuring imputation statistics and scaling parameters (mean, std) are computed exclusively on training folds."
    )
    
    explain_step(
        step_number=9,
        step_title="Build the Preprocessing Pipeline",
        what_was_found="Combined imputation, scaling, and categorical encoders into a single scikit-learn ColumnTransformer object.",
        why_it_matters="Encapsulating preprocessing inside sklearn Pipeline ensures full cross-validation integrity, preventing test information leakage during model fitting."
    )
    
    return preprocessor

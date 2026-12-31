
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "wdbc.data"

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer_cleaned.csv"
)


# --------------------------------------------------
# 2. Define the column names
# --------------------------------------------------

COLUMN_NAMES = [
    "id",
    "diagnosis",

    # Mean measurements
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",

    # Standard error measurements
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave_points_se",
    "symmetry_se",
    "fractal_dimension_se",

    # Worst measurements
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave_points_worst",
    "symmetry_worst",
    "fractal_dimension_worst",
]


# --------------------------------------------------
# 3. Load the original dataset
# --------------------------------------------------

raw_df = pd.read_csv(RAW_DATA_PATH, header=None)

if raw_df.shape != (569, 32):
    raise ValueError(
        f"Unexpected raw dataset shape: {raw_df.shape}"
    )

raw_df.columns = COLUMN_NAMES


# --------------------------------------------------
# 4. Validate IDs and duplicate records
# --------------------------------------------------

if raw_df["id"].isna().any():
    raise ValueError("Missing IDs found in the dataset.")

duplicate_id_count = int(
    raw_df["id"].duplicated().sum()
)

if duplicate_id_count > 0:
    duplicate_ids = raw_df.loc[
        raw_df["id"].duplicated(keep=False), "id"
    ].unique()

    raise ValueError(
        f"Duplicate IDs found: {duplicate_ids.tolist()}"
    )

duplicate_row_count = int(raw_df.duplicated().sum())

if duplicate_row_count > 0:
    raise ValueError(
        f"Found {duplicate_row_count} completely duplicated rows."
    )


# --------------------------------------------------
# 5. Validate diagnosis labels and class distribution
# --------------------------------------------------

if raw_df["diagnosis"].isna().any():
    raise ValueError("Missing diagnosis labels found.")

expected_diagnoses = {"B", "M"}

actual_diagnoses = set(raw_df["diagnosis"].unique())

if actual_diagnoses != expected_diagnoses:
    raise ValueError(
        f"Unexpected diagnosis labels: {actual_diagnoses}"
    )

class_counts = (
    raw_df["diagnosis"]
    .value_counts()
    .reindex(["B", "M"], fill_value=0)
)

expected_counts = {
    "B": 357,
    "M": 212
}

if class_counts.to_dict() != expected_counts:
    raise ValueError(
        f"Unexpected class distribution: {class_counts.to_dict()}"
    )


# --------------------------------------------------
# 6. Validate missing values
# --------------------------------------------------

missing_counts = raw_df.isna().sum()

total_missing = int(missing_counts.sum())

if total_missing > 0:
    missing_columns = (
        missing_counts[missing_counts > 0].to_dict()
    )

    raise ValueError(
        f"Missing values found: {missing_columns}"
    )


# --------------------------------------------------
# 7. Validate numerical feature types
# --------------------------------------------------

feature_columns = COLUMN_NAMES[2:]

non_numeric_columns = [
    column
    for column in feature_columns
    if not pd.api.types.is_numeric_dtype(raw_df[column])
]

if non_numeric_columns:
    raise ValueError(
        f"Non-numeric feature columns: {non_numeric_columns}"
    )


# --------------------------------------------------
# 8. Validate mean radius and mean area ranges
# --------------------------------------------------

radius_min = raw_df["radius_mean"].min()
radius_max = raw_df["radius_mean"].max()

if not (6.9 <= radius_min <= 7.1):
    raise ValueError("Unexpected minimum mean radius.")

if not (28.0 <= radius_max <= 28.2):
    raise ValueError("Unexpected maximum mean radius.")


area_min = raw_df["area_mean"].min()
area_max = raw_df["area_mean"].max()

if not (143.0 <= area_min <= 144.0):
    raise ValueError("Unexpected minimum mean area.")

if not (2500 <= area_max <= 2502):
    raise ValueError("Unexpected maximum mean area.")


# --------------------------------------------------
# 9. Validate worst measurements against mean
# --------------------------------------------------

measurements = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

violations = {}

for measurement in measurements:
    mean_column = f"{measurement}_mean"
    worst_column = f"{measurement}_worst"

    violation_mask = (
        raw_df[worst_column] < raw_df[mean_column]
    )

    violation_count = int(violation_mask.sum())

    if violation_count > 0:
        violations[measurement] = violation_count

if violations:
    raise ValueError(
        f"Worst measurements are below mean measurements: {violations}"
    )


# --------------------------------------------------
# 10. Remove the ID column
# --------------------------------------------------

prepared_df = raw_df.drop(columns=["id"]).copy()

if "id" in prepared_df.columns:
    raise ValueError("ID column was not removed.")

if prepared_df.shape != (569, 31):
    raise ValueError(
        f"Unexpected prepared dataset shape: {prepared_df.shape}"
    )


# --------------------------------------------------
# 11. Encode the diagnosis target
# --------------------------------------------------

diagnosis_mapping = {
    "B": 0,
    "M": 1
}

prepared_df["diagnosis"] = (
    prepared_df["diagnosis"].map(diagnosis_mapping)
)

if prepared_df["diagnosis"].isna().any():
    raise ValueError(
        "Unexpected or missing diagnosis values after encoding."
    )

expected_labels = {0, 1}

actual_labels = set(prepared_df["diagnosis"].unique())

if actual_labels != expected_labels:
    raise ValueError(
        f"Unexpected encoded diagnosis labels: {actual_labels}"
    )

encoded_counts = (
    prepared_df["diagnosis"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

expected_encoded_counts = {
    0: 357,
    1: 212
}

if encoded_counts.to_dict() != expected_encoded_counts:
    raise ValueError(
        f"Unexpected encoded class distribution: {encoded_counts.to_dict()}"
    )


# --------------------------------------------------
# 12. Final prepared dataset validation
# --------------------------------------------------

expected_columns = COLUMN_NAMES[1:]

if list(prepared_df.columns) != expected_columns:
    raise ValueError(
        "Unexpected prepared dataset columns."
    )

if prepared_df.shape != (569, 31):
    raise ValueError(
        f"Unexpected final dataset shape: {prepared_df.shape}"
    )

if "id" in prepared_df.columns:
    raise ValueError("ID column must not exist in prepared data.")

if prepared_df.isna().any().any():
    raise ValueError(
        "Missing values found in prepared dataset."
    )


# --------------------------------------------------
# 13. Save the prepared dataset
# --------------------------------------------------

prepared_df.to_csv(
    PROCESSED_DATA_PATH,
    index=False
)


# --------------------------------------------------
# 14. Verify the saved dataset
# --------------------------------------------------

saved_df = pd.read_csv(PROCESSED_DATA_PATH)

if saved_df.shape != (569, 31):
    raise ValueError(
        f"Saved dataset has an unexpected shape: {saved_df.shape}"
    )

if list(saved_df.columns) != expected_columns:
    raise ValueError(
        "Saved dataset has unexpected columns."
    )

if saved_df.isna().any().any():
    raise ValueError(
        "Saved dataset contains missing values."
    )

saved_counts = (
    saved_df["diagnosis"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

if saved_counts.to_dict() != expected_encoded_counts:
    raise ValueError(
        "Saved dataset has an unexpected class distribution."
    )


# --------------------------------------------------
# 15. Display final summary
# --------------------------------------------------

print("\nData preparation completed successfully.")

print(f"Raw dataset: {raw_df.shape}")
print(f"Prepared dataset: {saved_df.shape}")

print(f"Unique IDs: {raw_df['id'].nunique()}")
print(f"Duplicate IDs: {duplicate_id_count}")
print(f"Duplicate rows: {duplicate_row_count}")
print(f"Missing values: {total_missing}")

print("\nClass distribution:")

print(f"Benign (0): {saved_counts[0]}")
print(f"Malignant (1): {saved_counts[1]}")

print("\nWorst-versus-mean comparisons:")
print(f"Total comparisons: {len(measurements) * len(raw_df)}")
print(f"Violations: {sum(violations.values())}")

print(
    f"\nSaved to: {PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}"
)

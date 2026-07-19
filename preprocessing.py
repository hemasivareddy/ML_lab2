import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# A8 - Data Imputation
# ---------------------------------------------------------------------------

def separate_column_types(thyroid_data):
    """
    Classify each column of the thyroid dataset into one of three groups:

      - numeric_no_outlier  : numeric columns whose IQR analysis shows
                              no significant outlier count (use mean).
      - numeric_with_outlier: numeric columns that contain outliers
                              (use median).
      - categorical         : non-numeric / binary flag columns
                              (use mode).

    The classification is based on prior outlier analysis (A4).
    Columns with more than a handful of outliers are treated as
    'numeric_with_outlier'.
    """

    # Binary flag columns are categorical (t/f encoded)
    categorical_columns = [
        "on thyroxine",
        "query on thyroxine",
        "on antithyroid medication",
        "sick",
        "pregnant",
        "thyroid surgery",
        "I131 treatment",
        "query hypothyroid",
        "query hyperthyroid",
        "lithium",
        "goitre",
        "tumor",
        "hypopituitary",
        "psych",
        "TSH measured",
        "T3 measured",
        "TT4 measured",
        "T4U measured",
        "FTI measured",
        "TBG measured",
        "sex",
        "referral source",
        "Class"
    ]

    # Numeric columns that showed heavy outliers in A4 (use median)
    numeric_with_outlier = ["TSH", "T3", "TT4", "T4U", "FTI", "TBG"]

    # Numeric columns with no/few outliers (use mean)
    numeric_no_outlier = ["age"]

    return numeric_no_outlier, numeric_with_outlier, categorical_columns


def impute_missing_values(thyroid_data):
    """
    Fill missing values in the thyroid dataset using appropriate
    central tendency measures.

    Strategy (as per A8 guidelines):
      - Mean      for numeric columns that have no outliers.
      - Median    for numeric columns that contain outliers.
      - Mode      for categorical / binary columns.

    Missing values appear as '?' in the raw data; they are first
    converted to NaN before imputation.

    Returns the imputed DataFrame.
    """

    # Work on a fresh copy so the original data is untouched
    data = thyroid_data.copy()

    # Replace the '?' placeholder with proper NaN
    data = data.replace("?", np.nan)

    # Retrieve column groupings
    numeric_no_outlier, numeric_with_outlier, categorical_columns = (
        separate_column_types(data)
    )

    # --- Mean imputation for numeric columns without outliers ---
    for col in numeric_no_outlier:
        if col in data.columns:
            # Convert to numeric first (handles mixed-type columns)
            data[col] = pd.to_numeric(data[col], errors="coerce")
            col_mean = data[col].mean()
            data[col] = data[col].fillna(col_mean)

    # --- Median imputation for numeric columns with outliers ---
    for col in numeric_with_outlier:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            col_median = data[col].median()
            data[col] = data[col].fillna(col_median)

    # --- Mode imputation for categorical columns ---
    for col in categorical_columns:
        if col in data.columns:
            col_mode = data[col].mode()
            # mode() returns a Series; use the first value
            if not col_mode.empty:
                data[col] = data[col].fillna(col_mode[0])

    return data


def summarise_imputation(original_data, imputed_data):
    """
    Print a before/after summary showing how many missing values
    were present in each column before imputation.

    This helps verify that imputation was applied correctly.
    """

    original_clean = original_data.replace("?", np.nan)

    print("\n" + "=" * 70)
    print(f"{'Column':30} {'Before':>10} {'After':>10}")
    print("=" * 70)

    for col in original_clean.columns:
        before = original_clean[col].isnull().sum()
        after = imputed_data[col].isnull().sum()
        print(f"{col:30} {before:>10} {after:>10}")


# ---------------------------------------------------------------------------
# A9 - Data Normalization / Scaling
# ---------------------------------------------------------------------------

def identify_columns_for_normalization(imputed_data):
    """
    Identify numeric columns that require normalization.

    Normalization is needed when features have very different scales
    (e.g., 'age' in tens versus 'TSH' in single digits versus
    'TT4' in hundreds).  Columns that are already binary (0/1) or
    have a narrow, bounded range do not require scaling.

    Returns a list of column names to be normalized.
    """

    # Numeric measurement columns with differing scales
    columns_to_normalize = [
        "age",
        "TSH",
        "T3",
        "TT4",
        "T4U",
        "FTI",
        "TBG"
    ]

    # Keep only columns that actually exist in the dataframe
    existing_columns = [
        col for col in columns_to_normalize
        if col in imputed_data.columns
    ]

    return existing_columns


def normalize_min_max(imputed_data, columns):
    """
    Apply Min-Max normalization to the specified numeric columns.

    Formula:  x_scaled = (x - x_min) / (x_max - x_min)

    This scales every value into the [0, 1] range while preserving
    the relative distribution of the data.

    Returns a new DataFrame with the selected columns normalized.
    """

    normalized_data = imputed_data.copy()

    for col in columns:

        # Convert to float to handle any residual string values
        normalized_data[col] = pd.to_numeric(
            normalized_data[col], errors="coerce"
        )

        col_min = normalized_data[col].min()
        col_max = normalized_data[col].max()

        col_range = col_max - col_min

        # If all values are identical, set normalized column to 0
        if col_range == 0:
            normalized_data[col] = 0.0
        else:
            normalized_data[col] = (
                (normalized_data[col] - col_min) / col_range
            )

    return normalized_data


def normalize_z_score(imputed_data, columns):
    """
    Apply Z-Score (Standardization) to the specified numeric columns.

    Formula:  z = (x - mean) / standard_deviation

    This transforms data so that each column has mean = 0 and
    standard deviation = 1.  Useful when the data follows a
    roughly Gaussian distribution.

    Returns a new DataFrame with the selected columns standardized.
    """

    standardized_data = imputed_data.copy()

    for col in columns:

        standardized_data[col] = pd.to_numeric(
            standardized_data[col], errors="coerce"
        )

        col_mean = standardized_data[col].mean()
        col_std = standardized_data[col].std()

        # If standard deviation is 0, all values are the same;
        # leave as 0 to avoid division by zero.
        if col_std == 0:
            standardized_data[col] = 0.0
        else:
            standardized_data[col] = (
                (standardized_data[col] - col_mean) / col_std
            )

    return standardized_data


def print_normalization_summary(original, min_max_df, z_score_df, columns):
    """
    Print a side-by-side comparison of the original values,
    Min-Max scaled values, and Z-Score standardized values for
    the first 5 rows of each normalized column.

    This provides a quick sanity check on the scaling results.
    """

    print("\n" + "=" * 70)
    print("Normalization Summary (first 5 rows per column)")
    print("=" * 70)

    for col in columns:

        print(f"\n--- {col} ---")
        print(f"{'Row':>5} {'Original':>15} {'Min-Max':>15} {'Z-Score':>15}")
        print("-" * 55)

        for idx in range(min(5, len(original))):
            orig_val = pd.to_numeric(original[col], errors="coerce").iloc[idx]
            mm_val = min_max_df[col].iloc[idx]
            zs_val = z_score_df[col].iloc[idx]
            print(f"{idx+1:>5} {orig_val:>15.4f} {mm_val:>15.4f} {zs_val:>15.4f}")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# O1 — Square matrices from purchase data
# ---------------------------------------------------------------------------

def create_square_matrices(feature_matrix, output_vector):
    """
    Carve two non-overlapping 3x3 square sub-matrices from the
    full 10x3 purchase feature matrix.

    Square Matrix 1 : rows 0–2  (first 3 customers)
    Square Matrix 2 : rows 7–9  (last 3 customers)

    A 3x3 matrix is required so that numpy.linalg.inv() can be
    applied (regular inverse requires a square matrix).

    Returns
    -------
    X_sq1, y_sq1 : first  square matrix and its output vector
    X_sq2, y_sq2 : second square matrix and its output vector
    """

    # First square block — rows 0, 1, 2
    X_sq1 = feature_matrix[:3, :]
    y_sq1 = output_vector[:3]

    # Second square block — rows 7, 8, 9
    X_sq2 = feature_matrix[7:, :]
    y_sq2 = output_vector[7:]

    return X_sq1, y_sq1, X_sq2, y_sq2


def calculate_rank_square(square_matrix):
    """
    Calculate the rank of a square feature matrix using numpy.
    """
    return np.linalg.matrix_rank(square_matrix)


def calculate_costs_square_exact(square_matrix, output_vector):
    """
    Solve for product costs using the exact matrix inverse.

    For a square full-rank matrix A, the exact solution is:
        c = A⁻¹ · y

    This is only possible when the matrix is square and invertible
    (i.e., determinant ≠ 0).  Falls back to pseudo-inverse if the
    matrix is singular.

    Returns the cost vector and the method used ('exact' or 'pinv').
    """

    determinant = np.linalg.det(square_matrix)

    if abs(determinant) > 1e-10:
        # Matrix is invertible — use exact inverse
        inverse = np.linalg.inv(square_matrix)
        costs = inverse @ output_vector.reshape(-1, 1)
        method_used = "exact inverse (det != 0)"
    else:
        # Singular matrix — fall back to pseudo-inverse
        costs = np.linalg.pinv(square_matrix) @ output_vector.reshape(-1, 1)
        method_used = "pseudo-inverse (singular matrix)"

    return costs, method_used


def classify_square_customers(square_matrix, output_vector):
    """
    Apply RICH/POOR labelling and train a Logistic Regression
    classifier on a 3-row square subset of the purchase data.

    Because only 3 samples exist, the entire set is used for
    training (no test split possible with meaningful results).

    Returns the classifier, training labels, and predicted labels.
    """

    # Assign RICH/POOR labels
    labels = np.array([1 if payment > 200 else 0
                       for payment in output_vector])

    unique_classes = np.unique(labels)

    # Cannot train a classifier on a single class (all RICH or all POOR).
    # In this case, the prediction is trivially the single class present.
    if len(unique_classes) == 1:
        predictions = labels.copy()
        return None, labels, predictions

    # With 3 samples, use all for training (too small to split)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(square_matrix, labels)

    predictions = classifier.predict(square_matrix)

    return classifier, labels, predictions


def compare_cost_vectors(costs_full, costs_sq1, costs_sq2):
    """
    Compare product cost vectors from the full matrix vs. the two
    square sub-matrices.

    Returns a dictionary with absolute differences for each product.
    """

    products = ["Candy", "Mango", "Milk"]

    comparison = {}

    for idx, product in enumerate(products):
        comparison[product] = {
            "full_matrix"   : float(costs_full[idx]),
            "square_matrix1": float(costs_sq1[idx]),
            "square_matrix2": float(costs_sq2[idx]),
            "diff_sq1_full" : abs(float(costs_sq1[idx]) - float(costs_full[idx])),
            "diff_sq2_full" : abs(float(costs_sq2[idx]) - float(costs_full[idx]))
        }

    return comparison


# ---------------------------------------------------------------------------
# O2 — Random sampling for similarity experiments (A4–A6 repeated)
# ---------------------------------------------------------------------------

def random_sample_thyroid(thyroid_data, sample_size=20, random_seed=42):
    """
    Draw a random sample of `sample_size` rows from different
    regions of the thyroid dataset.

    A fixed random_seed ensures reproducibility.

    Returns the sampled DataFrame with its original index reset.
    """

    sampled = thyroid_data.sample(
        n=sample_size,
        random_state=random_seed
    ).reset_index(drop=True)

    return sampled


def explore_sampled_data(sampled_data):
    """
    Perform data exploration on the randomly sampled thyroid subset.

    Returns a summary dictionary containing:
      - shape
      - missing value counts per column
      - numeric statistics (mean, std, min, max) for numeric cols
      - unique value counts for categorical cols
    """

    summary = {
        "shape"        : sampled_data.shape,
        "missing"      : sampled_data.isnull().sum().to_dict(),
        "numeric_stats": {},
        "categorical"  : {}
    }

    numeric_columns = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]

    for col in numeric_columns:
        if col in sampled_data.columns:
            numeric_col = pd.to_numeric(
                sampled_data[col].replace("?", np.nan),
                errors="coerce"
            )
            summary["numeric_stats"][col] = {
                "mean": numeric_col.mean(),
                "std" : numeric_col.std(),
                "min" : numeric_col.min(),
                "max" : numeric_col.max()
            }

    categorical_columns = sampled_data.select_dtypes(include="object").columns
    for col in categorical_columns:
        summary["categorical"][col] = sampled_data[col].value_counts().to_dict()

    return summary


def compute_binary_similarity_sampled(sampled_data):
    """
    Compute Jaccard Coefficient and Simple Matching Coefficient
    between the first two rows of the random sample.

    Uses the same 20 binary columns as A5.

    Returns jc, smc, f11, f10, f01, f00.
    """

    binary_columns = [
        "on thyroxine", "query on thyroxine", "on antithyroid medication",
        "sick", "pregnant", "thyroid surgery", "I131 treatment",
        "query hypothyroid", "query hyperthyroid", "lithium",
        "goitre", "tumor", "hypopituitary", "psych",
        "TSH measured", "T3 measured", "TT4 measured",
        "T4U measured", "FTI measured", "TBG measured"
    ]

    # Keep only columns that exist in the sample
    available = [c for c in binary_columns if c in sampled_data.columns]

    pd.set_option("future.no_silent_downcasting", True)

    binary_data = (
        sampled_data[available]
        .replace({"t": 1, "f": 0})
        .astype(int)
    )

    vector1 = binary_data.iloc[0].to_numpy()
    vector2 = binary_data.iloc[1].to_numpy()

    # Count the four frequency combinations
    f11 = int(np.sum((vector1 == 1) & (vector2 == 1)))
    f10 = int(np.sum((vector1 == 1) & (vector2 == 0)))
    f01 = int(np.sum((vector1 == 0) & (vector2 == 1)))
    f00 = int(np.sum((vector1 == 0) & (vector2 == 0)))

    denominator_jc = f11 + f10 + f01
    jc = f11 / denominator_jc if denominator_jc > 0 else 0.0

    total = f11 + f10 + f01 + f00
    smc = (f11 + f00) / total if total > 0 else 0.0

    return jc, smc, f11, f10, f01, f00


def compute_cosine_similarity_sampled(sampled_data):
    """
    Compute Cosine Similarity between the first two fully encoded
    rows of the random sample.

    All attributes are used, mirroring the approach in A6.

    Returns cosine, dot product, and both vector magnitudes.
    """

    from sklearn.preprocessing import LabelEncoder

    data = sampled_data.copy()

    pd.set_option("future.no_silent_downcasting", True)

    data = data.replace({"t": 1, "f": 0, "M": 1, "F": 0, "?": np.nan})

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    encoder = LabelEncoder()
    for col in data.columns:
        if data[col].dtype == object:
            data[col] = encoder.fit_transform(data[col].astype(str))

    data = data.fillna(data.median(numeric_only=True))

    vector1 = data.iloc[0].to_numpy(dtype=float)
    vector2 = data.iloc[1].to_numpy(dtype=float)

    dot_product = np.dot(vector1, vector2)
    mag1 = np.linalg.norm(vector1)
    mag2 = np.linalg.norm(vector2)

    cosine = dot_product / (mag1 * mag2) if (mag1 * mag2) > 0 else 0.0

    return cosine, dot_product, mag1, mag2


# ---------------------------------------------------------------------------
# O3 — Marketing Campaign dataset (A4–A6 equivalent)
# ---------------------------------------------------------------------------

def load_marketing_data(file_path):
    """
    Load the marketing_campaign worksheet from the Excel file.

    Returns the raw DataFrame.
    """

    data = pd.read_excel(
        file_path,
        sheet_name="marketing_campaign"
    )

    return data


def explore_marketing_attributes(marketing_data):
    """
    Study each attribute in the marketing dataset and identify:
      - Data type (nominal, ordinal, numeric, binary)
      - Encoding scheme to employ
      - Missing values

    Returns a classification dictionary describing each attribute.
    """

    attribute_info = {}

    for col in marketing_data.columns:

        col_data = marketing_data[col]
        dtype    = col_data.dtype
        unique   = col_data.nunique()
        missing  = col_data.isnull().sum()

        if dtype == object:
            # String column — nominal or date
            if col == "Dt_Customer":
                category   = "date"
                encoding   = "Parse as datetime, extract year/month/day"
            elif unique <= 6:
                category   = "nominal"
                encoding   = "One-Hot Encoding (few categories)"
            else:
                category   = "nominal"
                encoding   = "One-Hot Encoding"
        elif set(col_data.dropna().unique()).issubset({0, 1}):
            category   = "binary"
            encoding   = "Already 0/1 — no encoding needed"
        elif unique == 1:
            category   = "constant"
            encoding   = "Drop — no information"
        else:
            category   = "numeric (continuous)"
            encoding   = "Normalize/Standardize for ML models"

        attribute_info[col] = {
            "dtype"   : str(dtype),
            "category": category,
            "encoding": encoding,
            "missing" : int(missing),
            "unique"  : int(unique)
        }

    return attribute_info


def study_marketing_numeric_range(marketing_data):
    """
    Calculate min, max, and range for continuous numeric columns
    in the marketing dataset.

    Returns a dictionary of {column: {min, max, range}}.
    """

    numeric_columns = [
        "Year_Birth", "Income", "Kidhome", "Teenhome", "Recency",
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
        "MntSweetProducts", "MntGoldProds", "NumDealsPurchases",
        "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
        "NumWebVisitsMonth"
    ]

    ranges = {}

    for col in numeric_columns:
        if col in marketing_data.columns:
            col_data = pd.to_numeric(marketing_data[col], errors="coerce")
            ranges[col] = {
                "min"  : col_data.min(),
                "max"  : col_data.max(),
                "range": col_data.max() - col_data.min()
            }

    return ranges


def study_marketing_missing_values(marketing_data):
    """
    Identify and report missing values in the marketing dataset.

    Returns a dictionary of column → missing count.
    """

    missing = marketing_data.isnull().sum()
    return missing[missing > 0].to_dict()


def study_marketing_outliers(marketing_data):
    """
    Detect outliers in numeric marketing columns using the IQR method.

    Returns a dictionary with outlier count and bounds for each column.
    """

    numeric_columns = [
        "Income", "MntWines", "MntFruits", "MntMeatProducts",
        "MntFishProducts", "MntSweetProducts", "MntGoldProds"
    ]

    outlier_info = {}

    for col in numeric_columns:
        if col in marketing_data.columns:
            col_data = pd.to_numeric(
                marketing_data[col], errors="coerce"
            ).dropna()

            Q1  = col_data.quantile(0.25)
            Q3  = col_data.quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outlier_count = int(
                ((col_data < lower) | (col_data > upper)).sum()
            )

            outlier_info[col] = {
                "Q1"           : Q1,
                "Q3"           : Q3,
                "IQR"          : IQR,
                "lower_bound"  : lower,
                "upper_bound"  : upper,
                "outlier_count": outlier_count
            }

    return outlier_info


def calculate_marketing_statistics(marketing_data):
    """
    Calculate mean and variance for continuous numeric columns
    in the marketing dataset.

    Returns a dictionary of {column: {mean, variance, std}}.
    """

    numeric_columns = [
        "Year_Birth", "Income", "Recency",
        "MntWines", "MntFruits", "MntMeatProducts",
        "MntFishProducts", "MntSweetProducts", "MntGoldProds",
        "NumWebPurchases", "NumStorePurchases", "NumCatalogPurchases"
    ]

    stats = {}

    for col in numeric_columns:
        if col in marketing_data.columns:
            col_data = pd.to_numeric(
                marketing_data[col], errors="coerce"
            )
            stats[col] = {
                "mean"    : col_data.mean(),
                "variance": col_data.var(),
                "std"     : col_data.std()
            }

    return stats


def compute_marketing_binary_similarity(marketing_data):
    """
    Calculate Jaccard Coefficient and Simple Matching Coefficient
    between the first two customer records in the marketing dataset.

    Only binary columns are used:
      AcceptedCmp1-5, Complain, Response.

    Returns jc, smc, f11, f10, f01, f00.
    """

    binary_columns = [
        "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5",
        "AcceptedCmp1", "AcceptedCmp2", "Complain", "Response"
    ]

    binary_data = marketing_data[binary_columns].astype(int)

    vector1 = binary_data.iloc[0].to_numpy()
    vector2 = binary_data.iloc[1].to_numpy()

    f11 = int(np.sum((vector1 == 1) & (vector2 == 1)))
    f10 = int(np.sum((vector1 == 1) & (vector2 == 0)))
    f01 = int(np.sum((vector1 == 0) & (vector2 == 1)))
    f00 = int(np.sum((vector1 == 0) & (vector2 == 0)))

    denominator_jc = f11 + f10 + f01
    jc  = f11 / denominator_jc if denominator_jc > 0 else 0.0

    total = f11 + f10 + f01 + f00
    smc = (f11 + f00) / total if total > 0 else 0.0

    return jc, smc, f11, f10, f01, f00


def compute_marketing_cosine_similarity(marketing_data):
    """
    Compute Cosine Similarity between the first two complete customer
    vectors in the marketing dataset.

    Preprocessing steps:
      - Parse Dt_Customer into days since reference date
      - Label-encode Education and Marital_Status
      - Fill the 24 missing Income values with median
      - Scale is ignored (cosine is magnitude-invariant)

    Returns cosine, dot product, and magnitudes of both vectors.
    """

    from sklearn.preprocessing import LabelEncoder

    data = marketing_data.copy()

    # Convert customer join date to a numeric day count
    data["Dt_Customer"] = pd.to_datetime(
        data["Dt_Customer"], dayfirst=True, errors="coerce"
    )
    reference_date = data["Dt_Customer"].min()
    data["Days_Customer"] = (
        data["Dt_Customer"] - reference_date
    ).dt.days
    data = data.drop(columns=["Dt_Customer"])

    # Fill missing Income with median before encoding
    data["Income"] = data["Income"].fillna(data["Income"].median())

    # Label-encode string columns
    encoder = LabelEncoder()
    for col in data.select_dtypes(include="object").columns:
        data[col] = encoder.fit_transform(data[col].astype(str))

    # Build full numeric vectors for the first two customers
    vector1 = data.iloc[0].to_numpy(dtype=float)
    vector2 = data.iloc[1].to_numpy(dtype=float)

    dot_product = np.dot(vector1, vector2)
    mag1 = np.linalg.norm(vector1)
    mag2 = np.linalg.norm(vector2)

    cosine = dot_product / (mag1 * mag2) if (mag1 * mag2) > 0 else 0.0

    return cosine, dot_product, mag1, mag2

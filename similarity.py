import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Suppress pandas FutureWarning about downcasting in replace()
pd.set_option("future.no_silent_downcasting", True)

def load_binary_vectors(thyroid_data):

    binary_columns = [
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
        "TBG measured"
    ]

    binary_data = (
        thyroid_data[binary_columns]
        .replace({"t": 1, "f": 0})
        .astype(int)
    )

    vector1 = binary_data.iloc[0].to_numpy()

    vector2 = binary_data.iloc[1].to_numpy()

    return vector1, vector2
def calculate_jaccard(vector1, vector2):

    f11 = 0
    f10 = 0
    f01 = 0

    for i in range(len(vector1)):

        if vector1[i] == 1 and vector2[i] == 1:
            f11 += 1

        elif vector1[i] == 1 and vector2[i] == 0:
            f10 += 1

        elif vector1[i] == 0 and vector2[i] == 1:
            f01 += 1

    jaccard = f11 / (f11 + f10 + f01)

    return jaccard
def calculate_smc(vector1, vector2):

    f11 = 0
    f10 = 0
    f01 = 0
    f00 = 0

    for i in range(len(vector1)):

        if vector1[i] == 1 and vector2[i] == 1:
            f11 += 1

        elif vector1[i] == 1 and vector2[i] == 0:
            f10 += 1

        elif vector1[i] == 0 and vector2[i] == 1:
            f01 += 1

        else:
            f00 += 1

    smc = (f11 + f00) / (f11 + f10 + f01 + f00)

    return smc
def compare_similarity(jaccard, smc):

    if smc > jaccard:

        observation = (
            "SMC is higher because it counts both matching "
            "presence (1,1) and matching absence (0,0). "
            "Jaccard ignores matching absences."
        )

    elif smc < jaccard:

        observation = (
            "Jaccard is higher because matching presences "
            "dominate the comparison."
        )

    else:

        observation = (
            "Both similarity measures are equal."
        )

    return observation


def prepare_complete_vectors(thyroid_data):

    data = thyroid_data.copy()

    data = data.replace({
        "t": 1,
        "f": 0,
        "M": 1,
        "F": 0,
        "?": np.nan
    })

    for column in data.columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    label_encoder = LabelEncoder()

    for column in data.columns:

        if data[column].dtype == object:

            data[column] = label_encoder.fit_transform(
                data[column].astype(str)
            )

    data = data.fillna(data.median(numeric_only=True))

    vector1 = data.iloc[0].to_numpy(dtype=float)

    vector2 = data.iloc[1].to_numpy(dtype=float)

    return vector1, vector2


def calculate_cosine_similarity(vector1, vector2):
    """
    Calculate the cosine similarity between two complete feature vectors.

    Cosine similarity = dot(v1, v2) / (||v1|| * ||v2||)

    Returns the similarity score along with intermediate values
    (dot product and both magnitudes) for transparency.
    """

    # Compute the dot product of the two vectors
    dot_product = np.dot(vector1, vector2)

    # Compute the L2 norm (magnitude) of each vector
    magnitude_vector1 = np.linalg.norm(vector1)
    magnitude_vector2 = np.linalg.norm(vector2)

    # Avoid division by zero if either vector is all zeros
    if magnitude_vector1 == 0 or magnitude_vector2 == 0:
        cosine = 0.0
    else:
        cosine = dot_product / (magnitude_vector1 * magnitude_vector2)

    return cosine, dot_product, magnitude_vector1, magnitude_vector2


def build_encoded_matrix(thyroid_data, n_rows=20):
    """
    Encode the first n_rows observations from the thyroid dataset
    into a fully numeric matrix suitable for similarity computation.

    Steps:
      1. Replace t/f binary flags with 1/0.
      2. Replace '?' missing markers with NaN.
      3. Encode any remaining string columns with LabelEncoder.
      4. Fill remaining NaN values with column-wise median.

    Returns a 2D numpy array of shape (n_rows, n_features).
    """

    # Work on a copy to avoid modifying the original dataframe
    data = thyroid_data.iloc[:n_rows].copy()

    # Replace known categorical tokens
    data = (
        data.replace({
            "t": 1,
            "f": 0,
            "M": 1,
            "F": 0,
            "?": np.nan
        })
        .infer_objects(copy=False)
    )

    # Convert columns to numeric where possible
    for col in data.columns:
        try:
            data[col] = pd.to_numeric(data[col])
        except (ValueError, TypeError):
            pass  # Leave non-numeric columns as-is for label encoding

    # Encode any columns that are still object type
    encoder = LabelEncoder()

    for col in data.columns:
        if data[col].dtype == object:
            data[col] = encoder.fit_transform(data[col].astype(str))

    # Fill remaining NaN entries with column median
    data = data.fillna(data.median(numeric_only=True))

    return data.to_numpy(dtype=float)


def compute_similarity_matrices(thyroid_data, n_rows=20):
    """
    Compute pairwise Jaccard, SMC, and Cosine similarity matrices
    for the first n_rows observation vectors.

    For Jaccard and SMC, only binary columns are considered.
    For Cosine, the full encoded feature vector is used.

    Returns three (n_rows x n_rows) numpy matrices:
      jc_matrix, smc_matrix, cos_matrix
    """

    # --- Binary vectors for JC and SMC ---
    binary_columns = [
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
        "TBG measured"
    ]

    binary_matrix = (
        thyroid_data.iloc[:n_rows][binary_columns]
        .replace({"t": 1, "f": 0})
        .infer_objects(copy=False)
        .astype(int)
        .to_numpy()
    )

    # --- Full numeric matrix for cosine ---
    full_matrix = build_encoded_matrix(thyroid_data, n_rows)

    # Allocate result matrices
    jc_matrix = np.zeros((n_rows, n_rows))
    smc_matrix = np.zeros((n_rows, n_rows))
    cos_matrix = np.zeros((n_rows, n_rows))

    for i in range(n_rows):
        for j in range(n_rows):

            v1_bin = binary_matrix[i]
            v2_bin = binary_matrix[j]

            # JC computation
            jc_matrix[i][j] = calculate_jaccard(v1_bin, v2_bin)

            # SMC computation
            smc_matrix[i][j] = calculate_smc(v1_bin, v2_bin)

            # Cosine computation
            cos_val, _, _, _ = calculate_cosine_similarity(
                full_matrix[i],
                full_matrix[j]
            )
            cos_matrix[i][j] = cos_val

    return jc_matrix, smc_matrix, cos_matrix


def plot_similarity_heatmaps(jc_matrix, smc_matrix, cos_matrix):
    """
    Visualise the three pairwise similarity matrices as heatmaps
    using seaborn.  The function saves the figure and then shows it.
    """

    labels = [f"O{i+1}" for i in range(len(jc_matrix))]

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    fig.suptitle(
        "Pairwise Similarity Heatmaps (First 20 Observations)",
        fontsize=15
    )

    # Jaccard Coefficient heatmap
    sns.heatmap(
        jc_matrix,
        ax=axes[0],
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels
    )
    axes[0].set_title("Jaccard Coefficient (JC)")
    axes[0].set_xlabel("Observation")
    axes[0].set_ylabel("Observation")

    # SMC heatmap
    sns.heatmap(
        smc_matrix,
        ax=axes[1],
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=labels,
        yticklabels=labels
    )
    axes[1].set_title("Simple Matching Coefficient (SMC)")
    axes[1].set_xlabel("Observation")
    axes[1].set_ylabel("Observation")

    # Cosine Similarity heatmap
    sns.heatmap(
        cos_matrix,
        ax=axes[2],
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        xticklabels=labels,
        yticklabels=labels
    )
    axes[2].set_title("Cosine Similarity (COS)")
    axes[2].set_xlabel("Observation")
    axes[2].set_ylabel("Observation")

    plt.tight_layout()
    plt.savefig("outputs/A7_heatmaps.png", dpi=150)
    plt.show()
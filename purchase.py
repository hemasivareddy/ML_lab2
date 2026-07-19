import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


def load_purchase_data(file_path):
    """
    Load only the required columns from the Purchase data worksheet.
    """

    data = pd.read_excel(
        file_path,
        sheet_name="Purchase data"
    )

    return data


def create_feature_output_matrices(data):
    """
    Create Feature Matrix X and Output Vector y.
    """

    X = data[
        [
            "Candies (#)",
            "Mangoes (Kg)",
            "Milk Packets (#)"
        ]
    ].to_numpy()

    y = data[
        "Payment (Rs)"
    ].to_numpy()

    return X, y
def calculate_rank(feature_matrix):
    """
    Calculate the rank of the feature matrix.
    """
    return np.linalg.matrix_rank(feature_matrix)


def calculate_pseudo_inverse(feature_matrix):
    """
    Calculate the pseudo-inverse of the feature matrix.
    """
    return np.linalg.pinv(feature_matrix)
def calculate_product_costs(feature_matrix, output_vector):
    """
    Calculate the cost of Candy, Mango and Milk
    using the Moore-Penrose pseudo-inverse.
    """

    pseudo_inverse = calculate_pseudo_inverse(feature_matrix)

    # Convert y into a column vector (10 x 1)
    output_vector = output_vector.reshape(-1, 1)

    # Compute product costs
    product_costs = pseudo_inverse @ output_vector

    return product_costs
def create_customer_labels(data):
    """
    Create customer labels based on payment amount.

    Customers with Payment > 200 are labelled as RICH,
    otherwise POOR.
    """

    data = data.copy()

    data["Customer Class"] = data["Payment (Rs)"].apply(
        lambda payment: "RICH" if payment > 200 else "POOR"
    )

    return data
def encode_customer_labels(data):
    """
    Convert customer class labels into numeric values.

    RICH -> 1
    POOR -> 0
    """

    data = data.copy()

    label_mapping = {
        "POOR": 0,
        "RICH": 1
    }

    data["Customer Label"] = data["Customer Class"].map(label_mapping)

    return data
def split_dataset(feature_matrix, labels):
    """
    Split the dataset into training and testing sets.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        feature_matrix,
        labels,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test
def train_classifier(X_train, y_train):
    """
    Train a Logistic Regression classifier.
    """

    model = LogisticRegression()

    model.fit(X_train, y_train)

    return model
def predict_customer_class(model, X_test):
    """
    Predict customer classes using the trained model.
    """

    predictions = model.predict(X_test)

    return predictions
def evaluate_classifier(y_test, predictions):
    """
    Evaluate the classifier using standard metrics.
    """

    accuracy = accuracy_score(y_test, predictions)

    matrix = confusion_matrix(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        target_names=["POOR", "RICH"],
        zero_division=0
    )

    return accuracy, matrix, report
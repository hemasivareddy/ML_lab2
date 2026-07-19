import pandas as pd
import numpy as np

def load_thyroid_data(file_path):
    thyroid_data = pd.read_excel(
        file_path,
        sheet_name="thyroid0387_UCI"
    )

    return thyroid_data
def study_categorical_attributes(thyroid_data):

    categorical_columns = thyroid_data.select_dtypes(include="object").columns

    for column in categorical_columns:

        print("\n" + "-" * 50)
        print(column)
        print("-" * 50)

        print(thyroid_data[column].unique())

def study_numeric_range(thyroid_data):

    numeric_columns = [
        "age",
        "TSH",
        "T3",
        "TT4",
        "T4U",
        "FTI",
        "TBG"
    ]

    for column in numeric_columns:

        # Convert object columns to numeric
        thyroid_data[column] = pd.to_numeric(
            thyroid_data[column],
            errors="coerce"
        )

        minimum = thyroid_data[column].min()
        maximum = thyroid_data[column].max()

        data_range = maximum - minimum

        print("\n" + "-" * 50)
        print(column)
        print("-" * 50)
        print(f"Minimum : {minimum}")
        print(f"Maximum : {maximum}")
        print(f"Range   : {data_range}")
def study_missing_values(thyroid_data):

    # Replace '?' with missing values
    thyroid_data = thyroid_data.replace("?", np.nan)

    print("\n" + "-" * 65)
    print(f"{'Attribute':30} Missing Values")
    print("-" * 65)

    missing = thyroid_data.isnull().sum()

    for column, count in missing.items():
        print(f"{column:30} {count}")

def study_outliers(thyroid_data):

    numeric_columns = [
        "age",
        "TSH",
        "T3",
        "TT4",
        "T4U",
        "FTI",
        "TBG"
    ]

    print("\n" + "=" * 75)
    print("Outlier Analysis (IQR Method)")
    print("=" * 75)

    for column in numeric_columns:

        thyroid_data[column] = pd.to_numeric(
            thyroid_data[column],
            errors="coerce"
        )

        data = thyroid_data[column].dropna()

        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[
            (data < lower_bound) |
            (data > upper_bound)
        ]

        print("\n" + "-" * 60)
        print(column)
        print("-" * 60)

        print(f"Q1            : {Q1:.3f}")
        print(f"Q3            : {Q3:.3f}")
        print(f"IQR           : {IQR:.3f}")
        print(f"Lower Bound   : {lower_bound:.3f}")
        print(f"Upper Bound   : {upper_bound:.3f}")
        print(f"Outliers      : {len(outliers)}")

def calculate_statistics(thyroid_data):

    numeric_columns = [
        "age",
        "TSH",
        "T3",
        "TT4",
        "T4U",
        "FTI",
        "TBG"
    ]

    print("\n" + "=" * 80)
    print("Mean, Variance and Standard Deviation")
    print("=" * 80)

    for column in numeric_columns:

        thyroid_data[column] = pd.to_numeric(
            thyroid_data[column],
            errors="coerce"
        )

        mean = thyroid_data[column].mean()

        variance = thyroid_data[column].var()

        standard_deviation = thyroid_data[column].std()

        print("\n" + "-" * 60)
        print(column)
        print("-" * 60)

        print(f"Mean               : {mean:.3f}")
        print(f"Variance           : {variance:.3f}")
        print(f"Standard Deviation : {standard_deviation:.3f}")
from purchase import (
    load_purchase_data,
    create_feature_output_matrices,
    calculate_rank,
    calculate_pseudo_inverse,
    calculate_product_costs,
    create_customer_labels,
    encode_customer_labels,
    split_dataset,
    train_classifier,
    predict_customer_class,
    evaluate_classifier
)
from stock import (
    calculate_conditional_probability,
    load_stock_data,
    calculate_mean_numpy,
    calculate_variance_numpy,
    calculate_mean_manual,
    calculate_variance_manual,
    measure_execution_time,
    calculate_wednesday_mean,
    calculate_april_mean,
    calculate_loss_probability,
    calculate_profit_wednesday_probability,
    plot_change_vs_day
)
from thyroid import (
    load_thyroid_data,
    study_categorical_attributes,
    study_numeric_range,
    study_missing_values,
    study_outliers,
    calculate_statistics
)
from similarity import (
    load_binary_vectors,
    calculate_jaccard,
    calculate_smc,
    compare_similarity,
    prepare_complete_vectors,
    calculate_cosine_similarity,
    compute_similarity_matrices,
    plot_similarity_heatmaps
)
from preprocessing import (
    impute_missing_values,
    summarise_imputation,
    identify_columns_for_normalization,
    normalize_min_max,
    normalize_z_score,
    print_normalization_summary
)
from optional import (
    create_square_matrices,
    calculate_rank_square,
    calculate_costs_square_exact,
    classify_square_customers,
    compare_cost_vectors,
    random_sample_thyroid,
    explore_sampled_data,
    compute_binary_similarity_sampled,
    compute_cosine_similarity_sampled,
    load_marketing_data,
    explore_marketing_attributes,
    study_marketing_numeric_range,
    study_marketing_missing_values,
    study_marketing_outliers,
    calculate_marketing_statistics,
    compute_marketing_binary_similarity,
    compute_marketing_cosine_similarity
)
def main():

    # Path to the Excel file
    file_path = "data/Lab Session Data.xlsx"

    # Load Purchase Data
    purchase_data = load_purchase_data(file_path)

    # Create Feature Matrix (X) and Output Vector (y)
    X, y = create_feature_output_matrices(purchase_data)

    # Display Feature Matrix
    print("Feature Matrix (X):")
    print(X)

    # Display Output Vector
    print("\nOutput Vector (y):")
    print(y)

    # Display Shapes
    print("\nShape of Feature Matrix:", X.shape)
    print("Shape of Output Vector:", y.shape)
    # Calculate rank
    rank = calculate_rank(X)

    print("\nRank of Feature Matrix:")
    print(rank)
    # Calculate product prices
    product_costs = calculate_product_costs(X, y)

    print("\nEstimated Product Prices")

    print("-------------------------")
    print(f"Candy Price  : Rs. {product_costs[0][0]:.2f}")
    print(f"Mango Price  : Rs. {product_costs[1][0]:.2f}")
    print(f"Milk Price   : Rs. {product_costs[2][0]:.2f}")
    # Create customer labels
    purchase_data = create_customer_labels(purchase_data)

    print("\nCustomer Classification")
    print("------------------------")

    print(
        purchase_data[
            ["Customer", "Payment (Rs)", "Customer Class"]
        ]
    )
    # Encode labels
    purchase_data = encode_customer_labels(purchase_data)

    print("\nEncoded Customer Labels")
    print("------------------------")

    print(
        purchase_data[
            [
                "Customer",
                "Customer Class",
                "Customer Label"
            ]
        ]
    )
    # Prepare features and labels
    X = purchase_data[
        [
            "Candies (#)",
            "Mangoes (Kg)",
            "Milk Packets (#)"
        ]
    ].to_numpy()

    y = purchase_data["Customer Label"].to_numpy()

    # Split the dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\nTraining and Testing Data")
    print("--------------------------")
    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")
    # Train the classifier
    classifier = train_classifier(
        X_train,
        y_train
    )

    # Predict the testing samples
    predictions = predict_customer_class(
        classifier,
        X_test
    )

    print("\nPredicted Labels")
    print("----------------")
    print(predictions)

    print("\nActual Labels")
    print("-------------")
    print(y_test)
    accuracy, matrix, report = evaluate_classifier(
    y_test,
    predictions
    )

    print("\nModel Accuracy")
    print("--------------")
    print(f"{accuracy * 100:.2f}%")

    print("\nConfusion Matrix")
    print("----------------")
    print(matrix)

    print("\nClassification Report")
    print("---------------------")
    print(report)
    print("\n")
    print("=" * 60)
    print("A3 - IRCTC STOCK PRICE ANALYSIS")
    print("=" * 60)

    stock_data = load_stock_data(file_path)

    print("\nFirst Five Records")
    print("------------------")
    print(stock_data.head())

    print("\nDataset Shape")
    print("-------------")
    print(stock_data.shape)

    print("\nColumn Names")
    print("------------")
    print(stock_data.columns)
    # Extract Price column
    price_data = stock_data["Price"]

    # Calculate mean using NumPy
    mean_price = calculate_mean_numpy(price_data)

    print("\nMean Stock Price (NumPy)")
    print("------------------------")
    print(f"{mean_price:.2f}")
    # Calculate variance using NumPy
    variance_price = calculate_variance_numpy(price_data)

    print("\nVariance of Stock Price (NumPy)")
    print("-------------------------------")
    print(f"{variance_price:.2f}")
    manual_mean = calculate_mean_manual(price_data)

    print("\nMean Stock Price (Manual)")
    print("-------------------------")
    print(f"{manual_mean:.2f}")
    manual_variance = calculate_variance_manual(price_data)

    print("\nVariance of Stock Price (Manual)")
    print("--------------------------------")
    print(f"{manual_variance:.2f}")
    mean_numpy_time = measure_execution_time(
    calculate_mean_numpy,
    price_data
    )

    mean_manual_time = measure_execution_time(
        calculate_mean_manual,
        price_data
    )

    variance_numpy_time = measure_execution_time(
        calculate_variance_numpy,
        price_data
    )

    variance_manual_time = measure_execution_time(
        calculate_variance_manual,
        price_data
    )

    print("\nAverage Execution Time (10 Runs)")
    print("--------------------------------")
    print(f"NumPy Mean       : {mean_numpy_time:.10f} seconds")
    print(f"Manual Mean      : {mean_manual_time:.10f} seconds")
    print(f"NumPy Variance   : {variance_numpy_time:.10f} seconds")
    print(f"Manual Variance  : {variance_manual_time:.10f} seconds")
    wednesday_prices, wednesday_mean = calculate_wednesday_mean(stock_data)

    print("\nWednesday Sample Analysis")
    print("-------------------------")
    print(f"Number of Wednesday Observations : {len(wednesday_prices)}")
    print(f"Wednesday Sample Mean            : {wednesday_mean:.2f}")
    print(f"Population Mean                 : {mean_price:.2f}")
    april_prices, april_mean = calculate_april_mean(stock_data)

    print("\nApril Sample Analysis")
    print("---------------------")
    print(f"Number of April Observations : {len(april_prices)}")
    print(f"April Sample Mean            : {april_mean:.2f}")
    print(f"Population Mean              : {mean_price:.2f}")

    difference = april_mean - mean_price
    print(f"Difference                   : {difference:.2f}")
    loss_days, total_days, loss_probability = calculate_loss_probability(stock_data)

    print("\nProbability of Making a Loss")
    print("----------------------------")
    print(f"Loss Days          : {loss_days}")
    print(f"Total Trading Days : {total_days}")
    print(f"Probability        : {loss_probability:.4f}")
    print(f"Percentage         : {loss_probability * 100:.2f}%")
    profit_wed, total_days, probability = (
    calculate_profit_wednesday_probability(stock_data)
)

    print("\nProbability of Profit on Wednesday")
    print("----------------------------------")
    print(f"Profitable Wednesdays : {profit_wed}")
    print(f"Total Trading Days    : {total_days}")
    print(f"Probability           : {probability:.4f}")
    print(f"Percentage            : {probability*100:.2f}%")
    profit_wed, total_wed, conditional_probability = (
    calculate_conditional_probability(stock_data)
)

    print("\nConditional Probability of Profit Given Wednesday")
    print("-------------------------------------------------")
    print(f"Profitable Wednesdays : {profit_wed}")
    print(f"Total Wednesdays      : {total_wed}")
    print(f"Conditional Probability : {conditional_probability:.4f}")
    print(f"Percentage              : {conditional_probability*100:.2f}%")
    print("\nDisplaying Scatter Plot of Chg% vs Day of Week...")
    plot_change_vs_day(stock_data)
    print("\n" + "=" * 60)
    print("A4 - THYROID DATA EXPLORATION")
    print("=" * 60)

    thyroid_data = load_thyroid_data(file_path)

    print("\nFirst Five Records")
    print("------------------")
    print(thyroid_data.head())

    print("\nDataset Shape")
    print("-------------")
    print(thyroid_data.shape)

    print("\nColumn Names")
    print("------------")
    print(thyroid_data.columns)

    print("\nData Types")
    print("----------")
    print(thyroid_data.dtypes)
    print("\nCategorical Attribute Values")
    print("============================")

    study_categorical_attributes(thyroid_data)
    print("\nNumeric Attribute Range")
    print("=======================")

    study_numeric_range(thyroid_data)
    print("\nMissing Value Analysis")
    print("======================")

    study_missing_values(thyroid_data)
    print("\nOutlier Analysis")
    print("================")

    study_outliers(thyroid_data)
    print("\nStatistical Summary")
    print("===================")

    calculate_statistics(thyroid_data)
    print("\nA5 - Similarity Measure")
    print("=" * 60)

    vector1, vector2 = load_binary_vectors(thyroid_data)

    jaccard = calculate_jaccard(vector1, vector2)

    smc = calculate_smc(vector1, vector2)

    observation = compare_similarity(jaccard, smc)

    print(f"Jaccard Coefficient : {jaccard:.4f}")

    print(f"Simple Matching Coefficient : {smc:.4f}")

    print("\nObservation:")

    print(observation)
    print("\nA6 - Cosine Similarity")
    print("=" * 60)
    
    vector1, vector2 = prepare_complete_vectors(thyroid_data)
    
    cosine, dot, norm1, norm2 = calculate_cosine_similarity(
        vector1,
        vector2
    )
    
    print(f"Dot Product           : {dot:.4f}")
    print(f"Magnitude Vector 1    : {norm1:.4f}")
    print(f"Magnitude Vector 2    : {norm2:.4f}")
    print(f"Cosine Similarity     : {cosine:.4f}")

    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("A7 - HEATMAP PLOT OF SIMILARITY MEASURES")
    print("=" * 60)

    print("\nComputing pairwise JC, SMC and Cosine for first 20 observations...")

    # Compute all three similarity matrices in one pass
    jc_matrix, smc_matrix, cos_matrix = compute_similarity_matrices(
        thyroid_data,
        n_rows=20
    )

    print("\nJaccard Coefficient Matrix (20x20):")
    print(jc_matrix.round(2))

    print("\nSimple Matching Coefficient Matrix (20x20):")
    print(smc_matrix.round(2))

    print("\nCosine Similarity Matrix (20x20):")
    print(cos_matrix.round(2))

    print("\nGenerating heatmap plots...")
    plot_similarity_heatmaps(jc_matrix, smc_matrix, cos_matrix)

    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("A8 - DATA IMPUTATION")
    print("=" * 60)

    print("\nFilling missing values using appropriate central tendencies:")
    print("  - Mean   : numeric columns with no outliers (age)")
    print("  - Median : numeric columns with outliers (TSH, T3, TT4, T4U, FTI, TBG)")
    print("  - Mode   : categorical / binary flag columns")

    # Apply imputation
    imputed_thyroid = impute_missing_values(thyroid_data)

    # Show before-and-after missing value counts
    summarise_imputation(thyroid_data, imputed_thyroid)

    print("\nImputation complete. First 5 rows after imputation:")
    print(imputed_thyroid.head())

    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("A9 - DATA NORMALIZATION / SCALING")
    print("=" * 60)

    # Identify which columns need normalization
    columns_to_scale = identify_columns_for_normalization(imputed_thyroid)

    print("\nColumns selected for normalization:")
    print(columns_to_scale)

    print("\nReason: These numeric columns have vastly different value ranges,")
    print("which can bias distance-based or gradient-based machine learning models.")
    print("Binary flag columns (0/1) are already in a uniform scale; they are skipped.")

    # Apply Min-Max Normalization
    min_max_scaled = normalize_min_max(imputed_thyroid, columns_to_scale)

    # Apply Z-Score Standardization
    z_score_scaled = normalize_z_score(imputed_thyroid, columns_to_scale)

    # Print a comparison of original vs normalized values
    print_normalization_summary(
        imputed_thyroid,
        min_max_scaled,
        z_score_scaled,
        columns_to_scale
    )

    print("\nMin-Max scaled data (first 5 rows, selected columns):")
    print(min_max_scaled[columns_to_scale].head())

    print("\nZ-Score standardized data (first 5 rows, selected columns):")
    print(z_score_scaled[columns_to_scale].head())

    print("\n" + "=" * 60)
    print("All assignments A1 through A9 completed successfully.")
    print("=" * 60)

    # ================================================================
    # OPTIONAL SECTION — O1
    # ================================================================
    print("\n" + "=" * 60)
    print("O1 - SQUARE MATRICES FROM PURCHASE DATA")
    print("=" * 60)

    # Reload original purchase matrices
    purchase_data_o1 = load_purchase_data(file_path)
    X_full, y_full = create_feature_output_matrices(purchase_data_o1)
    costs_full = calculate_product_costs(X_full, y_full)

    # Create two 3x3 square sub-matrices
    X_sq1, y_sq1, X_sq2, y_sq2 = create_square_matrices(X_full, y_full)

    print("\nSquare Matrix 1 (rows 0-2):")
    print(X_sq1)
    print(f"Output Vector 1: {y_sq1}")

    print("\nSquare Matrix 2 (rows 7-9):")
    print(X_sq2)
    print(f"Output Vector 2: {y_sq2}")

    # Rank of each square matrix
    rank_sq1 = calculate_rank_square(X_sq1)
    rank_sq2 = calculate_rank_square(X_sq2)

    print("\nRank of Square Matrix 1 :", rank_sq1)
    print("Rank of Square Matrix 2 :", rank_sq2)

    # Product costs — exact inverse for square matrices
    costs_sq1, method_sq1 = calculate_costs_square_exact(X_sq1, y_sq1)
    costs_sq2, method_sq2 = calculate_costs_square_exact(X_sq2, y_sq2)

    print("\nProduct Costs — Square Matrix 1 (method:", method_sq1, ")")
    print(f"  Candy : Rs. {costs_sq1[0][0]:.2f}")
    print(f"  Mango : Rs. {costs_sq1[1][0]:.2f}")
    print(f"  Milk  : Rs. {costs_sq1[2][0]:.2f}")

    print("\nProduct Costs — Square Matrix 2 (method:", method_sq2, ")")
    print(f"  Candy : Rs. {costs_sq2[0][0]:.2f}")
    print(f"  Mango : Rs. {costs_sq2[1][0]:.2f}")
    print(f"  Milk  : Rs. {costs_sq2[2][0]:.2f}")

    # Compare all three cost vectors
    comparison = compare_cost_vectors(
        costs_full.flatten(),
        costs_sq1.flatten(),
        costs_sq2.flatten()
    )

    print("\nCost Vector Comparison (Full Matrix vs Square Matrices):")
    print("-" * 65)
    print(f"{'Product':10} {'Full Matrix':>15} {'Square 1':>12} {'Square 2':>12} {'|Diff1|':>10} {'|Diff2|':>10}")
    print("-" * 65)
    for product, values in comparison.items():
        print(
            f"{product:10}"
            f"  Rs. {values['full_matrix']:>8.2f}"
            f"  Rs. {values['square_matrix1']:>8.2f}"
            f"  Rs. {values['square_matrix2']:>8.2f}"
            f"  {values['diff_sq1_full']:>10.4f}"
            f"  {values['diff_sq2_full']:>10.4f}"
        )

    print("\nObservation:")
    print(
        "The square matrices (3x3 sub-samples) use only 3 customers to "
        "solve for 3 unknowns, yielding an exact solution. "
        "The full matrix (10x3) uses 10 equations for 3 unknowns — "
        "the pseudo-inverse gives the minimum-error least-squares solution."
    )
    print(
        "The product costs from square matrices may differ from the "
        "pseudo-inverse result because each 3-row sub-set represents only "
        "a partial view of the data. The full-matrix pseudo-inverse solution "
        "is more reliable as it averages information from all 10 customers."
    )

    # RICH/POOR classification on each square matrix
    print("\nCustomer Classification -- Square Matrix 1:")
    clf_sq1, labels_sq1, predictions_sq1 = classify_square_customers(X_sq1, y_sq1)
    label_map = {1: "RICH", 0: "POOR"}
    if clf_sq1 is None:
        print("  Note: All 3 customers belong to one class -- classifier not needed.")
    for i in range(len(labels_sq1)):
        print(f"  Customer {i+1}: Payment=Rs.{y_sq1[i]}"
              f"  Actual={label_map[labels_sq1[i]]}"
              f"  Predicted={label_map[predictions_sq1[i]]}")

    print("\nCustomer Classification -- Square Matrix 2:")
    clf_sq2, labels_sq2, predictions_sq2 = classify_square_customers(X_sq2, y_sq2)
    if clf_sq2 is None:
        print("  Note: All 3 customers belong to one class -- classifier not needed.")
    for i in range(len(labels_sq2)):
        print(f"  Customer {i+1}: Payment=Rs.{y_sq2[i]}"
              f"  Actual={label_map[labels_sq2[i]]}"
              f"  Predicted={label_map[predictions_sq2[i]]}")

    # ================================================================
    # OPTIONAL SECTION — O2
    # ================================================================
    print("\n" + "=" * 60)
    print("O2 - RANDOM SAMPLING (A4-A6 REPEATED ON 20 RANDOM VECTORS)")
    print("=" * 60)

    # Draw 20 random rows from thyroid dataset
    sampled_thyroid = random_sample_thyroid(thyroid_data, sample_size=20)

    print("\nRandom Sample Shape:", sampled_thyroid.shape)
    print("\nFirst 3 rows of sample:")
    print(sampled_thyroid.head(3))

    # Explore sampled data (A4 equivalent)
    sample_summary = explore_sampled_data(sampled_thyroid)

    print("\nMissing Values in Random Sample:")
    for col, count in sample_summary["missing"].items():
        if count > 0:
            print(f"  {col}: {count}")

    print("\nNumeric Statistics (Random Sample):")
    print("-" * 60)
    print(f"{'Attribute':10} {'Mean':>10} {'Std':>10} {'Min':>8} {'Max':>8}")
    print("-" * 60)
    for col, stats in sample_summary["numeric_stats"].items():
        print(
            f"{col:10}"
            f"  {stats['mean']:>8.3f}"
            f"  {stats['std']:>8.3f}"
            f"  {stats['min']:>8.3f}"
            f"  {stats['max']:>8.3f}"
        )

    # A5 equivalent on random sample
    jc_sample, smc_sample, f11_s, f10_s, f01_s, f00_s = (
        compute_binary_similarity_sampled(sampled_thyroid)
    )

    print("\nJaccard and SMC on Random Sample (first 2 rows):")
    print(f"  f11={f11_s}, f10={f10_s}, f01={f01_s}, f00={f00_s}")
    print(f"  Jaccard Coefficient : {jc_sample:.4f}")
    print(f"  Simple Matching Coeff: {smc_sample:.4f}")

    # A6 equivalent on random sample
    cos_sample, dot_s, mag1_s, mag2_s = (
        compute_cosine_similarity_sampled(sampled_thyroid)
    )

    print("\nCosine Similarity on Random Sample (first 2 rows):")
    print(f"  Dot Product        : {dot_s:.4f}")
    print(f"  Magnitude Vector 1 : {mag1_s:.4f}")
    print(f"  Magnitude Vector 2 : {mag2_s:.4f}")
    print(f"  Cosine Similarity  : {cos_sample:.4f}")

    print("\nObservation:")
    print(
        "Randomly sampled rows come from different regions of the data, "
        "so the two selected patients may have more varied profiles than "
        "the first two consecutive records used in A5/A6. "
        "JC may be higher or lower depending on which patients are selected. "
        "This demonstrates how similarity metrics are sensitive to "
        "the choice of samples."
    )

    # ================================================================
    # OPTIONAL SECTION — O3
    # ================================================================
    print("\n" + "=" * 60)
    print("O3 - MARKETING CAMPAIGN DATASET ANALYSIS (A4-A6 EQUIVALENT)")
    print("=" * 60)

    marketing_data = load_marketing_data(file_path)

    print("\nDataset Shape:", marketing_data.shape)
    print("\nFirst 3 Rows:")
    print(marketing_data.head(3))

    # --- A4 equivalent: Attribute exploration ---
    print("\n" + "-" * 60)
    print("Attribute Classification")
    print("-" * 60)
    attribute_info = explore_marketing_attributes(marketing_data)
    print(f"{'Column':25} {'Type':25} {'Encoding':35} {'Missing':>8}")
    print("-" * 100)
    for col, info in attribute_info.items():
        print(
            f"{col:25}"
            f"  {info['category']:25}"
            f"  {info['encoding']:35}"
            f"  {info['missing']:>8}"
        )

    # Numeric ranges
    print("\n" + "-" * 60)
    print("Numeric Attribute Ranges")
    print("-" * 60)
    numeric_ranges = study_marketing_numeric_range(marketing_data)
    print(f"{'Attribute':25} {'Min':>12} {'Max':>12} {'Range':>12}")
    print("-" * 65)
    for col, rng in numeric_ranges.items():
        print(f"{col:25}  {rng['min']:>12.2f}  {rng['max']:>12.2f}  {rng['range']:>12.2f}")

    # Missing values
    print("\n" + "-" * 60)
    print("Missing Values in Marketing Data")
    print("-" * 60)
    missing_marketing = study_marketing_missing_values(marketing_data)
    if missing_marketing:
        for col, count in missing_marketing.items():
            print(f"  {col}: {count} missing values")
    else:
        print("  No missing values found.")

    # Outlier analysis
    print("\n" + "-" * 60)
    print("Outlier Analysis (IQR Method)")
    print("-" * 60)
    outlier_info = study_marketing_outliers(marketing_data)
    for col, info in outlier_info.items():
        print(f"\n  {col}")
        print(f"    Q1={info['Q1']:.2f}, Q3={info['Q3']:.2f}, "
              f"IQR={info['IQR']:.2f}")
        print(f"    Bounds: [{info['lower_bound']:.2f}, {info['upper_bound']:.2f}]")
        print(f"    Outliers: {info['outlier_count']}")

    # Statistical summary
    print("\n" + "-" * 60)
    print("Statistical Summary")
    print("-" * 60)
    mkt_stats = calculate_marketing_statistics(marketing_data)
    print(f"{'Attribute':25} {'Mean':>12} {'Variance':>15} {'Std Dev':>12}")
    print("-" * 68)
    for col, stats in mkt_stats.items():
        print(
            f"{col:25}"
            f"  {stats['mean']:>12.2f}"
            f"  {stats['variance']:>15.2f}"
            f"  {stats['std']:>12.2f}"
        )

    # --- A5 equivalent: JC and SMC on marketing binary columns ---
    print("\n" + "-" * 60)
    print("A5 Equivalent — Jaccard and SMC on Marketing Data")
    print("-" * 60)

    jc_mkt, smc_mkt, f11_m, f10_m, f01_m, f00_m = (
        compute_marketing_binary_similarity(marketing_data)
    )

    print(f"  Binary Columns Used: AcceptedCmp1-5, Complain, Response")
    print(f"  f11={f11_m}, f10={f10_m}, f01={f01_m}, f00={f00_m}")
    print(f"  Jaccard Coefficient       : {jc_mkt:.4f}")
    print(f"  Simple Matching Coefficient: {smc_mkt:.4f}")

    if jc_mkt == 0.0 and f11_m == 0:
        print(
            "  Observation: JC=0 because both customers share no "
            "common positive (accepted campaign / complain) attributes. "
            "SMC is high because both customers have similar absence patterns."
        )
    elif smc_mkt > jc_mkt:
        print(
            "  Observation: SMC > JC because shared 0-0 pairs "
            "(neither customer accepted campaign) inflate the SMC score."
        )

    # --- A6 equivalent: Cosine similarity on full marketing vectors ---
    print("\n" + "-" * 60)
    print("A6 Equivalent — Cosine Similarity on Marketing Data")
    print("-" * 60)

    cos_mkt, dot_mkt, mag1_mkt, mag2_mkt = (
        compute_marketing_cosine_similarity(marketing_data)
    )

    print(f"  Dot Product         : {dot_mkt:.4f}")
    print(f"  Magnitude Vector 1  : {mag1_mkt:.4f}")
    print(f"  Magnitude Vector 2  : {mag2_mkt:.4f}")
    print(f"  Cosine Similarity   : {cos_mkt:.4f}")

    print("\nObservation:")
    print(
        "The marketing dataset has mixed attribute types (year, income, "
        "spend amounts, binary campaign flags). After encoding and "
        "normalisation, the cosine similarity reflects how similar "
        "two customers are in their overall spending and campaign "
        "engagement profile. High cosine (>0.9) suggests similar "
        "demographic and behavioral patterns."
    )

    print("\n" + "=" * 60)
    print("All Optional Sections O1, O2, O3 completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
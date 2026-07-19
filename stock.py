import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt

def load_stock_data(file_path):
    """
    Load the IRCTC Stock Price worksheet.
    """

    data = pd.read_excel(
        file_path,
        sheet_name="IRCTC Stock Price"
    )

    return data
def calculate_mean_numpy(price_data):
    """
    Calculate the mean using NumPy.
    """

    return np.mean(price_data)
def calculate_variance_numpy(price_data):
    """
    Calculate the variance using NumPy.
    """

    return np.var(price_data)
def calculate_mean_manual(price_data):
    """
    Calculate the mean manually without NumPy.
    """

    total = 0

    for price in price_data:
        total += price

    mean = total / len(price_data)

    return mean
def calculate_variance_manual(price_data):
    """
    Calculate the population variance manually.
    """

    mean = calculate_mean_manual(price_data)

    squared_difference_sum = 0

    for price in price_data:
        squared_difference = (price - mean) ** 2
        squared_difference_sum += squared_difference

    variance = squared_difference_sum / len(price_data)

    return variance
def measure_execution_time(function, data, runs=10):
    """
    Measure the average execution time of a function.
    """

    total_time = 0

    for _ in range(runs):
        start_time = time.perf_counter()

        function(data)

        end_time = time.perf_counter()

        total_time += (end_time - start_time)

    average_time = total_time / runs

    return average_time
def calculate_wednesday_mean(stock_data):
    """
    Calculate the sample mean for Wednesday prices.
    """

    # Filter only Wednesday rows
    wednesday_data = stock_data[
        stock_data["Day"] == "Wed"
    ]

    # Extract Price column
    wednesday_prices = wednesday_data["Price"]

    # Calculate mean
    wednesday_mean = np.mean(wednesday_prices)

    return wednesday_prices, wednesday_mean
def calculate_april_mean(stock_data):
    """
    Calculate the sample mean for April stock prices.
    """

    # Filter only April rows
    april_data = stock_data[
        stock_data["Month"] == "Apr"
    ]

    # Extract Price column
    april_prices = april_data["Price"]

    # Calculate mean
    april_mean = np.mean(april_prices)

    return april_prices, april_mean
def calculate_loss_probability(stock_data):
    """
    Calculate the probability of making a loss.
    """

    # Extract Chg% column
    changes = stock_data["Chg%"]

    # Find negative changes using lambda
    loss_days = list(filter(lambda change: change < 0, changes))

    total_days = len(changes)

    probability = len(loss_days) / total_days

    return len(loss_days), total_days, probability
def calculate_profit_wednesday_probability(stock_data):
    """
    Calculate the probability of making a profit on Wednesday.
    """

    # Select Wednesday rows
    wednesday_data = stock_data[
        stock_data["Day"] == "Wed"
    ]

    # Select profitable Wednesdays
    profit_wednesdays = wednesday_data[
        wednesday_data["Chg%"] > 0
    ]

    total_days = len(stock_data)

    probability = len(profit_wednesdays) / total_days

    return len(profit_wednesdays), total_days, probability
def calculate_conditional_probability(stock_data):
    """
    Calculate conditional probability of making a profit,
    given that today is Wednesday.
    """

    # Filter Wednesday data
    wednesday_data = stock_data[
        stock_data["Day"] == "Wed"
    ]

    # Filter profitable Wednesdays
    profit_wednesdays = wednesday_data[
        wednesday_data["Chg%"] > 0
    ]

    total_wednesdays = len(wednesday_data)

    conditional_probability = (
        len(profit_wednesdays) / total_wednesdays
    )

    return (
        len(profit_wednesdays),
        total_wednesdays,
        conditional_probability
    )
def plot_change_vs_day(stock_data):
    """
    Create a scatter plot of percentage change
    against the day of the week.
    """

    plt.figure(figsize=(8, 5))

    plt.scatter(
        stock_data["Day"],
        stock_data["Chg%"]
    )

    plt.title("Percentage Change vs Day of Week")

    plt.xlabel("Day of Week")

    plt.ylabel("Percentage Change (Chg%)")

    plt.grid(True)

    plt.show()

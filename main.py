""" This project analyzes e-commerce transaction data to create a daily time
series of revenue.The data is cleaned, aggregated, and used to build an ARIMA 
model to forecast future sales.Model performance is evaluated using MAE and
RMSE. """

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load the data set, keeping CustomerID as a string
df = pd.read_csv("data.csv", encoding="ISO-8859-1", dtype={"CustomerID": str})

# Clean the data
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# Convert dates
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create a revenue column
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

# Group data over daily time intervals
daily_sales = df.set_index("InvoiceDate").resample("D")["Revenue"].sum()

# Clean the time series
daily_sales = daily_sales.sort_index().fillna(0)

# Split data into train and test
train = daily_sales[:'2011-10-01']
test = daily_sales['2011-10-01':]

# Apply log transformation
train_log = np.log1p(train)

# Build and fit ARIMA model
model = ARIMA(train_log, order=(5,1,1), seasonal_order=(1,1,1,7))
model_fit = model.fit()

# Forecast
forecast_log = model_fit.forecast(steps=len(test))
forecast = np.expm1(forecast_log)
forecast.index = test.index

# Plot 1: Historical sales and moving average
plt.figure(figsize=(10, 5))
train.plot(label="Train")
test.plot(label="Test", alpha=0.6)
train.rolling(7).mean().plot(label="7-Day Avg")

plt.title("Daily Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.grid(True)
plt.show()

# Plot 2: Forecast vs actual
plt.figure(figsize=(10, 5))
plt.plot(train, label="Train")
plt.plot(test, label="Actual")
plt.plot(test.index, forecast, label="Forecast")

plt.title("Sales Forecast vs Actual")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.grid(True)
plt.show()

# Plot 3: Forecast vs actual only
plt.figure(figsize=(10, 5))
plt.plot(test, label="Actual")
plt.plot(test.index, forecast, label="Forecast")

plt.title("Forecast vs Actual")
plt.xlabel("Date")
plt.ylabel("Revenue ($)")
plt.legend()
plt.grid(True)
plt.show()

# Evaluation metrics
mae = mean_absolute_error(test, forecast)
rmse = np.sqrt(mean_squared_error(test, forecast))

#baseline
naive_forecast = test.shift(1)
print("MAE:", round(mae, 2))
print("Naive MAE:", round(mean_absolute_error(test[1:], naive_forecast[1:]), 2))
print("RMSE:", round(rmse, 2))
## E-Commerce Sales Forecasting with ARIMA

This project analyzes e-commerce transaction data to build a time series forecasting model using ARIMA. The objective is to predict future daily sales revenue based on historical data.
The project follows a complete data analysis and modeling pipeline, including data cleaning, forecasting, and evaluation. A baseline model is also used to compare performance.

## Tools and Libraries:
- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Statsmodels  
- Scikit-learn  

1. Data Cleaning  
   - Removed invalid records such as negative quantities and prices  
   - Converted date fields into proper datetime format  

2. Feature Engineering  
   - Created a revenue variable using quantity and unit price  
   - Aggregated transactions into daily total revenue  

3. Time Series Preparation  
   - Sorted data chronologically and handled missing values  
   - Applied log transformation to stabilize variance  

4. Modeling  
   - Implemented an ARIMA model to capture trends and seasonality  
   - Generated forecasts for the test period  

5. Evaluation  
   - Measured performance using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)  
   - Compared ARIMA results to a naive baseline model  

6. Visualization  
   - Plotted historical trends, moving averages, and forecast vs actual values  

## Results

The ARIMA model captures overall sales patterns and provides reasonable forecasts. Performance is comparable to a naive baseline, suggesting that while the model identifies trends, further tuning could improve accuracy.

## Dataset

The dataset is not included in this repository due to file size limitations. A similar dataset can be downloaded from:
https://www.kaggle.com/code/allunia/e-commerce-sales-forecast 
After downloading, place the file as `data.csv` in the project directory.

<img width="660" height="353" alt="image" src="https://github.com/user-attachments/assets/6427effe-0f30-4964-8a18-1236a9df4779" />
<img width="659" height="355" alt="image" src="https://github.com/user-attachments/assets/80ecdcef-44d0-4ff7-b61e-76bc22dabfa9" />
<img width="639" height="354" alt="image" src="https://github.com/user-attachments/assets/74ebc216-a0f9-4274-9945-58ea8c4a9cc5" />


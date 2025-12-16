import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression, SGDRegressor, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Read in dataset
df = pd.read_csv('laptop_cleaned_v2.csv')

# Cleaning null and 'other' values
cleaned_df = df.dropna()
for col in ['graphic_card_num', 'display_inches', 'SSD_storage', 'ram_type']:
    cleaned_df = cleaned_df[cleaned_df[col].astype(str).str.lower() != 'other']

# Need to transfer certain letters to numbers representing the letters based on how expensive they are 
cleaned_df['CPU_mark_type'] = cleaned_df['CPU_mark'].apply(lambda x: 5 if 'HX' in str(x) else (4 if 'H' in str(x) else (3 if 'HS' in str(x) else (2 if 'P' in str(x) else (1 if 'U' in str(x) else 0)))))
cleaned_df['processor_segment_type'] = cleaned_df['processor_segment'].apply(lambda x: 1 if 'Ultra' in str(x) else 0)
cleaned_df['CPU_performance_num'] = cleaned_df['CPU_performance'].apply(lambda x: 2 if 'performance' in str(x) else (1 if 'efficiency' in str(x) else 0))

# # Make new numeric columns to substitute for brand name and processor brand names
# cleaned_df['brand_num'] = cleaned_df['brand_name'].apply(lambda x: 5 if 'asus' in str(x).lower() else (4 if 'msi' in str(x).lower() else (3 if 'dell' in str(x).lower() else (2 if 'lenovo' in str(x).lower() else (1 if 'acer' in str(x).lower() else 0)))))
# cleaned_df['processor_brand_num'] = cleaned_df['processor_brand'].apply(lambda x: 1 if 'intel' in str(x).lower() else (0 if 'amd' in str(x).lower() else -1))


# cleaned_df['intel'] = 0
# cleaned_df['amd'] = 0    
# for x in cleaned_df['processor_brand']:
#     if x == 'intel':
#         cleaned_df.loc[cleaned_df['processor_brand'] == x, 'intel'] = 1
#     elif x == 'amd':
#         cleaned_df.loc[cleaned_df['processor_brand'] == x, 'amd'] = 1
    
# Making all columns numeric
for col in ['processor_gen', 'processor_segment', 'Graphic_card_memory', 'CPU_mark', 'ram_type']:
    cleaned_df[col] = cleaned_df[col].astype(str).str.replace(r'[a-zA-Z\s]', '', regex=True)



# Changing TB to GB for ssd storage column
cleaned_df['SSD_storage'] = cleaned_df['SSD_storage'].astype(str).str.replace(r'[T]', '000', regex=True)
cleaned_df['SSD_storage'] = cleaned_df['SSD_storage'].astype(str).str.replace(r'[a-zA-Z\s]', '', regex=True)

# Creating correlation dataframe and displaying correlations with target variable
correlation_df = cleaned_df[[
    'ram_type',
    'processor_gen',
    'processor_segment',
    'Graphic_card_memory',
    'CPU_mark',
    'Core',
    'threads',
    'display_inches',
    'ram_storage',
    'SSD_storage',
    'graphic_card_num',
    'CPU_mark_type',
    'CPU_performance_num',
    'price'
]]
correlation_df = correlation_df.apply(pd.to_numeric, errors='coerce')

correlations_without_target = correlation_df.drop(columns=['price']).corrwith(correlation_df['price']).sort_values(ascending=False)
print(correlations_without_target)

# Defining features and target variable
X = cleaned_df[[
    'ram_type',
    'processor_gen',
    'processor_segment',
    'Graphic_card_memory',
    'CPU_mark',
    'Core',
    'threads',
    'display_inches',
    'ram_storage',
    'SSD_storage',
    'graphic_card_num',
    'CPU_mark_type',
    'CPU_performance_num',
]]

y = cleaned_df['price']

# Convert X to float for training
X = X.apply(pd.to_numeric, errors='coerce')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the linear regression model and record predictions, uses MSE
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
y_pred_lr = list(map(int, model_lr.predict(X_test)))

# x axis generation for plotting later
index = []
for i in range(len(y_pred_lr)):
    index.append(i)

# Print score of linear regression model
model_lr_score = r2_score(y_test, y_pred_lr)
print(f"Linear Regression Model R^2 Score: {np.round(100 * model_lr_score, 1)}%") 
model_lr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
print(f"Linear Regression Model Root Mean Squared Error: {int(model_lr_rmse)} INR or {np.round(0.011 * model_lr_rmse, 2)} USD") 

# Train the SGD regressor model and record predictions
scaler = StandardScaler()
max_abs_train = np.max(np.abs(X_train), axis=0)
max_abs_test = np.max(np.abs(X_test), axis=0)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model_sgd = SGDRegressor()
model_sgd.fit(X_train_scaled, y_train)
y_pred_sgd = list(map(int, model_sgd.predict(X_test_scaled)))

# Print score of SGD regressor model
model_sgd_score = r2_score(y_test, y_pred_sgd)
print(f"SGD Regressor Model R^2 Score: {np.round(100 * model_sgd_score, 1)}%")
model_sgd_rmse = np.sqrt(mean_squared_error(y_test, y_pred_sgd))
print(f"SGD Regressor Model Root Mean Squared Error: {int(model_sgd_rmse)} INR or {np.round(0.011 * model_sgd_rmse, 2)} USD")

# Train the Support Vector Regressor model and record predictions
model_svr = SVR(kernel='linear', C=200.0)
model_svr.fit(X_train_scaled, y_train)
y_pred_svr = list(map(int, model_svr.predict(X_test_scaled)))

# Print score of Support Vector Regressor model
model_svr_score = r2_score(y_test, y_pred_svr)
print(f"Support Vector Regressor Model R^2 Score: {np.round(100 * model_svr_score, 1)}%")
model_svr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_svr))
print(f"Support Vector Regressor Model Root Mean Squared Error: {int(model_svr_rmse)} INR or {np.round(0.011 * model_svr_rmse, 2)} USD")

# Train the Lasso Regression model and record predictions
model_lasso = Lasso()
model_lasso.fit(X_train, y_train)
y_pred_lasso = list(map(int, model_lasso.predict(X_test)))

# Print score of Lasso Regression model
model_lasso_score = r2_score(y_test, y_pred_lasso)
print(f"Lasso Regression Model R^2 Score: {np.round(100 * model_lasso_score, 1)}%")
model_lasso_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
print(f"Lasso Regression Model Root Mean Squared Error: {int(model_lasso_rmse)} INR or {np.round(0.011 * model_lasso_rmse, 2)} USD")

# Sorting y_test and y_pred based on y_test values for better visualization on graph
for i in range(len(y_test)):
    for j in range(0, len(y_test) - i -1):
        if y_test.iloc[j] > y_test.iloc[j + 1]:
            y_test.iloc[j], y_test.iloc[j + 1] = y_test.iloc[j + 1], y_test.iloc[j]
            y_pred_lr[j], y_pred_lr[j + 1] = y_pred_lr[j + 1], y_pred_lr[j]
            y_pred_sgd[j], y_pred_sgd[j + 1] = y_pred_sgd[j + 1], y_pred_sgd[j]
            y_pred_svr[j], y_pred_svr[j + 1] = y_pred_svr[j + 1], y_pred_svr[j]
            y_pred_lasso[j], y_pred_lasso[j + 1] = y_pred_lasso[j + 1], y_pred_lasso[j]

# Plotting Linear Regression Results
m, c = np.polyfit(index, y_pred_lr, 1)
plt.scatter(index, y_test, color='blue', label='Actual Data')
plt.scatter(index, y_pred_lr, color='red', label='Predicted Data')
plt.plot(index, m*np.array(index) + c, color='green', label='Best Fit Line')
plt.xlabel('Test Sample Index')
plt.ylabel('Prices')
plt.title('Linear Regression')
plt.legend()
plt.show()

# # Printing Actual vs Predicted comparison for Linear Regression
# comparison_lr = np.column_stack((y_test, y_pred_lr)) 
# print("Actual vs Predicted Prices (Linear Regression):")
# print(comparison_lr)


# Plotting SGD Regressor Results
m, c = np.polyfit(index, y_pred_sgd, 1)
plt.scatter(index, y_test, color='blue', label='Actual Data')
plt.scatter(index, y_pred_sgd, color='red', label='Predicted Data')
plt.plot(index, m*np.array(index) + c, color='green', label='Best Fit Line')
plt.xlabel('Test Sample Index')
plt.ylabel('Prices')
plt.title('Stochastic Gradient Descent')
plt.legend()
plt.show()

# # Printing Actual vs Predicted comparison for SGD Regressor
# comparison_sgd = np.column_stack((y_test, y_pred_sgd)) 
# print("Actual vs Predicted Prices (SGD Regressor):")
# print(comparison_sgd)

# Plotting Support Vector Regressor Results
m, c = np.polyfit(index, y_pred_svr, 1)
plt.scatter(index, y_test, color='blue', label='Actual Data')
plt.scatter(index, y_pred_svr, color='red', label='Predicted Data')
plt.plot(index, m*np.array(index) + c, color='green', label='Best Fit Line')
plt.xlabel('Test Sample Index')
plt.ylabel('Prices')
plt.title('Support Vector Regression')
plt.legend()
plt.show()

# # Printing Actual vs Predicted comparison for Support Vector Regressor
# comparison_svr = np.column_stack((y_test, y_pred_svr))
# print("Actual vs Predicted Prices (Support Vector Regressor):")
# print(comparison_svr)

# Plotting Lasso Regression Results
m, c = np.polyfit(index, y_pred_lasso, 1)
plt.scatter(index, y_test, color='blue', label='Actual Data')
plt.scatter(index, y_pred_lasso, color='red', label='Predicted Data')
plt.plot(index, m*np.array(index) + c, color='green', label='Best Fit Line')
plt.xlabel('Test Sample Index')
plt.ylabel('Prices')
plt.title('Lasso Regression')
plt.legend()
plt.show()

# # Printing Actual vs Predicted comparison for Lasso Regression
# comparison_lasso = np.column_stack((y_test, y_pred_lasso))
# print("Actual vs Predicted Prices (Lasso Regression):")
# print(comparison_lasso)

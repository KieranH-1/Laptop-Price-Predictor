import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.discriminant_analysis import StandardScaler
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Read in dataset
df = pd.read_csv('laptop_cleaned_v2.csv')

# Cleaning null and 'other' values
cleaned_df = df.dropna()
for col in ['graphic_card_num', 'display_inches', 'SSD_storage', 'ram_type']:
    cleaned_df = cleaned_df[cleaned_df[col].astype(str).str.lower() != 'other']


# Making all columns numeric
for col in ['processor_gen', 'processor_segment', 'Graphic_card_memory', 'Core', 'graphic_card_num']:
    cleaned_df[col] = cleaned_df[col].astype(str).str.replace(r'[a-zA-Z\s]', '', regex=True)

# *** WORK IN PROGRESS *** Need to transfer certain letters to numbers representing the letters based on how expensive they are 
cleaned_df['CPU_mark'] = cleaned_df['CPU_mark'].astype(str).str.replace(r'[a-zA-Z\s]', '', regex=True)

# Changing TB to GB for ssd storage column
cleaned_df['SSD_storage'] = cleaned_df['SSD_storage'].astype(str).str.replace(r'[T]', '000', regex=True)
cleaned_df['SSD_storage'] = cleaned_df['SSD_storage'].astype(str).str.replace(r'[a-zA-Z\s]', '', regex=True)

X = cleaned_df[[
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
]]

y = cleaned_df['price']

# Convert X to float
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
print(f"Linear Regression Model R^2 Score: {model_lr_score}")  

# Train the SGD regressor model and record predictions
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model_sgd = SGDRegressor(loss='squared_error', penalty='l2', max_iter=1000, tol=1e-3, random_state=42)
model_sgd.fit(X_train_scaled, y_train)
y_pred_sgd = list(map(int, model_sgd.predict(X_test_scaled)))

# Print score of SGD regressor model
model_sgd_score = r2_score(y_test, y_pred_sgd)
print(f"SGD Regressor Model R^2 Score: {model_sgd_score}")

# Sorting y_test and y_pred based on y_test values for better visualization on graph
for i in range(len(y_test)):
    for j in range(0, len(y_test) - i -1):
        if y_test.iloc[j] > y_test.iloc[j + 1]:
            y_test.iloc[j], y_test.iloc[j + 1] = y_test.iloc[j + 1], y_test.iloc[j]
            y_pred_lr[j], y_pred_lr[j + 1] = y_pred_lr[j + 1], y_pred_lr[j]
            y_pred_sgd[j], y_pred_sgd[j + 1] = y_pred_sgd[j + 1], y_pred_sgd[j]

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

# Printing Actual vs Predicted comparison for Linear Regression
comparison_lr = np.column_stack((y_test, y_pred_lr)) 
print("Actual vs Predicted Prices (Linear Regression):")
print(comparison_lr)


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

# Printing Actual vs Predicted comparison for SGD Regressor
comparison_sgd = np.column_stack((y_test, y_pred_sgd)) 
print("Actual vs Predicted Prices (SGD Regressor):")
print(comparison_sgd)


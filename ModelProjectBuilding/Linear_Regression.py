#Building a linear regression model using the same data to predict the house price then compare the result with decision tree
#Linear regression study patterns by selecting the best formula from the data.

from sklearn.linear_model import LinearRegression
import pandas as pd

house_linear_model = LinearRegression()

house_data_file = ("first_house_price_project.csv")

house_data = pd.read_csv(house_data_file)

print(house_data.head())

#Cleaning data , handling missing values and duplicateds

print(house_data.info()) #Dataset information
print(house_data.isnull().sum()) #Misssing values
print(house_data.duplicated()) #Duplictated rows
print(house_data.describe()) #Numerical Summary of columns

"""
cleaned_house_data = house_data.copy() #We work on copy to avoid making changes in our original data
cols = [ "OverallQual",
    "GrLivArea_sqft",
    "TotalBsmtSF",
    "GarageCars",
    "GarageArea_sqft",
    "YearBuilt",
    "LotArea_sqft",
    "FullBath",
    "BedroomAbvGr"]

cleaned_house_data[cols] = cleaned_house_data[cols].fillna(cleaned_house_data[cols].median()) #fills the missing values with the median.

cleaned_house_data.isnull().sum()
"""
house_data.columns

house_features = [ "OverallQual",
    "GrLivArea_sqft",
    "TotalBsmtSF",
    "GarageCars",
    "GarageArea_sqft",
    "YearBuilt",
    "LotArea_sqft",
    "FullBath",
    "BedroomAbvGr"]

y = house_data.SalePrice     #target
X = house_data[house_features].dropna() #drops missing values
house_data.shape
y = y.loc[X.index] #keep matching the rows

print(LinearRegression)

house_linear_model.fit(X, y)
price_prediction = house_linear_model.predict(X)

result = pd.DataFrame({
    "Actual Price" : y,
    "predicted Price" : price_prediction
})


#MODEL TRAINING AND TESTING
from sklearn.model_selection import train_test_split
X_train, val_X, y_train, val_y = train_test_split(X, y)
house_linear_model.fit(X_train, y_train)
trained_prediction = house_linear_model.predict(val_X)

#MODEL EVALUATION Measuring how well the model performs
    #Avarage difference between actual values and predicted values
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(trained_prediction, val_y)
print("MAE: ",mae)

    #Average of the squared difference between predicted and actual values
from sklearn.metrics import mean_squared_error
mse = mean_squared_error(trained_prediction, val_y)
print("MSE ", mse)   #Squaring makes larger error to contribute more in the final answer.

    #Root mean squared error: returns the metrics to the original unit of the target
import numpy as np
rmse = np.sqrt(mse)
print("RMSE: ", rmse)

    #R-squared
from sklearn.metrics import r2_score
r2 = r2_score(trained_prediction, val_y)

    #pattern learnt by our model
house_linear_model.coef_
house_linear_model.intercept_
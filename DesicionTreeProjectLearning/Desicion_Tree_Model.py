#This is a House price predicting Model am building using Decision tree model
#Where the model splits data and learns pattern which helps it to predict SalesPrice
#The most important options determine the tree's depth. 
# Recall from the first lesson in this course that a tree's depth is a measure of how many splits it makes before coming to a prediction.


from sklearn.tree import DecisionTreeRegressor
house_price_model = DecisionTreeRegressor(random_state=42)
import pandas as pd

house_price_data_project = ("first_house_price_project.csv")
house_price_data = pd.read_csv(house_price_data_project)   #reads .csv files

first_five_rows = house_price_data.head()   #prints the first five rows
describe_data = house_price_data.describe() #prints data description i.e mean etc
print(first_five_rows)
print(describe_data)
house_price_data.columns  #shows the no. of columns with their column name


#Selecting the prediction target

y = house_price_data.SalePrice

#Selecting features to train our Model

house_price_features = [ "OverallQual",
    "GrLivArea_sqft",
    "TotalBsmtSF",
    "GarageCars",
    "GarageArea_sqft",
    "YearBuilt",
    "LotArea_sqft",
    "FullBath",
    "BedroomAbvGr"]
X = house_price_data[house_price_features]

X.describe()

print(DecisionTreeRegressor)
#Before cleaning data
house_price_model.fit(X, y)

X.shape
y.shape
print(X.dtypes)
print(X.isnull().sum())
print(X.head())
X.dropna() #drops missing values
y = y.loc[X.index] #keep matching the rows

#After cleaning data
house_price_model.fit(X, y)

#Making prediction

price_prediction = house_price_model.predict(X)

house_price = y.head() #prints first five predicted prices

#val_mae = mean_absolute_error(price_prediction, y)  #before doing selection of data to train and test
#Arraging the result output

result = pd.DataFrame({
    "Actual price" : y,
    "Predicted price" : price_prediction
})

#MODEL VALIDATION
#Validation is checking how well the decision tree generalises to unseen data

from sklearn.model_selection import train_test_split

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=42)

house_price_model.fit(train_X, train_y)

predictions = house_price_model.predict(val_X)

results = pd.DataFrame({
    "Actual price" : val_y,
    "Predicted price" : predictions
})

results = result.reset_index(drop=True) #drops the row index as per the .csv file.

#CALCULATING MAE IN VALIDATION DATA
#This is the difference between the actual and the predicted data (in average)
from sklearn.metrics import mean_absolute_error

val_mae = mean_absolute_error(predictions, val_y)

#UNDERFITTING AND OVERFITTING
#Underfitting is when the model fails to learn/capture specific pattern well resulting to poor predictons.
#Overfitting is when the model learn to specific patterns then fails to generalise well with untrained data(the has memorized specific patterns)


def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):  #Function to get mae
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=42)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return (mae)

house_max_leaf_nodes = [5,25,50,100,500]   #We compare mae using loops to find ideal tree size from the house_max_tree_nodes

scores = {leaf_size: get_mae(leaf_size, train_X, val_X, train_y, val_y) for leaf_size in house_max_leaf_nodes}
best_tree_size = min(scores, key=scores.get) #scores.get compares scores then returns the min key

final_house_model = DecisionTreeRegressor(max_leaf_nodes = best_tree_size) #New model with the best max leaf nodes
final_house_model.fit(X, y)


#RANDOM FOREST
#The random forest uses many trees, and it makes a prediction by averaging the predictions of each component tree.

from sklearn.ensemble import RandomForestRegressor

forest_model = RandomForestRegressor(random_state=42)

forest_model.fit(train_X, train_y)
price_prediction = forest_model.predict(val_X)

forest_mae = mean_absolute_error(val_y, price_prediction)

print("Validation MAE for Random Forest Model: {}".format(forest_mae))
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

HERE = Path(__file__).parent

df=pd.read_csv(HERE / "Data_cleaned.csv")

X_train, X_test, y_train, y_test = train_test_split(df.drop('price', axis=1).query("bed<=7 and bath<=7")[['city','state','status','bed','bath','house_size','num_years','acre_lot']], df.query("bed<=7 and bath<=7")['price'],
                                                    test_size=0.3, random_state=42)
del df
model = CatBoostRegressor(learning_rate=0.14,l2_leaf_reg=8,iterations=1400,depth=12,random_seed=903,thread_count=-1,task_type="GPU")
model.fit(X_train,y_train,cat_features=['city','state','status'])
predictions = model.predict(X_test)
Rmse = (mean_squared_error(y_test, predictions))**0.5
print("RMSE: ", Rmse)
Mae = mean_absolute_error(y_test, predictions)
print("MAE: ", Mae)
Mdae = median_absolute_error(y_test, predictions)
print("MDAE: ", Mdae)
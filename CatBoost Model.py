from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

HERE = Path(__file__).parent

df=pd.read_csv(HERE / "Data_cleaned.csv")
X_train, X_test, y_train, y_test = train_test_split(df.drop('price', axis=1).query("bed<=30 and bath<=30")[['city','state','status','bed','bath','house_size','num_years']], df.query("bed<=30 and bath<=30")['price'], 
                                                    test_size=0.3, random_state=42)
del df
#Parameter meanings: iterations: how many cycles of learning do we go through? learning rate: how strongly do we correct from the predicted value? Depth: How many splits do we have? l2_leaf_reg: should we split the leaf
params = {
    'iterations': [1050, 1100, 1200, 1300, 1400],
    'learning_rate': [0.06,0.08,0.01,0.12,0.14],
    'depth': [8, 9, 10, 11, 12],
    'l2_leaf_reg': [5, 6, 7, 8, 9]
}
model = CatBoostRegressor(random_seed=23,thread_count=-1,task_type="GPU")
grid_search = RandomizedSearchCV(model, params, cv=3, scoring='neg_mean_absolute_error', n_jobs=1, verbose=3, n_iter=100, random_state=174)
grid_search.fit(X_train, y_train, cat_features=['city','state','status'])
print("Best parameters found: ", grid_search.best_params_)
print("Best score found: ", grid_search.best_score_)
predictions = grid_search.predict(X_test)
MAE = mean_absolute_error(y_test, predictions)
print("MDAE: ", MAE)
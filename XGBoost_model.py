import xgboost as xgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from pathlib import Path

HERE = Path(__file__).parent

df=pd.read_csv(HERE / "Data_cleaned.csv")
for col in ["city", "state", "status"]:
    df[col] = df[col].astype("category")

X_train, X_test, y_train, y_test = train_test_split(df.drop('price', axis=1).query("bed<=7 and bath<=7")[['city','state','status','bed','bath','house_size','num_years','acre_lot']], df.query("bed<=7 and bath<=7")['price'],
                                                    test_size=0.3, random_state=42)
del df
parameters= {'n_estimators':[2400,2500,2600],
             'reg_lambda':[75,80,85],
             'max_depth':[8,9,10,11,12],
             'learning_rate':[0.025,0.05,0.075,0.1],
             'subsample':[0.8,0.9,1],
             'min_child_weight':[7,8,9,10,11]}
XG_Model=xgb.XGBRegressor(random_state=63,device='cuda',enable_categorical=True)
RNG_search=RandomizedSearchCV(XG_Model,parameters,cv=3,n_iter=500,verbose=3,random_state=567,scoring='neg_mean_squared_error')
RNG_search.fit(X_train,y_train)
print(f'Best_parameters:{RNG_search.best_params_}')
print(f'Best_score:{RNG_search.best_score_}')

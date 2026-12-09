import xgboost as xgb
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error
from pathlib import Path

HERE = Path(__file__).parent

df=pd.read_csv(HERE / "Data_cleaned.csv")
for col in ["city", "state", "status"]:
    df[col] = df[col].astype("category")

X_train, X_test, y_train, y_test = train_test_split(df.drop('price', axis=1).query("bed<=7 and bath<=7")[['city','state','status','bed','bath','house_size','num_years','acre_lot']], df.query("bed<=7 and bath<=7")['price'],
                                                    test_size=0.3, random_state=42)
del df
Final_XGModel=xgb.XGBRegressor(enable_categorical=True,device='cuda',
                               learning_rate=0.05,max_depth=8,
                               min_child_weight=11,n_estimators=2400,
                               reg_lambda=85,subsample=1)
Final_XGModel.fit(X_train,y_train)
predicted_y=Final_XGModel.predict(X_test)
RMSE=np.sqrt(mean_squared_error(y_test,predicted_y))
print(f"RMSE: {RMSE}")
MAE=mean_absolute_error(y_test,predicted_y)
print(f"MAE: {MAE}")
MdAE=median_absolute_error(y_test,predicted_y)
print(f"MdAE: {MdAE}")
percentage_errors = (
    np.abs(np.asarray(y_test) - np.asarray(predicted_y))
    / np.asarray(y_test)
) * 100
print(f"MAPE: {np.mean(percentage_errors):.2f}%")
print(f"MdAPE: {np.median(percentage_errors):.2f}%")
all_errors=np.abs(np.asarray(y_test) - np.asarray(predicted_y))
quantiles=[0.1,0.25,0.75,0.95]
error_dist=[]
for q in quantiles:
    error_dist.append(np.quantile(all_errors,q))
print(f"0.1,0.25,0.75,0.95 quantile error:{error_dist}")
Final_XGModel.save_model(str(HERE / "XGB_House_Regression.ubj"))
print(f"Saved to {HERE / 'XGB_House_Regression.ubj'} ({(HERE / 'XGB_House_Regression.ubj').stat().st_size:,} bytes)")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
import joblib
from pathlib import Path

HERE = Path(__file__).parent

df = pd.read_csv(HERE / "Data_cleaned.csv")
df["city_state"] = df["city"] + ", " + df["state"]   # "Springfield" exists in many states

categorical = ["state", "status", "city_state"]
numeric = ["bed", "bath", "house_size", "num_years", "acre_lot"]

X_train, X_test, y_train, y_test = train_test_split(
    df[categorical + numeric], df["price"], test_size=0.3, random_state=42
)

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numeric),
])

model = make_pipeline(prep, Ridge(alpha=10))
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("MAE ", mean_absolute_error(y_test, pred))
print("MdAE", median_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))

joblib.dump(model, HERE / "linear_onehot.joblib")                  
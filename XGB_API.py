from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
import pandas as pd
import xgboost as xgb
from pathlib import Path

HERE = Path(__file__).parent

app = FastAPI()

model = xgb.XGBRegressor()
model.load_model(str(HERE / "XGB_House_Regression.ubj"))
print("Model loaded successfully")

#Attributes for each house(in order)
class HouseData(BaseModel):
    city: str
    state: str
    status: str
    bed: int
    bath: int
    house_size: float
    num_years: float
    acre_lot: float

class PricePrediction(BaseModel):
    predicted_price: float
    
@app.get("/health")
def health_check():
    return {"status": "API is running"}

@app.post("/predict", response_model=PricePrediction)
def predict_price(data: HouseData):
    if data.bed < 0 or data.bath < 0 or data.num_years < 0 or data.house_size < 0 or data.acre_lot < 0:
        raise HTTPException(status_code=400, detail="Invalid input: Negative values are not allowed.")
    
    # Convert the input data to a DataFrame: Use model_dump to get the feature names and values from the HouseData object. Use [] so that the values are in a list and can be converted to a DataFrame with one row.
    df = pd.DataFrame([data.model_dump()])

    #Convert categorical columns to category type
    for col in ["city", "state", "status"]:
        df[col] = df[col].astype("category")

    # Make predictions using the loaded model
    prediction = model.predict(df)

    # Return the predicted price
    return {"predicted_price": float(prediction[0])}
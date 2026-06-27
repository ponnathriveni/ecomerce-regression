
from fastapi import FastAPI, Body, HTTPException
import pandas as pd
import joblib

app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")


@app.get("/")
def home():
    return {"message": "Linear Regression API is Running"}


@app.post("/predict")
def predict(data: dict = Body(...)):
    try:
        # Convert JSON to DataFrame
        input_df = pd.DataFrame([data])

        # Predict
        prediction = model.predict(input_df)

        return {
            "Predicted_Lifetime_Value": float(prediction[0])
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
from pathlib import Path
import uvicorn

app = FastAPI(title="Airbnb Price Predictor API")

# 1. Загружаб модель при старте
MODEL_PATH = Path("/app/model/model.pkl")
model = None

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print("Модель загружена")
    else:
        print("Модель не найдена")

# 2. Описываю, какие данные жду в JSON запросе
class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

# 3. Эндпоинт для проверки работы (Healthcheck)
@app.get("/")
def read_root():
    return {"status": "ok", "model_loaded": model is not None}

# 4. Эндпоинт для предсказания
@app.post("/predict")
def predict(features: ListingFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")
    
    # Превращаю входные данные в DataFrame (как ожидает пайплайн)
    input_data = pd.DataFrame([features.dict()])
    
    try:
        # Делаю предсказание
        prediction = model.predict(input_data)[0]
        return {"predicted_price": round(float(prediction), 2)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Для запуска через python src/api.py
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
import os
import pandas as pd
import boto3
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def main():
    print("Обучение в Docker")
    
    # 1. Беру настройки S3 из переменных окружения
    s3_endpoint = os.getenv("S3_ENDPOINT", "https://storage.yandexcloud.net")
    s3_bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    s3_key = os.getenv("S3_KEY", "prepared/listings.csv")
    
    aws_key = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY")
    
    if not aws_key or not aws_secret:
        raise ValueError("Не заданы AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY!")

    # 2. Читаю данные из S3
    print(f"Читаю данные из {s3_bucket}/{s3_key}...")
    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=aws_key,
        aws_secret_access_key=aws_secret,
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=s3_bucket, Key=s3_key)
    df = pd.read_csv(response["Body"])
    
    # 3. Разделяю данные
    X = df.drop(columns=['price', 'listing_id', 'snapshot_date'])
    y = df['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Собираю Pipeline
    numeric_features = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights']
    categorical_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    # 5. Обучаю модель
    print("Обучаю модель...")
    pipeline.fit(X_train, y_train)
    
    # 6. Оцениваю качество
    y_pred = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"R2: {r2_score(y_test, y_pred):.3f}")
    
    # 7. Сохраняю модель в папку /app/model (внутри контейнера)
    output_dir = Path("/app/model")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "model.pkl"
    
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
        
    print(f"Модель успешно сохранена в {model_path}")

if __name__ == "__main__":
    main()
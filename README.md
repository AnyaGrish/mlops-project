# Airbnb MLOps

Курсовой проект ML/DLOps по предсказанию цены на жилье. 

Данные: Inside Airbnb. 

Задача: чтение CSV из S3, обучение модели и создание API для предсказаний.

## Структура проекта
- `01_read_data.ipynb` — ноутбук с функциями чтения данных из S3.
- `02_pipeline.ipynb` — ноутбук с созданием sklearn Pipeline и обучением модели.
- `src/train.py` — скрипт для обучения модели внутри Docker.
- `src/api.py` — FastAPI приложение для получения предсказаний.
- `Dockerfile.train` — инструкция для сборки контейнера обучения.
- `Dockerfile.api` — инструкция для сборки контейнера API.
- `compose.yaml` — файл для запуска обоих контейнеров.

## Настройка S3
Для работы скриптов и Docker-контейнеров необходимо задать переменные окружения. В корне проекта создала файл `.env` и прописала в нем:

```
S3_ENDPOINT=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
AWS_ACCESS_KEY_ID=свой_ключ
AWS_SECRET_ACCESS_KEY=свой_секретный_ключ
AWS_DEFAULT_REGION=ru-central1
```
## Docker
Запуск обучения и API:
1. Создала файл `.env` с ключами:
   AWS_ACCESS_KEY_ID=...
   AWS_SECRET_ACCESS_KEY=...
2. Запустила: `docker compose up --build`
3. API будет доступен по адресу `http://localhost:8000`.

### Пример запроса к API (предсказание цены)
```
curl -X POST http://localhost:8000/predict \ 
-H "Content-Type: application/json" \
-d '{
  "latitude": 51.5111,
  "longitude": -0.1982,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1.0,
  "beds": 1.0,
  "minimum_nights": 4.0,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}'
```

Ответ API:

{"predicted_price":240.93}%

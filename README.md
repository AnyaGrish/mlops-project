# mlops-project
Курсовой проект ML/DLOps. 
Данные: Inside Airbnb. 
Задача: чтение CSV из S3.

## Структура
- `01_read_data.ipynb` — ноутбук с функциями чтения данных из S3.
### Переменные окружения (S3)
Для работы скриптов и Docker-контейнеров необходимо задать переменные окружения с доступами к S3 (Яндекс Облако):

- `S3_ENDPOINT` — адрес хранилища (например, `https://storage.yandexcloud.net`)
- `S3_BUCKET` — имя бакета (например, `mlops26-course-bucket`)
- `S3_KEY` — путь к файлу в бакете (например, `prepared/listings.csv`)
- `AWS_ACCESS_KEY_ID` — идентификатор ключа доступа (KEY_ID)
- `AWS_SECRET_ACCESS_KEY` — секретный ключ (ACCESS_KEY)
- `AWS_DEFAULT_REGION` — регион (например, `ru-central1`)

## Docker
Запуск обучения и API:
1. Создайте файл `.env` с ключами:
   AWS_ACCESS_KEY_ID=...
   AWS_SECRET_ACCESS_KEY=...
2. Запустите: `docker compose up --build`
3. API будет доступен по адресу `http://localhost:8000`.

### Пример запроса к API (предсказание цены)
```bash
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

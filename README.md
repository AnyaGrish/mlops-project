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


## Д32. MLflow, тесты, CI и Streamlit

### 1. MLflow — `03_mlflow.ipynb`

Ноутбук переиспользует логику обучения Pipeline из Д31 и логирует эксперименты через MLflow (локально, без отдельного сервера).

**Как запустить:**
1. Убедиться, что в папке с ноутбуком лежит `listings.csv` (локальная копия данных).
2. Установить зависимости:
   ```bash
   pip install -r requirements.txt
Выполнить все ячейки ноутбука сверху вниз.

Что делает ноутбук:

- Настраивает MLflow на локальное хранилище (sqlite:///mlflow.db).
- Обучает Pipeline (предобработка + RandomForestRegressor) с разными гиперпараметрами.
- Логирует параметры (n_estimators, max_depth, model_type), метрики (mae, r2) и сохраняет Pipeline как артефакт запуска.
- Выводит сравнение запусков через mlflow.search_runs().

2. Тесты — tests/test_pipeline.py
Тесты запускаются локально без S3, без полного обучения и без Docker.

Как запустить:

bash
pip install -r requirements.txt
pip install pytest httpx
pytest -v

Что проверяется:
- test_data_preparation_small — подготовка данных на небольшом синтетическом наборе.
- test_pipeline_predictions_count — преобразования и количество предсказаний Pipeline.
- test_pipeline_save_load — сохранение/загрузка Pipeline с совпадением предсказаний.
- test_predict_endpoint — POST /predict через FastAPI TestClient с заглушкой модели (без реального model.pkl и без Docker).

3. CI — GitHub Actions
Workflow: .github/workflows/tests.yml.

Запускается при push и pull_request в main. Устанавливает Python и зависимости, запускает pytest -v. Не требует Docker, S3-секретов, MLflow-сервера или полного обучения модели.

Статус запусков доступен на вкладке Actions в GitHub.

4. Streamlit — app.py
Локальный интерфейс для анализа результатов инференса.

Как запустить:

bash
pip install -r requirements.txt
python -m streamlit run app.py
Что делает приложение:

Загружает CSV с предсказаниями (ожидается колонка predicted_price, prediction или price).

Показывает количество объектов, среднее и медиану предсказаний.

Выводит распределение предсказаний и описательные статистики.

Строит минимум две визуализации: гистограмму распределения предсказаний и scatter-plot двух числовых признаков.

Сравнивает базовую и новую выборки по распределению предсказаний (сравнительная гистограмма и таблица средних/медиан).

Примеры CSV для проверки:

sample_base.csv — базовая выборка.

sample_new.csv — новая выборка.

Загрузить sample_new.csv в левую колонку «Новая выборка», sample_base.csv — в правую «Базовая выборка».

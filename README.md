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

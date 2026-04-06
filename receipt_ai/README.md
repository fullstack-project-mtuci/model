# Receipt AI Service

Сервис распознавания чеков на базе Donut (Transformers + PyTorch). Принимает изображения чеков, выполняет инференс, парсит вывод модели и возвращает нормализованный JSON‑draft для формы расхода.

## Возможности

- FastAPI API с эндпоинтами `/health`, `/api/v1/receipts/recognize`, `/api/v1/receipts/{id}/retry`.
- Предобработка и валидация изображений (размер, формат, разрешение).
- Инференс модели `naver-clova-ix/donut-base-finetuned-cord-v2` (OCR-free).
- Постобработка и нормализация полей: `vendor_name`, `purchase_date`, `total_amount`, `currency`, `tax_amount`, `items`.
- Сохранение raw-предсказания и технической метаинформации.
- Юнит-тесты (API, parser, postprocessing) и Dockerfile.

## Структура

```
receipt_ai/
  app/
    main.py
    api/
      routes.py
      schemas.py
      deps.py
    core/
      config.py
      logging.py
    services/
      donut_service.py
      preprocessing.py
      postprocessing.py
      parser.py
      exceptions.py
    adapters/
      storage_adapter.py
    tests/
      test_api.py
      test_parser.py
      test_postprocessing.py
  requirements.txt
  .env.example
  Dockerfile
```

## Быстрый старт

```bash
cd receipt_ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # при необходимости изменить значения
uvicorn app.main:app --reload
```

Сервис будет доступен на `http://127.0.0.1:8000`. Swagger UI: `http://127.0.0.1:8000/docs`.

## Конфигурация

| Переменная | Значение по умолчанию | Описание |
|------------|-----------------------|----------|
| `MODEL_NAME` | `naver-clova-ix/donut-base-finetuned-cord-v2` | Чекпоинт Donut |
| `DEVICE` | `cpu` | Устройство PyTorch (`cpu` / `cuda`) |
| `MAX_FILE_SIZE_MB` | `10` | Максимальный размер загружаемого файла |
| `MIN_DIMENSION_PX` | `600` | Минимальная длина большей стороны изображения |
| `STORAGE_DIR` | `storage/receipts` | Каталог для сохранения файлов чеков |
| `INFERENCE_TIMEOUT_SECONDS` | `45` | Таймаут инференса |
| `MAX_GENERATION_LENGTH` | `512` | Максимальная длина генерации Donut |
| `TASK_PROMPT` | `<s_cord-v2>` | Промпт декодера Donut |
| `LOG_LEVEL` | `INFO` | Уровень логирования |
| `LOAD_MODEL_ON_STARTUP` | `true` | Загружать модель при старте приложения |
| `MOCK_MODEL` | `false` | Включить лёгкий мок вместо настоящей модели (удобно для тестов) |
| `ENVIRONMENT` | `development` | Отображается в /health |

## Использование API

### `POST /api/v1/receipts/recognize`
Загрузка файла (form-data поле `file`). Возвращает `receipt_id`, нормализованный `draft`, `raw_prediction` и метаданные.

### `POST /api/v1/receipts/{receipt_id}/retry`
Повторно обрабатывает ранее сохранённый чек по идентификатору.

### `GET /health`
Проверка готовности сервиса.

## Тестирование

```bash
cd receipt_ai
pytest
```

Юнит-тесты используют моковую модель, поэтому не требуют скачивания чекпоинта.

## Docker

```bash
cd receipt_ai
docker build -t receipt-ai .
docker run -p 8000:8000 --env-file .env receipt-ai
```

Для продакшн-окружения укажите корректные переменные окружения и объёмный диск для `STORAGE_DIR` / Hugging Face cache.

## Примечания по зависимостям

- В `requirements.txt` явно добавлены `sentencepiece` (для токенизатора Donut) и `numpy<2`, т.к. текущие сборки PyTorch и sentencepiece ещё не совместимы с NumPy 2.x. Если обновляете зависимости, убедитесь, что установленная версия NumPy поддерживается установленными бинарями PyTorch.

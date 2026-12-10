# REST API классификации текста

FastAPI-сервис классифицирует обращения пользователей по четырём направлениям:
тональность (`sentiment`), тематика (`topic`), тип обращения (`type`) и срочность
(`urgency`). Можно получить как отдельное предсказание, так и все четыре результата
одним запросом.

Готовые модели находятся в `models/` и загружаются один раз при запуске приложения.
Если отсутствует или не загружается хотя бы одна модель, приложение не запускается.
Обучение моделей для работы API не требуется.

```text
api-models/
├── app.py
├── test_app.py
├── requirements.txt
├── README.md
└── models/
    ├── sentiment_tfidf.joblib
    ├── topic_tfidf.joblib
    ├── type_tfidf.joblib
    └── urgency_tfidf.joblib
```

## Установка и запуск

### Docker Compose

Запустите Docker Desktop в режиме Linux-контейнеров. В Linux подойдёт
Docker Engine с плагином Compose. Из каталога `api-models` выполните:

```bash
docker compose up --build
```

Фронтенд доступен по адресу [http://localhost:8000](http://localhost:8000),
а проверка готовности API — по адресу
[http://localhost:8000/health](http://localhost:8000/health).
FastAPI отдаёт страницу и обслуживает её запросы к API на том же порту.
Обученные модели включены в образ и загружаются при запуске приложения.

Если порт 8000 занят, укажите другой через переменную окружения `APP_PORT`
или файл `.env` рядом с `docker-compose.yml`, например `APP_PORT=8001`.
Для фонового запуска добавьте `-d`. Остановить контейнер и убрать его сеть
можно командой `docker compose down`.

### Запуск с Python

Требуется Python 3.11 или новее. Команды выполняются из каталога `api-models`.

```bash
python -m venv .venv
```

Активация окружения в Linux/macOS: `source .venv/bin/activate`.

Активация в PowerShell: `.venv\Scripts\Activate.ps1`.

Установка зависимостей и запуск:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Для остановки нажмите `Ctrl+C`. Автоматические страницы OpenAPI отключены.

## Эндпоинты

Помимо страницы `GET /`, приложение предоставляет 11 маршрутов API:

| Метод | Путь | Результат |
| --- | --- | --- |
| POST | `/classify` | Все четыре результата классификации |
| POST | `/sentiment` | Тональность |
| POST | `/topic` | Тематика |
| POST | `/type` | Тип обращения |
| POST | `/urgency` | Срочность |
| GET | `/categories` | Все категории, сгруппированные по направлению |
| GET | `/sentiment/labels` | Категории тональности |
| GET | `/topic/labels` | Категории тематики |
| GET | `/type/labels` | Категории типа обращения |
| GET | `/urgency/labels` | Категории срочности |
| GET | `/health` | Проверка доступности API |

### Полная классификация

`POST /classify` принимает JSON с обязательным строковым полем `text`:

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"Не могу оплатить заказ, помогите решить проблему"}'
```

Пример фактического ответа обученных моделей:

```json
{
  "sentiment": {
    "category": 2,
    "label": "Негативный",
    "confidence": 0.48836612307971267,
    "confidence_percent": 48.84,
    "probabilities": [
      {"category": 2, "label": "Негативный", "probability_percent": 48.84},
      {"category": 0, "label": "Нейтральный", "probability_percent": 39.48},
      {"category": 1, "label": "Позитивный", "probability_percent": 11.68}
    ]
  },
  "topic": {
    "category": 3,
    "label": "Оплата",
    "confidence": 0.9023189740170361,
    "confidence_percent": 90.23,
    "probabilities": [
      {"category": 3, "label": "Оплата", "probability_percent": 90.23},
      {"category": 2, "label": "Заказ", "probability_percent": 4.85},
      {"category": 4, "label": "Возврат", "probability_percent": 1.8},
      {"category": 0, "label": "Аккаунт", "probability_percent": 1.57},
      {"category": 1, "label": "Доставка", "probability_percent": 1.55}
    ]
  },
  "type": {
    "category": 2,
    "label": "Вопрос",
    "confidence": 0.5647207631605953,
    "confidence_percent": 56.47,
    "probabilities": [
      {"category": 2, "label": "Вопрос", "probability_percent": 56.47},
      {"category": 1, "label": "Жалоба", "probability_percent": 27.07},
      {"category": 0, "label": "Ошибка", "probability_percent": 9.22},
      {"category": 3, "label": "Благодарность", "probability_percent": 7.24}
    ]
  },
  "urgency": {
    "category": 1,
    "label": "Средняя",
    "confidence": 0.5011975818135335,
    "confidence_percent": 50.12,
    "probabilities": [
      {"category": 1, "label": "Средняя", "probability_percent": 50.12},
      {"category": 0, "label": "Маленькая", "probability_percent": 26.18},
      {"category": 2, "label": "Высокая", "probability_percent": 23.7}
    ]
  }
}
```

Если любая модель завершает предсказание с ошибкой, весь запрос получает HTTP 500;
частичный результат не возвращается.

### Отдельная классификация

Маршруты `POST /sentiment`, `/topic`, `/type` и `/urgency` принимают то же тело:

```bash
curl -X POST http://127.0.0.1:8000/topic \
  -H "Content-Type: application/json" \
  -d '{"text":"Не могу оплатить заказ"}'
```

Ответ содержит идентификатор, название и вероятность выбранного класса, а также
распределение вероятностей всех классов направления:

```json
{
  "category": 3,
  "label": "Оплата",
  "confidence": 0.9023189740170361,
  "confidence_percent": 90.23,
  "probabilities": [
    {"category": 3, "label": "Оплата", "probability_percent": 90.23},
    {"category": 2, "label": "Заказ", "probability_percent": 4.85},
    {"category": 4, "label": "Возврат", "probability_percent": 1.8},
    {"category": 0, "label": "Аккаунт", "probability_percent": 1.57},
    {"category": 1, "label": "Доставка", "probability_percent": 1.55}
  ]
}
```

Поля ответа:

- `confidence` — исходная вероятность выбранного класса в диапазоне от 0 до 1;
- `confidence_percent` — та же вероятность в процентах, округлённая до двух знаков;
- `probabilities` — все классы модели по убыванию вероятности;
- `probability_percent` — вероятность конкретного класса в процентах.

Вероятности вычисляются отдельно каждой из четырёх моделей. Сумма значений
`probability_percent` в рамках одного направления приблизительно равна 100%; небольшое
отклонение возможно из-за округления до двух знаков.

Вероятностная оценка отражает уверенность модели, но не является гарантией правильной
классификации.

### Категории

`GET /categories` возвращает полный справочник из 15 категорий:

```bash
curl http://127.0.0.1:8000/categories
```

```json
{
  "sentiment": [
    {"category": 0, "label": "Нейтральный"},
    {"category": 1, "label": "Позитивный"},
    {"category": 2, "label": "Негативный"}
  ],
  "topic": [
    {"category": 0, "label": "Аккаунт"},
    {"category": 1, "label": "Доставка"},
    {"category": 2, "label": "Заказ"},
    {"category": 3, "label": "Оплата"},
    {"category": 4, "label": "Возврат"}
  ],
  "type": [
    {"category": 0, "label": "Ошибка"},
    {"category": 1, "label": "Жалоба"},
    {"category": 2, "label": "Вопрос"},
    {"category": 3, "label": "Благодарность"}
  ],
  "urgency": [
    {"category": 0, "label": "Маленькая"},
    {"category": 1, "label": "Средняя"},
    {"category": 2, "label": "Высокая"}
  ]
}
```

Маршруты `GET /<направление>/labels` возвращают соответствующий массив из этого
справочника. Получение категорий не запускает классификацию и не загружает модели
повторно.

### Проверка доступности

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

## Валидация и HTTP-статусы

Перед классификацией пробелы по краям текста удаляются. Значение должно быть строкой
длиной от 1 до 10 000 символов после удаления пробелов.

| Статус | Значение |
| --- | --- |
| 200 | Запрос успешно обработан |
| 422 | Нет поля `text`, значение не является строкой, текст пуст или длиннее 10 000 символов |
| 500 | Внутренняя ошибка модели; технические подробности записываются только в журнал сервера |

Пример проверки валидации:

```bash
curl -i -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"   "}'
```

## Тестирование

Тесты используют `pytest`, `FastAPI TestClient` и реальные обученные модели.
Внутренняя ошибка модели проверяется отдельно с имитацией сбоя.

```bash
python -m pytest -v
```

Проверяются новые вероятностные поля, полнота и сортировка распределений, диапазоны
и сумма процентов, выбор максимума по неокруглённой вероятности, соответствие
агрегированного ответа отдельным предсказаниям, все ограничения входных данных,
полный справочник категорий, безопасная обработка ошибки модели, прежние маршруты
категорий и `/health`.

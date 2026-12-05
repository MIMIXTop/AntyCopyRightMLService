[English version](README.en.md)

# AntiCopyRightMLService

Микросервис анализа текстов для поиска семантически и структурно похожих
фрагментов в студенческих работах. Сервис принимает документы с разделами,
обрабатывает их с помощью spaCy и возвращает JSON-отчёт с инвентаризацией
документов, сравнением разделов и сводными метриками.

Сервис рассчитан на работу как часть экосистемы **AntyCopyRight** и может
вызываться агентом или другим HTTP-клиентом.

## Возможности

- сравнение одноимённых разделов нескольких документов;
- лемматизация и синтаксический анализ русскоязычного текста через spaCy;
- векторно-структурное сравнение предложений и деревьев зависимостей;
- ускоренный анализ через C++-расширение `binds`;
- фильтрация разделов по заголовкам и ограничение числа документов;
- получение HTML-подсветки совпадающих фрагментов из PostgreSQL;
- HTTP API на FastAPI с автоматически доступной Swagger-документацией.

## Требования

- Python 3.13 или новее;
- [uv](https://docs.astral.sh/uv/);
- PostgreSQL — нужен для инициализации приложения и эндпоинта
  `/fragments_analysis`;
- модель spaCy `ru_core_news_sm`;
- компилятор C++ и инструменты сборки, если требуется пересобирать
  расширение `binds`.

## Установка

```bash
git clone https://github.com/MIMIXTop/AntyCopyRightMLService.git
cd AntyCopyRightMLService
uv sync
uv run python -m spacy download ru_core_news_sm
```

Создайте файл `.env` в корне проекта. Значения должны соответствовать
доступному PostgreSQL:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_USER=postgres
DB_PASSWORD=change-me
DB_NAME=anticopyright
```

## Запуск

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

После запуска доступны:

- Swagger UI: <http://localhost:8000/docs>
- OpenAPI JSON: <http://localhost:8000/openapi.json>

Проверка состояния:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

## HTTP API

### `POST /analysis`

Основной эндпоинт анализа. Тело запроса должно быть объектом с полями
`documents` и `options`; именно этот формат соответствует модели
`AnalysisRequest` текущего HTTP-маршрута.

Документ содержит идентификатор и список разделов:

```json
{
  "documents": [
    {
      "id": "doc-1",
      "text": [
        {
          "title": "Введение",
          "text": "Текст первого раздела работы."
        },
        {
          "title": "Заключение",
          "text": "Текст заключительного раздела."
        }
      ]
    },
    {
      "id": "doc-2",
      "text": [
        {
          "title": "Введение",
          "text": "Текст второго документа."
        }
      ]
    }
  ],
  "options": {
    "strict_titles": false,
    "titles": ["Введение"],
    "document_limit": 7,
    "min_document_similarity": 0.0,
    "min_fragment_similarity": 0.55,
    "top_document_pairs": null,
    "top_fragments_per_pair": 10,
    "include_segment_embeddings": false,
    "include_document_embeddings": false
  }
}
```

Пример запроса:

```bash
curl -X POST http://localhost:8000/analysis \
  -H 'Content-Type: application/json' \
  --data @sample_request.json
```

Параметры `options`:

| Поле | По умолчанию | Назначение |
| --- | ---: | --- |
| `strict_titles` | `false` | Не применять встроенные алиасы заголовков |
| `titles` | `null` | Анализировать только указанные заголовки |
| `document_limit` | `7` | Максимальное число документов; `null` — без ограничения |
| `min_document_similarity` | `0.0` | Нижний порог сходства документов |
| `min_fragment_similarity` | `0.55` | Нижний порог сходства фрагментов |
| `top_document_pairs` | `null` | Ограничение числа пар документов |
| `top_fragments_per_pair` | `10` | Число фрагментов на пару документов |
| `include_segment_embeddings` | `false` | Включать embeddings сегментов |
| `include_document_embeddings` | `false` | Включать embeddings документов |

Ответ содержит `document_inventory`, `section_inventory`,
`skipped_sections`, `section_summaries`, `document_pair_summaries` и
`overall_summary`, а также служебные поля `documents`, `fragments`,
`comparable_sections`, `document_limit` и `worker_count`. Если повторяющихся
разделов недостаточно, сводка будет `null`, а причина будет указана в поле
`message`.

В текущей реализации анализа применяются `strict_titles`, `titles` и
`document_limit`. Остальные поля `options` входят в модель запроса для
расширения API и пока не влияют на вычисление результата.

### `GET /fragments_analysis`

Сравнивает два фрагмента, загруженных из таблицы `document_sections`, и
возвращает HTML с подсветкой совпадающих частей. Все четыре query-параметра
обязательны:

```bash
curl 'http://localhost:8000/fragments_analysis?first_document_id=<uuid>&first_fragment_id=<uuid>&second_document_id=<uuid>&second_fragment_id=<uuid>'
```

Если один из фрагментов не найден, сервис возвращает `404`.

### `GET /health`

Возвращает `{"status":"ok"}` и предназначен для health-check контейнера или
оркестратора. Эндпоинт не проверяет доступность базы данных.

## Разработка и тесты

Запуск тестов:

```bash
uv run pytest
```

Проверка импорта и синтаксиса:

```bash
uv run python -m compileall app
```

Файл `sample_request.json` содержит пример входных данных для локальной
проверки API. Основная логика анализа находится в `app/TextAnalysis`, модели
HTTP-запросов — в `app/RequestModels`, а подключение к PostgreSQL — в
`app/database`.

## Связанные проекты

- [AntyCopyRight Agent](https://github.com/MIMIXTop/AntyCopyRightAgent) —
  Telegram-интерфейс и оркестрация запросов.
- [AntyCopyRight CppServer](https://github.com/MIMIXTop/AntyCopyRightCppServer) —
  сервер хранения и доступа к учебным материалам.

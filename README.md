# AntiCopyRightMLService

Сервис принимает по сети JSON того же формата, что и `TEXT/result.json` из проекта `SentensSim`, и возвращает структурированный результат анализа по логике `compare_result_fragments.py`.

## Запуск

```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Для работы алгоритма нужна модель spaCy:

```bash
python -m spacy download ru_core_news_sm
```

## Эндпоинты

- `GET /health`
- `POST /analysis`

## Формат запроса

Можно передавать либо чистый список документов:

```json
[
  {
    "id": "doc-1",
    "text": [
      {
        "title": "введение",
        "text": "Текст раздела"
      }
    ]
  }
]
```

Либо объект с настройками:

```json
{
  "documents": [
    {
      "id": "doc-1",
      "text": [
        {
          "title": "введение",
          "text": "Текст раздела"
        }
      ]
    }
  ],
  "options": {
    "strict_titles": false,
    "titles": ["введение"],
    "document_limit": 7
  }
}
```

## Формат ответа

Сервис возвращает JSON со следующими блоками:

- `worker_count`
- `document_inventory`
- `section_inventory`
- `skipped_sections`
- `section_summaries`
- `document_pair_summaries`
- `overall_summary`

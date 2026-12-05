[Русская версия](README.md)

# AntiCopyRightMLService

A text-analysis microservice for finding semantically and structurally similar
fragments in student assignments. It accepts documents split into sections,
processes them with spaCy, and returns a JSON report containing document
inventories, section comparisons, and aggregate metrics.

The service is intended to run as part of the **AntyCopyRight** ecosystem and
can be called by an agent or any other HTTP client.

## Features

- comparison of same-title sections across multiple documents;
- Russian-language lemmatization and dependency parsing with spaCy;
- vector and structure-based comparison of sentences and dependency trees;
- accelerated analysis through the `binds` C++ extension;
- section-title filtering and document-count limits;
- HTML highlighting of matching fragments loaded from PostgreSQL;
- FastAPI HTTP API with built-in Swagger documentation.

## Requirements

- Python 3.13 or newer;
- [uv](https://docs.astral.sh/uv/);
- PostgreSQL — required when the application is initialized and for the
  `/fragments_analysis` endpoint;
- the spaCy `ru_core_news_sm` model;
- a C++ compiler and build tools if the `binds` extension must be rebuilt.

## Installation

```bash
git clone https://github.com/MIMIXTop/AntyCopyRightMLService.git
cd AntyCopyRightMLService
uv sync
uv run python -m spacy download ru_core_news_sm
```

Create a `.env` file in the project root. The values must point to an
available PostgreSQL instance:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_USER=postgres
DB_PASSWORD=change-me
DB_NAME=anticopyright
```

## Running

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

After startup:

- Swagger UI: <http://localhost:8000/docs>
- OpenAPI JSON: <http://localhost:8000/openapi.json>

Health check:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

## HTTP API

### `POST /analysis`

The main analysis endpoint. The request body must be an object with
`documents` and `options`, matching the `AnalysisRequest` model used by the
current HTTP route.

Each document has an identifier and a list of sections:

```json
{
  "documents": [
    {
      "id": "doc-1",
      "text": [
        {
          "title": "Introduction",
          "text": "Text of the first section."
        }
      ]
    }
  ],
  "options": {
    "strict_titles": false,
    "titles": ["Introduction"],
    "document_limit": 7
  }
}
```

Example request:

```bash
curl -X POST http://localhost:8000/analysis \
  -H 'Content-Type: application/json' \
  --data @sample_request.json
```

`options` fields:

| Field | Default | Description |
| --- | ---: | --- |
| `strict_titles` | `false` | Do not apply built-in title aliases |
| `titles` | `null` | Analyze only the specified titles |
| `document_limit` | `7` | Maximum number of documents; `null` means unlimited |
| `min_document_similarity` | `0.0` | Minimum document-similarity threshold |
| `min_fragment_similarity` | `0.55` | Minimum fragment-similarity threshold |
| `top_document_pairs` | `null` | Limit the number of document pairs |
| `top_fragments_per_pair` | `10` | Number of fragments per document pair |
| `include_segment_embeddings` | `false` | Include segment embeddings |
| `include_document_embeddings` | `false` | Include document embeddings |

The response contains `document_inventory`, `section_inventory`,
`skipped_sections`, `section_summaries`, `document_pair_summaries`, and
`overall_summary`, along with metadata such as `documents`, `fragments`,
`comparable_sections`, `document_limit`, and `worker_count`. If there are not
enough repeated sections, `overall_summary` is `null` and the reason is
provided in `message`.

The current analysis implementation applies `strict_titles`, `titles`, and
`document_limit`. The remaining `options` fields are part of the request
schema for future API extensions and do not currently change the calculation.

### `GET /fragments_analysis`

Compares two fragments loaded from the `document_sections` table and returns
HTML with matching parts highlighted. All four query parameters are required:

```bash
curl 'http://localhost:8000/fragments_analysis?first_document_id=<uuid>&first_fragment_id=<uuid>&second_document_id=<uuid>&second_fragment_id=<uuid>'
```

The service returns `404` if either fragment cannot be found.

### `GET /health`

Returns `{"status":"ok"}` and is intended for container or orchestrator health
checks. It does not verify database connectivity.

## Development and tests

Run the test suite:

```bash
uv run pytest
```

Check imports and syntax:

```bash
uv run python -m compileall app
```

The `sample_request.json` file contains example API input. The main analysis
logic is in `app/TextAnalysis`, HTTP request models are in
`app/RequestModels`, and PostgreSQL integration is in `app/database`.

## Related projects

- [AntyCopyRight Agent](https://github.com/MIMIXTop/AntyCopyRightAgent) —
  Telegram interface and request orchestration.
- [AntyCopyRight CppServer](https://github.com/MIMIXTop/AntyCopyRightCppServer) —
  storage and access server for educational materials.

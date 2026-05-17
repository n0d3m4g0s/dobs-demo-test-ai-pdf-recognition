# bse (Bank Statement Extractor)

Извлечение структурированных данных из PDF банковских выписок через
GLM-4.6 / GLM-OCR / GLM-4.6V (Z.ai SDK). Pipeline: ingest -> OCR ->
segmentation -> per-statement extraction (HTML fast-path или LLM
SLIDE) -> reconciliation -> evaluation.

## Install

Python 3.12+. Из корня репозитория:

```bash
pip install -e .
```

Создать `.env` рядом с `pyproject.toml`:

```
ZAI_API_KEY=<your-key>
# опционально:
# ZAI_BASE_URL=https://api.z.ai/api/paas/v4
```

## CLI

### Extract одной выписки

```bash
python -m bse extract <pdf> [--txt <ocr.txt>]
```

Печатает JSON: `account`, `summary`, `transactions`, `reconciliation`,
`confidence`, `usage`. Для bundle PDF (несколько выписок в одном
файле) возвращает список таких объектов.

### Eval против etalon YAML

```bash
python -m bse eval <etalon.yaml>
```

Печатает report с `aggregate`: `balance_pass_rate`,
`summary_match_score`, `tx_count_match_rate`, `n_statements`.

### Опциональные флаги eval

- `--batch`: **currently a no-op** (Z.ai batch endpoint server-side
  broken для chat models; см. known issue ниже). Флаг принимается,
  выводит warning на stderr и продолжает live-путём. Сохранён в CLI,
  чтобы починка на стороне Z.ai/SDK не требовала изменений вызывающих
  скриптов.
- `--no-html-fastpath`: отключает HTML Balance Summary fast-path,
  принудительно гоняя `header_llm` через LLM. Метрики ожидаемо ниже
  baseline, флаг нужен для verification полного LLM-пути.

## Тесты

```bash
.venv/bin/pytest -q
```

## Env vars

| Имя | Default | Назначение |
|---|---|---|
| `ZAI_API_KEY` | (required) | API ключ Z.ai |
| `ZAI_BASE_URL` | `https://api.z.ai/api/paas/v4` | endpoint Z.ai |
| `ZAI_BATCH_MODEL` | unset | override модели для batch job body (см. known issue) |
| `BSE_LLM_TIMEOUT_S` | `90` | общий таймаут одного LLM-вызова, секунды |
| `BSE_WINDOW_TIMEOUT_S` | `300` | таймаут transactions fallback (SLIDE map-reduce); поднимите, если видите `ZaiError ... did not complete within Xs` |
| `BSE_STATEMENT_TIMEOUT_S` | `600` | потолок на extraction одного statement; превышение -> sentinel с reconciliation.ok=False, остальные statements bundle продолжают |
| `BSE_EXTRACT_TIMEOUT_S` | `3600` | внешний safety-net на весь `extract()` (cold-cache bundle на 100+ страниц с OCR cascade) |
| `BSE_ZAI_5XX_RETRIES` | `5` | число exp-backoff попыток (1/2/4/8/16s) на `APIInternalError` (500) и `APITimeoutError`; rate-limit и validation имеют свои отдельные политики |
| `BSE_TEXT_MAX_CONCURRENCY` | `3` | concurrent GLM-4.6 calls (alias: `BSE_LLM_MAX_CONCURRENCY`) |
| `BSE_VISION_MAX_CONCURRENCY` | `3` | concurrent vision calls (default подобран под `glm-4.6v-flashx` limit 3) |
| `BSE_VISION_MODEL` | `glm-4.6v-flashx` | vision-модель для repair pass; FlashX в 7.5x дешевле полной `glm-4.6v` |
| `BSE_TEXT_MODEL` | `glm-4.6` | text-модель для header/SLIDE LLM |
| `BSE_OCR_MAX_CONCURRENCY` | `2` | concurrent GLM-OCR calls |
| `BSE_STATEMENT_CONCURRENCY` | `2` | параллельных statements в bundle eval |
| `BSE_ZAI_MAX_RETRIES` | `3` | httpx-level retries в `ZaiClient` |
| `BSE_DISABLE_HTML_FASTPATH` | unset | если `1`, эквивалент `--no-html-fastpath` |
| `BSE_LOG_LEVEL` | `INFO` | уровень логирования пакета |

## Known issues

### Z.ai batch endpoint несовместим с chat models

На текущем deployment Z.ai SDK 0.2.2 `batches.create()` принимает
`endpoint` только из Literal `'/v1/chat/completions' | '/v1/embeddings'`
(`zai/types/batch/batch_create_params.py`), а сервер отвергает все
chat модели (`glm-4.6`, `glm-4-plus`, `glm-4`) на URL
`/v1/chat/completions` с `code=1210, message="модель ... и url
/v1/chat/completions не совпадают"`. Реальный chat endpoint живёт на
`/paas/v4/chat/completions`. Подробнее:
`docs/superpowers/specs/2026-05-16-bse-three-tails-design.md`, секция
`## Commit 2b`.

Код пути `--batch` корректен и unit-тестами зелёный (job body, upload,
poll, fetch), но live verification невозможен server-side. Возможные
обходы (не реализованы): PR в `zai-org/z-ai-sdk-python` для расширения
Literal либо локальный hack `client._post('/batches', body={...})`
минуя Literal-валидацию.

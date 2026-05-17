# bse (Bank Statement Extractor)

Извлечение структурированных данных из PDF банковских выписок через
GLM-4.6 / GLM-OCR / GLM-4.6V (Z.ai SDK). Pipeline: ingest -> OCR ->
segmentation -> per-statement extraction (HTML fast-path или LLM
SLIDE) -> reconciliation -> evaluation.

## Architecture (7 слоёв)

1. **L1 Ingest** (`bse/ingest.py`): PyMuPDF text-layer first, per-page
   cascade to GLM-OCR и GLM-4.6V если text-слой плохой. Per-page cache
   в `.cache/ir/pages/<md5>/`.
2. **L2 Segment** (`bse/segment.py`): якорный сплит bundle PDF на
   `StatementSpan` (Beginning Balance, Page X of N, account last4); LLM
   fallback если якорей нет.
3. **L3 Extract** (`bse/extract_engine.py`): HTML fast-path (детерминистический
   парсинг `<table>` из OCR) + SLIDE map-reduce как fallback +
   reconciliation loop с vision repair pass.
4. **L4 Bank config** (`bse/bank_config.py`): YAML hints в
   `configs/banks/` + auto-discovery агент для неизвестных банков.
5. **L5 Orchestrator** (`bse/orchestrator.py`): склейка L1-L4, async
   pipeline на bundle, structlog-трейсы в `.cache/runs/<md5>.jsonl`.
6. **L6 Public API** (`bse/__init__.py`): `extract(pdf_path)` ->
   `dict | list[dict]`.
7. **L7 Streamlit UI** (`app.py`): drag-drop PDF, reconciliation badge,
   таблица сверки тоталов из summary против суммы транзакций, PDF
   preview с bbox highlights, JSON/Trace tabs, Re-extract row через
   vision LLM, eval section.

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

## Streamlit UI

```bash
streamlit run app.py
```

Открывает `http://localhost:8501`. На странице:

- Drag-drop PDF -> кнопка "Run extraction" -> для каждого выделенного
  statement раскрывается панель с reconciliation badge, числом
  транзакций, таблицей сверки тоталов и тремя табами:
  Transactions / JSON / Trace.
- **Sum-of-transactions vs Summary**: показывает рядом тоталы из
  summary block (как их распарсил pipeline) и сумму extracted
  транзакций для deposits, withdrawals, а также их counts. Delta
  > 0.01 помечена как ⚠. Удобно когда reconciliation формально
  сошёлся (`beginning + deposits - withdrawals = ending`), но
  bank-printed deposits_total не равен сумме реально извлечённых
  deposit-строк. Reconciliation такого случая не ловит.
- **PDF preview**: бок о бок с panel'ом — рендер PDF c подсветкой
  каждой транзакции по `source_bbox`. Если у транзакции нет bbox
  (HTML fast-path не attach'ил координаты), highlight для неё
  отсутствует.
- **Trace tab**: читает `.cache/runs/<document_md5>.jsonl` (см. ниже)
  и показывает таблицу событий пайплайна.
- **Re-extract row**: для каждой транзакции с известным bbox — кнопка,
  которая cropи'т rectangle, отправляет в vision LLM и подменяет
  строку. Требует `ZAI_API_KEY` в env.
- **Evaluation**: текстовое поле с путём к etalon YAML и кнопка "Run
  eval" — гоняет тот же `bse.eval.run_eval`, что и CLI, плюс чекбокс
  "Disable HTML fast-path" для verification полного LLM-пути.

## Trace (structlog)

Каждый `extract()` / `agent.run()` пишет JSON Lines в
`.cache/runs/<document_md5>.jsonl`: события `ingest_done`,
`bank_config_resolved`, `segment_done`, `extract_done` (+ `statement_failed`
для сбоев per-span). Используется UI Trace tab'ом и удобен для
post-mortem анализа eval-прогонов. Файл append-only по md5 — несколько
прогонов одного PDF добавляются в один файл.

## Тесты

```bash
.venv/bin/pytest tests/unit tests/integration -q
```

`tests/integration/test_synthetic_e2e.py` — reportlab-генерируемый
синтетический PDF, проверяет проводку ingest -> segment -> extract ->
reconciliation со stub LLM. Real-data integration (Ixonia etalon)
запускается через `python -m bse eval data/ixonia_etalon.yaml` — это
платная live-сессия Z.ai.

## Env vars

| Имя | Default | Назначение |
|---|---|---|
| `ZAI_API_KEY` | (required) | API ключ Z.ai |
| `ZAI_BASE_URL` | `https://api.z.ai/api/paas/v4` | endpoint Z.ai |
| `ZAI_BATCH_MODEL` | unset | override модели для batch job body (см. known issue) |
| `BSE_LLM_TIMEOUT_S` | `90` | общий таймаут одного LLM-вызова, секунды |
| `BSE_WINDOW_TIMEOUT_S` | `300` | таймаут transactions fallback (SLIDE map-reduce); поднимите, если видите `ZaiError ... did not complete within Xs` |
| `BSE_EXTRACT_TIMEOUT_S` | `3600` | внешний safety-net на весь `extract()` (cold-cache bundle на 100+ страниц с OCR cascade) |
| `BSE_ZAI_5XX_RETRIES` | `5` | число exp-backoff попыток (1/2/4/8/16s) на `APIInternalError` (500) и `APITimeoutError`; rate-limit и validation имеют свои отдельные политики |
| `BSE_TEXT_MAX_CONCURRENCY` | `3` | concurrent GLM-4.6 calls (alias: `BSE_LLM_MAX_CONCURRENCY`) |
| `BSE_VISION_MAX_CONCURRENCY` | `3` | concurrent vision calls (default подобран под `glm-4.6v-flashx` limit 3) |
| `BSE_VISION_MODEL` | `glm-4.6v-flashx` | vision-модель для repair pass; FlashX в 7.5x дешевле полной `glm-4.6v` |
| `BSE_TEXT_MODEL` | `glm-4.7-flashx` | text-модель для header/SLIDE/segmentation; ~8.6x дешевле `glm-4.6`. Поставьте `glm-4.6` для edge-кейсов где метрики просели |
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

## Known weaknesses

- **Reconciliation ловит балансовое равенство, не "summary vs
  transactions"**. `beginning + Σdeposits − Σwithdrawals = ending` —
  это глобальный инвариант, но он сойдётся даже если bank-printed
  `deposits_total` (из summary block) и сумма извлечённых deposit-строк
  расходятся, при условии что суммарный приход/расход совпадает.
  Streamlit-таблица "Sum-of-transactions vs Summary" поднимает такие
  случаи руками.
- **Z.ai без strict JSON schema**: на text-моделях используется tool
  calling + Pydantic validation + retry; на vision — `response_format`
  не поддерживается, парсим текстовый ответ через `_strip_fences` и
  валидируем Pydantic'ом. Иногда нужен retry, бывает что модель
  возвращает bare-array вместо `{transactions: [...]}` — обработано
  defensively в `bse/llm.py`.
- **N=10 Ixonia etalon — маленькая выборка**: метрики шумные. Harness
  масштабируется на любой `data/<bank>_etalon.yaml` идентичного формата.
- **HTML fast-path работает только на OCR-emitted `<table>`**: text-layer
  PDF (Ixonia после извлечения PyMuPDF) обычно сразу даёт чистый
  текстовый layer, для которого fast-path не активируется. SLIDE
  map-reduce покрывает оставшиеся случаи.
- **`reprocess_transaction` требует source_bbox**: для транзакций из
  HTML fast-path bbox координат нет (HTML парсер не возвращает их), и
  кнопка Re-extract для таких строк не показывается. Решается
  attach_bboxes pass'ом, когда word-level OCR доступен.

## Repository layout

```
bse/                package source (ingest, segment, extract, eval, ...)
app.py              Streamlit UI
configs/banks/      per-bank YAML hints (incl. _autodiscovered/)
data/               sample PDFs and etalon ground truth
docs/superpowers/   specs and plans
tests/unit/         deterministic unit tests (no network)
tests/integration/  synthetic e2e with stub LLM
```

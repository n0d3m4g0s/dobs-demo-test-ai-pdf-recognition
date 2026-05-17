# Three tails after zai-sdk migration

Status: design approved, ready for implementation plan.
Date: 2026-05-16.
Scope: три независимых хвоста, оставшихся после миграции `bse/llm.py` на нативный zai-sdk (коммиты 290da03, 1c6467f, ef9e5f3).

## Goals

1. Создать `README.md` в корне репозитория с описанием CLI (extract, eval, eval --batch).
2. Расследовать и точечно починить 90s timeout на `BankConfigCandidate` (autodiscover).
3. Реально дотронуться до Z.ai batch endpoint (submit/poll/fetch), пробросив `--no-html-fastpath` флаг в `bse eval --batch`.

Sequencing коммитов:
1. **Коммит 1 (observation only):** Phase 2 telemetry (зафиксирован в d77606a, гипотеза "не повторилось").
2. **Коммит 1b:** Фикс `_WindowResponse` timeout, найденный по дороге в Phase 2.1 (отдельный `BSE_WINDOW_TIMEOUT_S`, default 180s).
3. **Коммит 2:** Phase 3 (`--no-html-fastpath` флаг).
4. **Коммит 2b:** `ZAI_BATCH_MODEL` env override для обхода server-side rejection glm-4.6 в batch endpoint.
5. **Коммит 3:** README.md (пишется последним, чтобы знать какие флаги и env vars документировать).

## Non-goals

- Полный onboarding/architecture doc (только короткий README).
- Изменение дефолтного поведения HTML fast-path для `bse extract`.
- Изменение метрик `bse eval` без `--no-html-fastpath`. Baseline `balance_pass_rate=0.9, summary_match_score=1.0, tx_count_match_rate=0.9` сохраняется.
- Поиск/добавление второго банка в репозиторий.

---

## Commit 3: README.md

### File
`/Users/n0d3/dev/dobs-test/README.md` (новый).

### Content outline

```
# bse (Bank Statement Extractor)
<2-3 строки описание: GLM-4.6 / GLM-OCR / GLM-4.6V через zai-sdk>

## Install
- Python 3.12+
- pip install -e .
- .env: ZAI_API_KEY=... (опционально ZAI_BASE_URL)

## CLI
### Extract одной выписки
python -m bse extract <pdf> [--txt <ocr.txt>]

### Eval против etalon
python -m bse eval <etalon.yaml>

### Eval через batch endpoint
python -m bse eval <etalon.yaml> --batch
python -m bse eval <etalon.yaml> --batch --no-html-fastpath

## Тесты
pytest -q

## Env vars
- ZAI_API_KEY (required)
- ZAI_BASE_URL (default https://api.z.ai/api/paas/v4)
- BSE_LLM_TIMEOUT_S (default 90)
- BSE_AUTODISCOVER_TIMEOUT_S (default 180)  # только если коммит 2 добавил
- BSE_TEXT_MAX_CONCURRENCY (default 3, alias BSE_LLM_MAX_CONCURRENCY)
- BSE_VISION_MAX_CONCURRENCY (default 10)
- BSE_ZAI_MAX_RETRIES (default 3)
```

### Constraints

- Источник правды CLI: `bse/cli.py`. Сверить флаги перед записью.
- Источник правды env vars: `bse/llm.py`, `bse/batch.py`. Не выдумывать.
- Раздел про `--no-html-fastpath` и `BSE_AUTODISCOVER_TIMEOUT_S` пишем условно: только если коммиты 2 и 3 реально их добавят. Если по результатам расследования (коммит 2) фикс окажется не Hypothesis A, строку про env var пропускаем.

### Verification

- `python -m bse --help`, `python -m bse extract --help`, `python -m bse eval --help` не падают, флаги из README присутствуют.
- Markdown-линт не обязателен.

---

## Commit 1: BankConfig autodiscover timeout

### Phase 2.1: Telemetry (не коммитится)

Воспроизведение:
1. `mv configs/banks/ixonia.yaml configs/banks/_disabled_ixonia.yaml` (временно).
2. Запустить `bse extract` на одной странице Ixonia PDF: либо подготовить минимальный PDF через `pymupdf` (вырезать первую страницу), либо передать в `extract` уже существующий малый PDF. Цель: дойти до `auto_llm` без расхода токенов на полный bundle.
3. Снять из логов `structured_complete`:
   - `prompt_chars=N` (на `schema=BankConfigCandidate`)
   - elapsed между `structured_complete.start` и terminal событием (SUCCESS, FAIL, timeout).
4. Зафиксировать в этом документе (секция Observations ниже) фактические числа: `prompt_chars`, `elapsed_total_s`, `terminal_status`, `usage`.
5. Восстановить `mv configs/banks/_disabled_ixonia.yaml configs/banks/ixonia.yaml`.
6. Проверить и при необходимости очистить `configs/banks/_autodiscovered/`.

### Phase 2.2: Fix selection

Решение принимается по таблице:

| prompt_chars | elapsed_total_s | Гипотеза | Fix |
|---|---|---|---|
| > 8000 | любой | B (prompt раздут JSON Schema) | compact schema mode для autodiscover |
| <= 8000 | >= 90 (уперлись в `LLM_CALL_TIMEOUT_S`), < 300 | A (timeout короткий) | `BSE_AUTODISCOVER_TIMEOUT_S` default 180 |
| <= 8000 | >= 300 | C (server-side throttle/issue) | known issue, без кода |
| <= 8000 | < 90 (не повторилось) | не повторилось | known issue, без кода |

### Phase 2.3a: Fix Hypothesis A

**bse/llm.py:**
```python
AUTODISCOVER_TIMEOUT_S = float(os.environ.get("BSE_AUTODISCOVER_TIMEOUT_S", "180"))
```

**bse/orchestrator.py auto_llm:**
```python
result, _ = await structured_complete(
    wrapper, response_model=BankConfigCandidate,
    messages=[{"role": "user", "content": prompt}],
    model=client.text_model,
    timeout_s=AUTODISCOVER_TIMEOUT_S,  # NEW
)
```

`timeout_s` уже поддерживается сигнатурой `structured_complete` (bse/llm.py:269).

### Phase 2.3b: Fix Hypothesis B

**bse/llm.py:**

Добавить параметр `schema_mode: Literal["full", "compact"] = "full"` в `structured_complete`. В режиме `compact` система-сообщение заменяется на:

```
Reply with a single JSON object. The required fields are:
- name (str), aliases (list[str])
- period_anchors (dict[str, str]), date_format (str)
- section_anchors (dict[str, list[str]]), columns (dict[str, list[str]])
- currency_symbol (str), confidence (dict[str, float])
No prose, no markdown fences, just the JSON.
```

Только для autodiscover; остальные call sites продолжают использовать `"full"`.

### Phase 2.3c: Fix Hypothesis C

Никаких изменений кода. В этом документе фиксируется observation.

### Error handling

- Парсинг env var невалидный -> ValueError на импорте (fail fast).
- `auto_llm` уже обёрнут в try/except в `autodiscover_bank` (bank_config.py:76-84), возвращает None при любом raise. Поведение "auto-discovered молча вернул None" сохраняется.
- Schema_mode invalid value -> ValueError ("schema_mode must be 'full' or 'compact'").

### Tests

Hypothesis A:
- `test_autodiscover_timeout_env_var_parsed`: importlib.reload bse.llm с monkeypatch env, assert AUTODISCOVER_TIMEOUT_S=180 (default), =30 (override).
- `test_auto_llm_uses_autodiscover_timeout`: monkeypatch `bse.orchestrator.structured_complete`, assert вызывается с `timeout_s=AUTODISCOVER_TIMEOUT_S`.

Hypothesis B:
- `test_structured_complete_compact_schema_shape`: compact-system-message короче full; содержит имена всех полей BankConfigCandidate.
- `test_structured_complete_invalid_schema_mode_raises`: ValueError.

Hypothesis C: нет тестов.

### Verification

- `pytest -q` зелёный (89 baseline + новые).
- Повторный repro после фикса: elapsed < timeout; autodiscover возвращает не-None config либо явно None по confidence.

### Observations (Phase 2.1, 2026-05-17, Ixonia page 0)

```
prompt_chars=2867
elapsed_total_s=83.4
terminal_status=SUCCESS
input_tokens=1060
output_tokens=3438
chosen_hypothesis=не повторилось (known issue, без кода)
```

Прогон: `BSE_LOG_LEVEL=INFO python -m bse extract /tmp/ixonia_page0.pdf` с временно отключённым `configs/banks/ixonia.yaml`. Лог: `/tmp/autodiscover_telemetry.log`.

По таблице Phase 2.2 `prompt_chars <= 8000` и `elapsed < 90s` -> "не повторилось". `BankConfigCandidate` отработал штатно за 83.4s и вернул валидный config с правильным bank_name + period_anchors.

Побочное наблюдение: тот же run потом упёрся в `LLM_CALL_TIMEOUT_S=90.0s` на `structured_complete` со `schema=_WindowResponse` (transactions fallback, `prompt_chars=4212`, elapsed=91.7s, ZaiError "async chat task ... did not complete within 90.0s"). 90s budget оказался тесным не для autodiscover, а для window-extract пути. См. секцию `## Commit 1b` ниже.

---

## Commit 1b: Window LLM timeout

Фактическая регрессия, найденная в Phase 2.1. `window_llm` (`bse/orchestrator.py:164-170`) ходит через `structured_complete` с дефолтным `LLM_CALL_TIMEOUT_S=90s`, но `_WindowResponse` payload (список Transaction) на типичном окне занимает 90-100s генерации, упирается в таймаут и каждый раз приводит к ZaiError и потере транзакций.

### Fix

**bse/llm.py:**
```python
# Window-extract (SLIDE map-reduce over a transaction window) issues
# structured_complete on _WindowResponse, whose output payload (list of
# Transaction) is longer to generate than other text calls. Live runs
# regularly hit the 90s ceiling. Default to 180s; override with
# BSE_WINDOW_TIMEOUT_S.
WINDOW_TIMEOUT_S = float(os.environ.get("BSE_WINDOW_TIMEOUT_S", "180"))
```

**bse/orchestrator.py:**
```python
from bse.llm import (..., WINDOW_TIMEOUT_S, ...)

async def window_llm(prompt: str) -> list[Transaction]:
    w, _ = await structured_complete(
        wrapper, response_model=_WindowResponse,
        messages=[{"role": "user", "content": prompt}],
        model=client.text_model,
        timeout_s=WINDOW_TIMEOUT_S,
    )
    return w.transactions
```

### Tests

- `test_window_timeout_default`: importlib.reload bse.llm, assert WINDOW_TIMEOUT_S=180.0 default.
- `test_window_timeout_override`: monkeypatch BSE_WINDOW_TIMEOUT_S=30, assert =30.0.
- `test_window_llm_uses_window_timeout`: monkeypatch `bse.orchestrator.structured_complete`, дёрнуть `window_llm`, assert `timeout_s=WINDOW_TIMEOUT_S`.

### Verification

- `pytest -q` зелёный.
- Повторный live repro: `BSE_LOG_LEVEL=INFO python -m bse extract /tmp/ixonia_page0.pdf` — на window_llm видим `timeout_s=180.0`, elapsed <= 180s, terminal SUCCESS (или явный FAIL по другой причине, не таймаут).

---

## Commit 2: `--no-html-fastpath` flag

### CLI (bse/cli.py)

```python
ev.add_argument(
    "--no-html-fastpath", action="store_true",
    help="Disable HTML Balance Summary fast-path so header_llm runs through "
         "the LLM (and batch endpoint, if --batch is set). Lowers metrics "
         "but exercises the full LLM path for verification.",
)
```

В `main`:
```python
if ns.cmd == "eval":
    kw = dict(disable_html_fastpath=ns.no_html_fastpath)
    if ns.batch:
        report = asyncio.run(run_eval_via_batch(Path(ns.etalon), **kw))
    else:
        report = run_eval(Path(ns.etalon), **kw)
```

### Eval (bse/eval.py)

- `run_eval(path, *, disable_html_fastpath: bool = False)`
- `run_eval_via_batch(path, *, disable_html_fastpath: bool = False)`
- `_build_header_jobs(spans, ..., disable_html_fastpath: bool = False)`: где сейчас skip span'а при наличии html_summary, обернуть `if html_summary and not disable_html_fastpath: continue`.

### Orchestrator (bse/orchestrator.py)

`make_live_agent(*, disable_html_fastpath: bool = False)`. Передаётся в `per_statement` / `extract_statement`.

### Extract engine (bse/extract_engine.py)

Каждая точка `if html_summary: return html_summary` оборачивается:
```python
if html_summary and not disable_html_fastpath:
    return html_summary
```

Конкретный набор точек определяется на этапе имплементации (grep по `extract_summary_from_html`, `extract_transactions_from_html`).

### Data flow

```
CLI --batch --no-html-fastpath
  -> run_eval_via_batch(disable_html_fastpath=True)
  -> ingest + segment all PDFs
  -> _build_header_jobs(spans, disable_html_fastpath=True)  # включает все span'ы, даже с HTML
  -> submit_and_wait(client, jobs)
  -> cache by header_span_signature
  -> run_eval_loop(make_live_agent(disable_html_fastpath=True, cached_extract_fn))
  -> report
```

### Error handling

- `--no-html-fastpath` совместим с любой комбинацией `--batch` / без `--batch`. Нет mutual exclusion.
- `submit_and_wait` raises (RuntimeError, TimeoutError) не ловится на уровне eval -- CLI получает non-zero exit. OK для внутреннего инструмента.
- Если `cached_extract_fn` не нашёл cache hit -- fallback на live header_llm (поведение из коммита ef9e5f3).
- `LLM-путь` для header_llm может падать (timeout, ValidationError exhausted) -- reconcile получит `balance_pass=False`. Ожидаемая регрессия метрик при `--no-html-fastpath`, не баг.

### Tests

Unit:
- `test_eval_cli_accepts_no_html_fastpath`: `parse_args(["eval", "x.yaml", "--no-html-fastpath"])` -> `ns.no_html_fastpath is True`.
- `test_build_header_jobs_includes_html_span_when_disabled`: fake span с html_summary, `disable_html_fastpath=True` -> job в списке; `=False` -> не в списке.
- `test_make_live_agent_propagates_disable_html_fastpath`: monkeypatch `extract_statement`, assert флаг доходит.
- (Опционально) `test_extract_statement_skips_html_fastpath_when_disabled`: mock extract_summary_from_html, assert `header_llm` вызывается, а не early return.

Integration: не нужен (batch path покрыт `test_batch.py`).

Live verification (manual, не CI):
- `python -m bse eval data/ixonia_etalon.yaml --batch --no-html-fastpath` с реальным ZAI_API_KEY.
- Чек-лист:
  - `header_jobs > 0`
  - `batch.submit` лог с `batch_id`
  - `batch.poll` минимум один in_progress -> completed
  - `batch.fetch results=N` с N == header_jobs
  - финальный report с метриками (ожидаемо ниже 0.9/1.0/0.9, зафиксировать)
- Если real batch run проваливается на стороне Z.ai (failed/expired/timeout): фиксирую в этом документе как known issue, код не откатываю.

### Live batch verification (2026-05-17, data: Ixonia)

`bse eval data/ixonia_etalon.yaml --batch --no-html-fastpath`:

- header_jobs=10
- batch_id=(не получен, submit упал до создания batch)
- terminal_status=submit_failed (HTTP 400 на /files create)
- batch wall-clock: ~1s (мгновенный отказ Z.ai)
- aggregate: n/a (eval упал, отчёт не сгенерирован)
- baseline (with HTML fast-path enabled): 0.9 / 1.0 / 0.9
- log: /tmp/eval_batch_nofastpath.log

### Known issue: Z.ai batch endpoint отвергает glm-4.6

Z.ai отвечает 400 на `POST /api/paas/v4/files` (purpose=batch) с телом:

```
{"error":{"code":"1210","message":"模型名称错误: glm-4.6, 目前支持的модели: glm-5.1, glm-5-turbo, glm-4, glm-4-0520, glm-4-plus, glm-4-long, glm-4-plus-0111, glm-4-air, glm-4-air-0111, glm-4-air-250414, glm-4-flash, glm-4-flashx-250414, glm-3-turbo, glm-4v, glm-4v-plus, glm-5v-turbo, glm-4v-plus-0111, cogview-3, cogview-3-plus, cogview-4-250304, embedding-2, embedding-3, cogvideox, cogvideox-2"}}
```

Сервер валидирует `body.model` уже на upload и `glm-4.6` отсутствует в whitelist для batch (хотя на синхронном chat.completions работает). На стороне нашего кода это правильный путь:

- `header_jobs=10` посчитан, jobs собраны;
- `submit_and_wait` -> `submit_batch` -> `client.files.create(purpose="batch")` -> сразу 400;
- traceback корректно пробрасывается, eval завершается с exit=1.

Из контрольного списка отработан только `header_jobs=N` (=10). Остальные пункты (`batch.submit batch_id=...`, `batch.poll`, `batch.fetch`, агрегаты) недостижимы без серверной поддержки glm-4.6 в batch API.

Это не баг `--no-html-fastpath` и не баг батч-обёртки; это ограничение текущего deployment Z.ai (видимо, batch lag за основной model registry).

---

## Commit 2b: ZAI_BATCH_MODEL override

В ответ на known issue выше: разрешить пользователю явно указать модель для batch job body через env. Если переменная задана, `_build_header_jobs` подставляет её в `body.model`; иначе используется `client.text_model` как и раньше.

### Fix

**bse/eval.py `_build_header_jobs`:**

```python
batch_model = os.environ.get("ZAI_BATCH_MODEL") or text_model
...
body={
    "model": batch_model,
    ...
}
```

### Tests

- `test_build_header_jobs_uses_batch_model_env`: `monkeypatch.setenv("ZAI_BATCH_MODEL", "glm-4-plus")`, builds jobs, assert `jobs[0].body["model"] == "glm-4-plus"`.
- `test_build_header_jobs_falls_back_to_text_model`: env unset, assert `jobs[0].body["model"] == text_model` (existing behaviour).

### Verification

- Повторный `bse eval data/ixonia_etalon.yaml --batch --no-html-fastpath` с `ZAI_BATCH_MODEL=glm-4-plus`. Цель: пройти upload, увидеть batch.poll и batch.fetch, записать метрики (даже если ниже baseline).

### Live batch verification with ZAI_BATCH_MODEL (2026-05-17, data: Ixonia)

`ZAI_BATCH_MODEL=glm-4-plus bse eval data/ixonia_etalon.yaml --batch --no-html-fastpath`:

- header_jobs=10
- batch_id=N/A (upload rejected)
- terminal_status=N/A
- wall-clock: ~2s (fail-fast на upload)
- aggregate: N/A (run завершился исключением до запуска batch)
- log: /tmp/eval_batch_override.log

Z.ai вернул `HTTP 400` на `POST /api/paas/v4/files`:
`"code":"1210","message":"модель glm-4-plus и url /v1/chat/completions не совпадают"`. Иначе говоря, `glm-4-plus` не поддерживает `chat/completions`-эндпоинт, который требуется батчем. ENV-override отрабатывает корректно (модель подставилась в job body и улетела на сервер), но допустимого имени модели для batch endpoint Z.ai в текущем deployment у нас всё ещё нет: `glm-4.6` отвергается белым списком, `glm-4-plus` отвергается URL-mismatch'ем.

### Корневая причина: SDK ↔ deployment рассинхрон

Уточнение через docs.z.ai (`/api-reference/llm/chat-completion`): синхронный chat endpoint живёт на `/paas/v4/chat/completions`, не на `/v1/chat/completions`. zai-sdk 0.2.2 `batches.create()` принимает `endpoint` как Literal: только `'/v1/chat/completions'` или `'/v1/embeddings'` (`zai/types/batch/batch_create_params.py:15`). Сервер же на этом deployment отвергает любые chat-модели (`glm-4.6`, `glm-4-plus`, `glm-4`) для URL `/v1/chat/completions`. Дополнительная проверка с `ZAI_BATCH_MODEL=glm-4` подтвердила: то же сообщение `модель glm-4 и url /v1/chat/completions 不匹配`. Лог: `/tmp/eval_batch_glm4.log`.

Это означает, что batch chat-completions через текущий zai-sdk недоступен в принципе на данном deployment — независимо от модели. Возможные обходы (вне scope):

1. PR в `zai-org/z-ai-sdk-python`: расширить Literal `endpoint` до `'/paas/v4/chat/completions'` или сделать его свободной строкой.
2. Локальный hack `client._post('/batches', body={'endpoint': '/paas/v4/chat/completions', ...})` минуя `batches.create()` Literal-валидацию.
3. Дождаться обновления Z.ai deployment, где `/v1/chat/completions` будет реальным алиасом для chat моделей.

Статус хвоста: код корректен (тесты green, override работает), live verification невозможен server-side. Финальный статус подзадачи: DONE_WITH_CONCERNS.

---

## Open questions

Никаких. Все clarifying вопросы закрыты в брейншторме.

## Out of scope

- Декомпозиция HTML fast-path в отдельный модуль (текущие точки разбросаны по `extract_engine.py` и `eval.py`; рефакторинг не часть хвостов).
- Замена `_schema_hint` для всех call sites (только autodiscover, и только если Hypothesis B).
- Документирование внутренней архитектуры (L1-L6 cascade) в README.

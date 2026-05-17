# bse three post-migration tails — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Реализовать три независимых хвоста после миграции `bse/llm.py` на нативный zai-sdk: точечный фикс таймаута autodiscover, `--no-html-fastpath` для exercising real Z.ai batch endpoint, и README.md в корне.

**Architecture:** Три последовательных коммита на ветке `master`. Каждый коммит — отдельный набор изменений с своими unit-тестами. Никакой общей абстракции между хвостами. Полный source of truth дизайна: `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md`.

**Tech Stack:** Python 3.12, pytest, zai-sdk 0.2.2, Pydantic 2, argparse. Тестовые fakes для ZaiClient уже есть в `tests/unit/test_batch.py` и `tests/unit/test_llm.py`.

---

## File Structure

**Modified:**
- `bse/llm.py` — добавляется `AUTODISCOVER_TIMEOUT_S` (commit 1).
- `bse/orchestrator.py` — `auto_llm` использует новый timeout; `make_live_agent` принимает `disable_html_fastpath` (commit 1, 2).
- `bse/extract_engine.py` — оба HTML fast-path early return обёрнуты условием (commit 2).
- `bse/eval.py` — `run_eval`, `run_eval_via_batch`, `_build_header_jobs` принимают `disable_html_fastpath` (commit 2).
- `bse/cli.py` — добавляется `--no-html-fastpath` флаг (commit 2).
- `tests/unit/test_llm.py` — тесты на новый timeout (commit 1).
- `tests/unit/test_orchestrator.py` (или новый, если нет) — тесты на проброс флагов (commit 1, 2).
- `tests/unit/test_eval.py` (или новый) — тесты на `_build_header_jobs` с `disable_html_fastpath` (commit 2).
- `tests/unit/test_cli.py` (новый) — тест на парсинг флага (commit 2).
- `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md` — обновление секции Observations после Phase 2.1 (commit 1).

**Created:**
- `README.md` в корне (commit 3).

**Removed:** ничего.

---

## Commit 1: BankConfig autodiscover timeout

Phase 2 из спеки. Двухэтапный: телеметрия → выбор гипотезы → фикс.

### Task 1.1: Phase 2.1 — снятие телеметрии

**Цель:** воспроизвести 90s timeout на `auto_llm`, зафиксировать `prompt_chars`, `elapsed_total_s`, `terminal_status`. Не коммитится — только observation.

**Files:**
- Read-only: `configs/banks/ixonia.yaml`, `Binder2_Redacted.pdf`.
- Update: `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md` (секция Observations).

- [ ] **Step 1: Подготовить минимальный 1-страничный PDF из Ixonia**

Запустить:
```bash
python -c "
import pymupdf
doc = pymupdf.open('Binder2_Redacted.pdf')
out = pymupdf.open()
out.insert_pdf(doc, from_page=0, to_page=0)
out.save('/tmp/ixonia_page0.pdf')
print('saved /tmp/ixonia_page0.pdf, pages=', out.page_count)
"
```
Ожидается: `saved /tmp/ixonia_page0.pdf, pages= 1`.

- [ ] **Step 2: Временно отключить existing ixonia config**

```bash
mv configs/banks/ixonia.yaml configs/banks/_disabled_ixonia.yaml
```

- [ ] **Step 3: Запустить extract с логированием**

```bash
BSE_LOG_LEVEL=INFO python -m bse extract /tmp/ixonia_page0.pdf 2>&1 | tee /tmp/autodiscover_telemetry.log
```

Ожидается одно из:
- Лог `structured_complete.start ... schema=BankConfigCandidate prompt_chars=N` и далее либо SUCCESS либо `ZaiError ... did not complete within 90.0s`.
- Лог об ошибке raise до auto_llm — значит autodiscover не сработал.

- [ ] **Step 4: Извлечь метрики из лога**

```bash
grep -E "structured_complete.start.*BankConfigCandidate|did not complete within|input_tokens=|output_tokens=" /tmp/autodiscover_telemetry.log
```

Зафиксировать числа:
- `prompt_chars=N`
- `elapsed_total_s=` (разница timestamp'ов между start и terminal)
- `terminal_status=` (SUCCESS / FAIL / timeout)
- `input_tokens=`, `output_tokens=` (если SUCCESS)

- [ ] **Step 5: Восстановить config + cleanup**

```bash
mv configs/banks/_disabled_ixonia.yaml configs/banks/ixonia.yaml
ls configs/banks/_autodiscovered/ 2>/dev/null && rm -rf configs/banks/_autodiscovered/  # cleanup, если что-то записалось
```
Проверить: `ls configs/banks/` → должно быть `ixonia.yaml`.

- [ ] **Step 6: Записать observation в спеку**

Открыть `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md`, найти секцию `### Observations (заполняется на Phase 2.1)`, заменить placeholder на реальные числа. Например:
```
prompt_chars=12345
elapsed_total_s=92.3
terminal_status=timeout
input_tokens=0
output_tokens=0
chosen_hypothesis=A
```

- [ ] **Step 7: Commit observation**

```bash
git add docs/superpowers/specs/2026-05-16-bse-three-tails-design.md
git commit -m "BankConfig autodiscover telemetry observation

prompt_chars=N elapsed_total_s=N terminal_status=...
Selecting hypothesis ... for fix.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

### Task 1.2: Hypothesis A fix — `BSE_AUTODISCOVER_TIMEOUT_S` (выполняем ТОЛЬКО если выбрана гипотеза A)

**Files:**
- Modify: `bse/llm.py` (добавить константу).
- Modify: `bse/orchestrator.py:201-216` (передать `timeout_s`).
- Test: `tests/unit/test_llm.py`, `tests/unit/test_orchestrator.py`.

- [ ] **Step 1: Написать failing-тест на парсинг env var**

В `tests/unit/test_llm.py` добавить:
```python
def test_autodiscover_timeout_default(monkeypatch):
    """Default of BSE_AUTODISCOVER_TIMEOUT_S is 180s."""
    import importlib
    monkeypatch.delenv("BSE_AUTODISCOVER_TIMEOUT_S", raising=False)
    import bse.llm
    importlib.reload(bse.llm)
    assert bse.llm.AUTODISCOVER_TIMEOUT_S == 180.0


def test_autodiscover_timeout_override(monkeypatch):
    """BSE_AUTODISCOVER_TIMEOUT_S env var overrides default."""
    import importlib
    monkeypatch.setenv("BSE_AUTODISCOVER_TIMEOUT_S", "300")
    import bse.llm
    importlib.reload(bse.llm)
    assert bse.llm.AUTODISCOVER_TIMEOUT_S == 300.0
```

- [ ] **Step 2: Прогнать тест — ожидается FAIL**

```bash
pytest tests/unit/test_llm.py::test_autodiscover_timeout_default tests/unit/test_llm.py::test_autodiscover_timeout_override -v
```
Ожидается: `AttributeError: module 'bse.llm' has no attribute 'AUTODISCOVER_TIMEOUT_S'`.

- [ ] **Step 3: Добавить константу в `bse/llm.py`**

Найти в `bse/llm.py` (после строки 43, где определён `LLM_CALL_TIMEOUT_S`):
```python
LLM_CALL_TIMEOUT_S = float(os.environ.get("BSE_LLM_TIMEOUT_S", "90"))
```

Добавить ниже:
```python
# Auto-discovery of an unknown bank issues a single structured_complete
# call with the full BankConfigCandidate JSON schema in the prompt; the
# resulting payload is heavier than other text calls, and server-side
# generation runs longer. Give it a larger budget than ordinary calls.
# Override with BSE_AUTODISCOVER_TIMEOUT_S.
AUTODISCOVER_TIMEOUT_S = float(os.environ.get("BSE_AUTODISCOVER_TIMEOUT_S", "180"))
```

- [ ] **Step 4: Прогнать тест — ожидается PASS**

```bash
pytest tests/unit/test_llm.py::test_autodiscover_timeout_default tests/unit/test_llm.py::test_autodiscover_timeout_override -v
```
Ожидается: оба `PASSED`.

- [ ] **Step 5: Написать failing-тест на проброс timeout в `auto_llm`**

В `tests/unit/test_orchestrator.py` (создать файл, если нет):
```python
import asyncio
from unittest.mock import AsyncMock, patch

from bse.schemas import BankConfigCandidate, Page


def _fake_page(text="Bank of Test"):
    return Page(number=1, text=text)


def test_auto_llm_uses_autodiscover_timeout(monkeypatch):
    """orchestrator.auto_llm should pass AUTODISCOVER_TIMEOUT_S, not the
    default LLM_CALL_TIMEOUT_S, to structured_complete."""
    from bse import llm as llm_mod
    from bse import orchestrator as orch
    from bse.llm import Usage, LLMClient

    fake_candidate = BankConfigCandidate(
        name="X", aliases=[], period_anchors={}, date_format="MM/DD/YYYY",
        section_anchors={}, columns={}, currency_symbol="$",
        confidence={"name": 0.99},
    )
    fake_usage = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)

    captured = {}

    async def fake_structured_complete(wrapper, **kwargs):
        captured.update(kwargs)
        return fake_candidate, fake_usage

    monkeypatch.setattr(orch, "structured_complete", fake_structured_complete)

    client = LLMClient(api_key="k", base_url="http://x")
    # build agent and find the auto_llm closure
    agent = orch.make_live_agent(client=client)
    auto_llm = agent.llm_autodiscover

    asyncio.run(auto_llm([_fake_page()]))

    assert captured.get("timeout_s") == llm_mod.AUTODISCOVER_TIMEOUT_S
```

(Заметка: точная сигнатура `make_live_agent` — посмотри `bse/orchestrator.py:248-256`, может потребоваться `cache_dir=Path(".cache/ir")`. Используй существующую сигнатуру.)

- [ ] **Step 6: Прогнать тест — ожидается FAIL**

```bash
pytest tests/unit/test_orchestrator.py::test_auto_llm_uses_autodiscover_timeout -v
```
Ожидается: `assert None == 180.0` или KeyError, т.к. `timeout_s` не передаётся.

- [ ] **Step 7: Изменить `auto_llm` в `bse/orchestrator.py`**

Найти в `bse/orchestrator.py` (строки 201-216):
```python
    async def auto_llm(pages: list[Page]) -> BankConfigCandidate:
        joined = "\n\n".join(f"--- page {p.number} ---\n{p.text[:1500]}" for p in pages)
        prompt = (
            "Analyze the first pages of a bank statement and propose a layout "
            ...
            + joined
        )
        result, _ = await structured_complete(
            wrapper, response_model=BankConfigCandidate,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
        )
        return result
```

Заменить на:
```python
    async def auto_llm(pages: list[Page]) -> BankConfigCandidate:
        joined = "\n\n".join(f"--- page {p.number} ---\n{p.text[:1500]}" for p in pages)
        prompt = (
            "Analyze the first pages of a bank statement and propose a layout "
            "config. Identify bank name, period anchors (the exact phrase preceding "
            "the period start/end dates), date format, section anchors "
            "(phrase preceding the transactions table), column header names, "
            "currency symbol. Provide a per-field confidence score (0-1).\n\n"
            + joined
        )
        result, _ = await structured_complete(
            wrapper, response_model=BankConfigCandidate,
            messages=[{"role": "user", "content": prompt}],
            model=client.text_model,
            timeout_s=AUTODISCOVER_TIMEOUT_S,
        )
        return result
```

И добавить в импорты вверху файла (там же где `from bse.llm import ...`):
```python
from bse.llm import LLMClient, AUTODISCOVER_TIMEOUT_S, ocr_page_sync, structured_complete, vision_page_sync
```

- [ ] **Step 8: Прогнать тест — ожидается PASS**

```bash
pytest tests/unit/test_orchestrator.py::test_auto_llm_uses_autodiscover_timeout -v
```
Ожидается: `PASSED`.

- [ ] **Step 9: Прогнать весь test suite**

```bash
pytest -q
```
Ожидается: 89 baseline + 3 новых = 92 passed, 0 failed. Если что-то упало — починить (скорее всего forgotten import).

- [ ] **Step 10: Повторить repro с новой конфигурацией**

Повторить Task 1.1 шаги 2-5, но теперь с фиксом:
```bash
mv configs/banks/ixonia.yaml configs/banks/_disabled_ixonia.yaml
BSE_LOG_LEVEL=INFO python -m bse extract /tmp/ixonia_page0.pdf 2>&1 | tee /tmp/autodiscover_telemetry_after.log
mv configs/banks/_disabled_ixonia.yaml configs/banks/ixonia.yaml
rm -rf configs/banks/_autodiscovered/ 2>/dev/null
```

Проверить: `structured_complete.start ... timeout_s=180.0` в логе, terminal_status=SUCCESS (или явно low-confidence None). Если опять timeout >= 180s — гипотеза A неполная, добавить observation в спеку и оставить как known issue.

- [ ] **Step 11: Commit фикса**

```bash
git add bse/llm.py bse/orchestrator.py tests/unit/test_llm.py tests/unit/test_orchestrator.py
git commit -m "Separate timeout for bank autodiscover

structured_complete on BankConfigCandidate carries a much larger JSON
schema in the prompt than other text calls and runs longer server-side.
Give it BSE_AUTODISCOVER_TIMEOUT_S (default 180s) instead of the
generic LLM_CALL_TIMEOUT_S=90s.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

### Task 1.3: Hypothesis B fix — compact schema (ТОЛЬКО если выбрана гипотеза B)

Если телеметрия показала `prompt_chars > 8000` — выполняем этот task вместо Task 1.2.

**Files:**
- Modify: `bse/llm.py` — добавить `schema_mode` параметр в `structured_complete`.
- Modify: `bse/orchestrator.py:201-216` — передать `schema_mode="compact"` для autodiscover.
- Test: `tests/unit/test_llm.py`.

- [ ] **Step 1: Failing test на shape compact промпта**

В `tests/unit/test_llm.py`:
```python
def test_structured_complete_compact_schema_shape():
    """compact schema_mode produces a shorter system message than full."""
    from bse.llm import _schema_hint, _compact_schema_hint
    from bse.schemas import BankConfigCandidate
    full = _schema_hint(BankConfigCandidate)
    compact = _compact_schema_hint(BankConfigCandidate)
    assert len(compact) < len(full)
    for field in BankConfigCandidate.model_fields:
        assert field in compact, f"field {field} missing from compact hint"


def test_structured_complete_invalid_schema_mode_raises():
    """Unknown schema_mode value raises ValueError."""
    import asyncio
    import pytest
    from bse.llm import structured_complete
    from bse.schemas import BankConfigCandidate

    async def call():
        await structured_complete(
            wrapper=None, response_model=BankConfigCandidate,
            messages=[], model="glm-4.6", schema_mode="weird",  # type: ignore
        )
    with pytest.raises(ValueError, match="schema_mode"):
        asyncio.run(call())
```

- [ ] **Step 2: Прогнать — FAIL**

```bash
pytest tests/unit/test_llm.py::test_structured_complete_compact_schema_shape tests/unit/test_llm.py::test_structured_complete_invalid_schema_mode_raises -v
```
Ожидается: ImportError / AttributeError на `_compact_schema_hint`.

- [ ] **Step 3: Реализовать compact hint и schema_mode**

В `bse/llm.py` после `_schema_hint`:
```python
def _compact_schema_hint(model: type[BaseModel]) -> str:
    """Minimal field-only hint. Cheaper to send than full JSON Schema; trades
    schema rigour for prompt length. Use for high-frequency or large-schema
    callers (e.g. autodiscover) where the full schema dwarfs the actual data."""
    fields = []
    for name, info in model.model_fields.items():
        ann = info.annotation
        fields.append(f"- {name} ({ann})")
    field_block = "\n".join(fields)
    return (
        "Reply with a single JSON object. The required fields are:\n"
        f"{field_block}\n"
        "No prose, no markdown fences, just the JSON."
    )
```

Изменить сигнатуру `structured_complete` (строки ~263-300 в `bse/llm.py`):
```python
async def structured_complete(
    wrapper: ZaiAsyncWrapper, *,
    response_model: type[T],
    messages: list[dict],
    model: str,
    max_retries: int = 2,
    timeout_s: float = LLM_CALL_TIMEOUT_S,
    extra: dict | None = None,
    schema_mode: str = "full",
) -> tuple[T, Usage]:
    if schema_mode not in ("full", "compact"):
        raise ValueError(
            f"schema_mode must be 'full' or 'compact', got {schema_mode!r}"
        )
    schema_name = getattr(response_model, "__name__", str(response_model))
    convo = list(messages)
    hint = (
        _compact_schema_hint(response_model)
        if schema_mode == "compact" else _schema_hint(response_model)
    )
    convo = [{"role": "system", "content": hint}, *convo]
    # ... rest unchanged
```

- [ ] **Step 4: Прогнать тест — PASS**

```bash
pytest tests/unit/test_llm.py::test_structured_complete_compact_schema_shape tests/unit/test_llm.py::test_structured_complete_invalid_schema_mode_raises -v
```

- [ ] **Step 5: Включить compact для auto_llm**

В `bse/orchestrator.py` метод `auto_llm`:
```python
result, _ = await structured_complete(
    wrapper, response_model=BankConfigCandidate,
    messages=[{"role": "user", "content": prompt}],
    model=client.text_model,
    schema_mode="compact",
)
```

- [ ] **Step 6: Прогнать полный suite**

```bash
pytest -q
```
Ожидается все passed.

- [ ] **Step 7: Repro повторно**

См. Task 1.2 Step 10. Цель: prompt_chars уменьшился, elapsed < 90s.

- [ ] **Step 8: Commit**

```bash
git add bse/llm.py bse/orchestrator.py tests/unit/test_llm.py
git commit -m "Compact JSON hint for high-schema-cost LLM calls

BankConfigCandidate.model_json_schema() ballooned the autodiscover
prompt past the rate-limit throttle threshold. Add schema_mode='compact'
to structured_complete that swaps the full JSON Schema for a
field-name+type listing, and use it from orchestrator.auto_llm.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

### Task 1.4: Hypothesis C — known issue (ТОЛЬКО если C)

- [ ] **Step 1: Зафиксировать в спеке как known issue**

В `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md` дописать в конец секции Commit 1:
```
### Known issue (Hypothesis C)

Telemetry показала <числа>. Ни Hypothesis A (короткий timeout), ни B
(раздутый prompt) не объясняет latency. Подозрение: server-side throttle
для high-context calls на free tier. Workaround: pre-populate
configs/banks/<bank>.yaml вручную; не использовать autodiscover.
```

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-05-16-bse-three-tails-design.md
git commit -m "Document autodiscover timeout as known issue

Telemetry rules out both timeout-budget and prompt-bloat hypotheses;
likely server-side throttle on free tier.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

## Commit 2: `--no-html-fastpath` flag

Phase 3 из спеки. Флаг проходит CLI → eval → orchestrator → extract_engine.

### Task 2.1: CLI флаг + парсинг

**Files:**
- Modify: `bse/cli.py:18-26` (parse_args).
- Create: `tests/unit/test_cli.py`.

- [ ] **Step 1: Failing test на парсинг флага**

Создать `tests/unit/test_cli.py`:
```python
from bse.cli import parse_args


def test_eval_default_no_html_fastpath_off():
    ns = parse_args(["eval", "x.yaml"])
    assert ns.no_html_fastpath is False


def test_eval_no_html_fastpath_flag():
    ns = parse_args(["eval", "x.yaml", "--no-html-fastpath"])
    assert ns.no_html_fastpath is True


def test_eval_no_html_fastpath_compat_batch():
    ns = parse_args(["eval", "x.yaml", "--batch", "--no-html-fastpath"])
    assert ns.batch is True
    assert ns.no_html_fastpath is True
```

- [ ] **Step 2: Прогнать — FAIL**

```bash
pytest tests/unit/test_cli.py -v
```
Ожидается: `AttributeError: 'Namespace' object has no attribute 'no_html_fastpath'`.

- [ ] **Step 3: Добавить флаг в `bse/cli.py`**

Найти в `bse/cli.py` (строки 18-26):
```python
    ev = sub.add_parser("eval", help="Run evaluation against an etalon YAML.")
    ev.add_argument("etalon", help="Path to etalon YAML.")
    ev.add_argument(
        "--batch", action="store_true",
        help="Route header LLM calls through the Z.ai batch endpoint. "
             "Slower wall-clock (24h SLA) but cheaper for large bundles.",
    )
```

Добавить ниже последнего `ev.add_argument`:
```python
    ev.add_argument(
        "--no-html-fastpath", action="store_true",
        help="Disable HTML Balance Summary fast-path so header_llm runs "
             "through the LLM (and the batch endpoint, if --batch is set). "
             "Lowers metrics but exercises the full LLM path for verification.",
    )
```

- [ ] **Step 4: Прогнать тест — PASS**

```bash
pytest tests/unit/test_cli.py -v
```

- [ ] **Step 5: НЕ коммитим пока — флаг ещё не прокинут в run_eval. Идём дальше.**

### Task 2.2: Проброс через `_build_header_jobs`

**Files:**
- Modify: `bse/eval.py:166-210` (`_build_header_jobs`).
- Test: `tests/unit/test_eval.py` (создать, если нет).

- [ ] **Step 1: Failing test**

Создать `tests/unit/test_eval.py`:
```python
from dataclasses import dataclass, field
from datetime import date

from bse.eval import _build_header_jobs


@dataclass
class _FakeSpan:
    """Minimal StatementSpan stub that triggers extract_summary_from_html
    to return non-None. We bypass the real impl via monkeypatch below."""
    account_last4: str | None = "1234"
    period_start: object = field(default_factory=lambda: date(2026, 1, 1))
    period_end: object = field(default_factory=lambda: date(2026, 1, 31))
    bank_name: str | None = "X"
    pages: list = field(default_factory=list)


def test_build_header_jobs_skips_html_spans_by_default(monkeypatch):
    """Default behaviour (matches existing): spans with HTML summary are
    skipped."""
    import bse.eval as ev
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html",
        lambda span: object(),  # non-None means "HTML fast-path wins"
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, sig = _build_header_jobs(spans_by_pdf, text_model="glm-4.6")
    assert jobs == []
    assert sig == {}


def test_build_header_jobs_includes_html_spans_when_disabled(monkeypatch):
    """disable_html_fastpath=True forces a job even when HTML summary
    would have short-circuited the header_llm call."""
    import bse.eval as ev
    monkeypatch.setattr(
        "bse.extract_engine.extract_summary_from_html",
        lambda span: object(),
    )
    monkeypatch.setattr(
        "bse.extract_engine._build_header_prompt",
        lambda span, bank_config=None: "fake-prompt",
    )
    spans_by_pdf = {"f.pdf": [_FakeSpan()]}
    jobs, sig = _build_header_jobs(
        spans_by_pdf, text_model="glm-4.6", disable_html_fastpath=True,
    )
    assert len(jobs) == 1
    assert len(sig) == 1
```

- [ ] **Step 2: Прогнать — FAIL**

```bash
pytest tests/unit/test_eval.py::test_build_header_jobs_skips_html_spans_by_default tests/unit/test_eval.py::test_build_header_jobs_includes_html_spans_when_disabled -v
```
Ожидается: `TypeError: _build_header_jobs() got an unexpected keyword argument 'disable_html_fastpath'`.

- [ ] **Step 3: Изменить `_build_header_jobs` в `bse/eval.py`**

Найти в `bse/eval.py:166-210`:
```python
def _build_header_jobs(
    spans_by_pdf: dict[str, list], text_model: str,
) -> tuple[list, dict[str, str]]:
```

Заменить на:
```python
def _build_header_jobs(
    spans_by_pdf: dict[str, list], text_model: str,
    *,
    disable_html_fastpath: bool = False,
) -> tuple[list, dict[str, str]]:
```

И в теле, найти:
```python
            if extract_summary_from_html(span) is not None:
                continue
```
Заменить на:
```python
            if not disable_html_fastpath and extract_summary_from_html(span) is not None:
                continue
```

- [ ] **Step 4: Прогнать тест — PASS**

```bash
pytest tests/unit/test_eval.py -v
```

### Task 2.3: Проброс через `run_eval` и `run_eval_via_batch`

**Files:**
- Modify: `bse/eval.py:118-150`, `bse/eval.py:213-359`.

- [ ] **Step 1: Расширить `run_eval` сигнатуру**

В `bse/eval.py:118`, найти:
```python
def run_eval(etalon_path: Path) -> dict:
```
Заменить на:
```python
def run_eval(etalon_path: Path, *, disable_html_fastpath: bool = False) -> dict:
```

В этой функции `_extract_fn(pdf)` вызывается напрямую. `disable_html_fastpath` влияет на orchestrator/extract_engine — без `--batch` мы не управляем live agent через eval, потому что `bse.extract` создаёт свой агент. Нужно либо:
1. передать флаг в `_extract_fn` (но он captures `bse.extract` без параметров), либо
2. установить module-level флаг в `bse.extract_engine`, который читается в обоих early-return точках.

Проще и явнее — вариант 2: env var, читаемый extract_engine'ом.

В `bse/eval.py run_eval`:
```python
def run_eval(etalon_path: Path, *, disable_html_fastpath: bool = False) -> dict:
    import os
    if disable_html_fastpath:
        os.environ["BSE_DISABLE_HTML_FASTPATH"] = "1"
    try:
        rows = yaml.safe_load(etalon_path.read_text())
        ...  # existing body unchanged
    finally:
        if disable_html_fastpath:
            os.environ.pop("BSE_DISABLE_HTML_FASTPATH", None)
```

(Окружить весь существующий body try/finally — копируй существующий код целиком внутрь try.)

- [ ] **Step 2: Расширить `run_eval_via_batch` сигнатуру и проброс**

В `bse/eval.py:213`:
```python
async def run_eval_via_batch(etalon_path: Path) -> dict:
```
Заменить на:
```python
async def run_eval_via_batch(
    etalon_path: Path, *, disable_html_fastpath: bool = False,
) -> dict:
```

В теле, найти вызов:
```python
    jobs, sig_by_id = _build_header_jobs(
        spans_by_pdf, text_model=client.text_model,
    )
```
Заменить на:
```python
    jobs, sig_by_id = _build_header_jobs(
        spans_by_pdf, text_model=client.text_model,
        disable_html_fastpath=disable_html_fastpath,
    )
```

И в начале тела добавить (после `rows = yaml.safe_load(...)`):
```python
    import os
    if disable_html_fastpath:
        os.environ["BSE_DISABLE_HTML_FASTPATH"] = "1"
```

В конце функции (перед `return {...}`):
```python
    if disable_html_fastpath:
        os.environ.pop("BSE_DISABLE_HTML_FASTPATH", None)
```

(Просто toggle через env — orchestrator/extract_engine читают его.)

- [ ] **Step 3: Прогнать существующие тесты eval**

```bash
pytest tests/unit/test_eval.py -v
```
Ожидается: оба новых теста pass; ничего не сломалось.

### Task 2.4: HTML fast-path bypass в extract_engine

**Files:**
- Modify: `bse/extract_engine.py:738-758` (summary fast-path).
- Modify: `bse/extract_engine.py:804-811` (transactions fast-path).
- Test: `tests/unit/test_extract_engine.py` (если уже есть, дополнить; иначе создать).

- [ ] **Step 1: Failing test на bypass summary fast-path**

В `tests/unit/test_extract_engine.py` добавить (или создать файл с импортами):
```python
import os
from unittest.mock import patch


def test_disable_html_fastpath_env_skips_summary_shortcut(monkeypatch):
    """When BSE_DISABLE_HTML_FASTPATH=1, extract_statement should NOT
    return the HTML-derived summary even if extract_summary_from_html
    returns a non-None value; it should fall through to header_llm."""
    from bse import extract_engine as ee
    from bse.schemas import Summary
    from decimal import Decimal

    fake_summary = Summary(
        beginning_balance=Decimal(100), ending_balance=Decimal(100),
        deposits_total=Decimal(0), deposits_count=0,
        withdrawals_total=Decimal(0), withdrawals_count=0,
    )

    monkeypatch.setenv("BSE_DISABLE_HTML_FASTPATH", "1")
    monkeypatch.setattr(ee, "extract_summary_from_html", lambda span: fake_summary)

    # Stub the header_llm path — assert it was called instead of the
    # HTML shortcut.
    called = {"header_llm": 0}
    async def fake_header_llm(prompt):
        called["header_llm"] += 1
        from bse.schemas import Account, Period
        from datetime import date
        return (
            Account(bank="X", account_last4="1", period=Period(start=date(2026,1,1), end=date(2026,1,31))),
            fake_summary,
        )
    # extract_statement also calls extract_transactions_from_html;
    # short-circuit it to []:
    monkeypatch.setattr(ee, "extract_transactions_from_html", lambda span: [])

    # Minimal span via real schema
    from bse.schemas import StatementSpan, Page
    span = StatementSpan(
        pages=[Page(number=1, text="x", html="")],
        bank_name="X", account_last4="1",
        period_start=None, period_end=None,
    )

    async def window_llm(_p):
        return []

    import asyncio
    asyncio.run(ee.extract_statement(
        span, bank_config=None,
        header_llm=fake_header_llm, window_llm=window_llm,
    ))
    assert called["header_llm"] == 1
```

- [ ] **Step 2: Прогнать — FAIL**

```bash
pytest tests/unit/test_extract_engine.py::test_disable_html_fastpath_env_skips_summary_shortcut -v
```
Ожидается: `assert 0 == 1` — header_llm не вызван, потому что HTML fast-path сработал.

- [ ] **Step 3: Изменить extract_engine.py — обе fast-path точки**

В `bse/extract_engine.py:738`, найти:
```python
    summary_from_html = extract_summary_from_html(span)
    header: HeaderResult | None = None
    if summary_from_html is not None:
```
Заменить на:
```python
    import os
    _disable_html_fastpath = os.environ.get("BSE_DISABLE_HTML_FASTPATH") == "1"
    summary_from_html = (
        None if _disable_html_fastpath else extract_summary_from_html(span)
    )
    header: HeaderResult | None = None
    if summary_from_html is not None:
```

В `bse/extract_engine.py:804`, найти:
```python
    html_txs = extract_transactions_from_html(span)
    used_html = html_txs is not None and len(html_txs) > 0
```
Заменить на:
```python
    html_txs = (
        None if _disable_html_fastpath else extract_transactions_from_html(span)
    )
    used_html = html_txs is not None and len(html_txs) > 0
```

(Переменная `_disable_html_fastpath` уже определена выше — она в той же функции `extract_statement`.)

- [ ] **Step 4: Прогнать тест — PASS**

```bash
pytest tests/unit/test_extract_engine.py::test_disable_html_fastpath_env_skips_summary_shortcut -v
```

### Task 2.5: Wire CLI → run_eval/run_eval_via_batch

**Files:**
- Modify: `bse/cli.py:29-46`.

- [ ] **Step 1: Failing test через CLI entry point**

Можно использовать существующие тесты `test_cli.py` — добавить:
```python
def test_eval_cli_passes_no_html_fastpath_to_run_eval(monkeypatch):
    captured = {}
    def fake_run_eval(path, *, disable_html_fastpath=False):
        captured["disable_html_fastpath"] = disable_html_fastpath
        return {"aggregate": {}}
    monkeypatch.setattr("bse.eval.run_eval", fake_run_eval)
    from bse.cli import main
    main(["eval", "x.yaml", "--no-html-fastpath"])
    assert captured["disable_html_fastpath"] is True
```

- [ ] **Step 2: Прогнать — FAIL**

Ожидается: captured пустой (или TypeError если main не пробрасывает kwarg).

- [ ] **Step 3: Изменить `main()` в `bse/cli.py`**

Найти в `bse/cli.py`:
```python
    if ns.cmd == "eval":
        if ns.batch:
            import asyncio
            from bse.eval import run_eval_via_batch
            report = asyncio.run(run_eval_via_batch(Path(ns.etalon)))
        else:
            from bse.eval import run_eval
            report = run_eval(Path(ns.etalon))
```
Заменить на:
```python
    if ns.cmd == "eval":
        kw = {"disable_html_fastpath": ns.no_html_fastpath}
        if ns.batch:
            import asyncio
            from bse.eval import run_eval_via_batch
            report = asyncio.run(run_eval_via_batch(Path(ns.etalon), **kw))
        else:
            from bse.eval import run_eval
            report = run_eval(Path(ns.etalon), **kw)
```

- [ ] **Step 4: Прогнать тест — PASS**

```bash
pytest tests/unit/test_cli.py -v
```

### Task 2.6: Полный test suite

- [ ] **Step 1: Прогнать всё**

```bash
pytest -q
```
Ожидается: 89 + (3 cli + 2 eval + 1 extract_engine + 1 cli wire = 7) = 96 passed.

Если что-то упало — починить.

### Task 2.7: Live verification на реальном Z.ai

- [ ] **Step 1: Прогон**

```bash
BSE_LOG_LEVEL=INFO python -m bse eval data/ixonia_etalon.yaml --batch --no-html-fastpath 2>&1 | tee /tmp/eval_batch_nofastpath.log
```

- [ ] **Step 2: Чек-лист**

```bash
grep -E "header_jobs=|batch.submit|batch.poll|batch.fetch|balance_pass_rate|summary_match_score|tx_count_match_rate" /tmp/eval_batch_nofastpath.log
```
Должно быть:
- `header_jobs=N` где N > 0
- `batch.submit jobs=N batch_id=...`
- `batch.poll ... status=in_progress` (минимум один)
- `batch.poll ... terminal status=completed`
- `batch.fetch ... results=N` где N == header_jobs
- финальный aggregate с метриками (ожидаемо ниже baseline 0.9/1.0/0.9)

- [ ] **Step 3: Записать наблюдение в спеку**

В `docs/superpowers/specs/2026-05-16-bse-three-tails-design.md` дописать в конец Commit 2 секции:
```
### Live batch verification (data: Ixonia)
header_jobs=N, batch_id=..., terminal_status=completed (или ...).
Метрики при --no-html-fastpath: balance_pass_rate=X, summary_match_score=Y,
tx_count_match_rate=Z (vs baseline 0.9/1.0/0.9).
```

- [ ] **Step 4: Commit код + spec update**

```bash
git add bse/cli.py bse/eval.py bse/extract_engine.py tests/unit/test_cli.py tests/unit/test_eval.py tests/unit/test_extract_engine.py docs/superpowers/specs/2026-05-16-bse-three-tails-design.md
git commit -m "--no-html-fastpath flag for bse eval

Force header_llm and transaction-extract paths to go through the LLM
even when an HTML Balance Summary / transactions table is present.
Combined with --batch this exercises the real Z.ai batch submit/poll/
fetch cycle on Ixonia (otherwise zero header_jobs hit the endpoint).

Disable is propagated via BSE_DISABLE_HTML_FASTPATH env var so it
reaches the extract_engine fast-path checks without re-threading the
flag through every closure.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

## Commit 3: README.md

Пишется последним, потому что описывает флаги/env vars из commit 1 и 2.

### Task 3.1: README

**Files:**
- Create: `README.md` в корне.

- [ ] **Step 1: Перепроверить актуальное состояние CLI и env vars**

```bash
python -m bse --help && echo --- && python -m bse extract --help && echo --- && python -m bse eval --help
```
Сохранить вывод в голове / запомнить флаги для копирования.

```bash
grep -nE "os.environ.get\(" bse/llm.py bse/batch.py bse/cli.py bse/eval.py
```
Зафиксировать актуальный список env vars.

- [ ] **Step 2: Создать README**

`README.md` в корне `/Users/n0d3/dev/dobs-test/`:

```markdown
# bse (Bank Statement Extractor)

Извлечение структурированных данных из PDF банковских выписок через
GLM-4.6 / GLM-OCR / GLM-4.6V (Z.ai SDK).

## Install

Требуется Python 3.12+.

\`\`\`bash
pip install -e .
\`\`\`

`.env` в корне репозитория:

\`\`\`
ZAI_API_KEY=<your-key>
# опционально:
# ZAI_BASE_URL=https://api.z.ai/api/paas/v4
\`\`\`

## CLI

### Extract одной выписки

\`\`\`bash
python -m bse extract <pdf> [--txt <ocr.txt>]
\`\`\`

Возвращает JSON с `statements`, `transactions`, `reconciliation`, `usage`.

### Eval против etalon

\`\`\`bash
python -m bse eval <etalon.yaml>
\`\`\`

Возвращает `aggregate` report: `balance_pass_rate`, `summary_match_score`,
`tx_count_match_rate`, `n_statements`.

### Eval через batch endpoint

\`\`\`bash
python -m bse eval <etalon.yaml> --batch
\`\`\`

Маршрутизирует header LLM-вызовы через Z.ai `/v1/chat/completions` batch
API (JSONL upload + до 24 ч SLA, дешевле для больших bundle'ов). Если
все span'ы покрыты HTML fast-path, `header_jobs=0` и реального обращения
к batch endpoint не происходит.

### Принудительно отключить HTML fast-path

\`\`\`bash
python -m bse eval <etalon.yaml> --no-html-fastpath
python -m bse eval <etalon.yaml> --batch --no-html-fastpath
\`\`\`

Совмещается с `--batch`. Полезно для проверки полного LLM-пути на
Ixonia (где HTML Balance Summary иначе экранирует header_llm). Метрики
ожидаемо ниже, чем при включённом fast-path.

## Тесты

\`\`\`bash
pytest -q
\`\`\`

## Env vars

| Имя | Default | Описание |
|---|---|---|
| `ZAI_API_KEY` | — | required |
| `ZAI_BASE_URL` | `https://api.z.ai/api/paas/v4` | endpoint |
| `BSE_LLM_TIMEOUT_S` | `90` | общий таймаут одного LLM-вызова |
| `BSE_AUTODISCOVER_TIMEOUT_S` | `180` | таймаут для autodiscover банка (NOT SHIPPED: telemetry chose "не повторилось", see spec Observations) |
| `BSE_TEXT_MAX_CONCURRENCY` | `3` | concurrent GLM-4.6 calls (alias: `BSE_LLM_MAX_CONCURRENCY`) |
| `BSE_VISION_MAX_CONCURRENCY` | `10` | concurrent GLM-4.6V calls |
| `BSE_ZAI_MAX_RETRIES` | `3` | httpx-level retries в `ZaiClient` |
| `BSE_DISABLE_HTML_FASTPATH` | unset | если `1`, отключает HTML fast-path (то же, что `--no-html-fastpath`) |
```

Если в commit 1 выбрана Hypothesis B (не A) — убрать строку про `BSE_AUTODISCOVER_TIMEOUT_S`.
Если в commit 1 выбрана Hypothesis C — убрать и эту строку.

- [ ] **Step 3: Sanity check**

```bash
ls README.md && wc -l README.md
```
Ожидается файл существует, ~70-90 строк.

```bash
python -m bse --help && echo --- && python -m bse eval --help
```
Сверить, что флаги в README соответствуют выводу `--help`. Если расхождение — поправить README.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "README: install, CLI (extract, eval, --batch, --no-html-fastpath)

Was missing entirely. Document install, the three CLI subcommands,
all eval flags, and runtime env vars (ZAI_*, BSE_*).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
```

---

## Self-review checklist

- [x] **Spec coverage:** Commit 1 = Phase 2 (telemetry + одна из A/B/C), Commit 2 = Phase 3 (`--no-html-fastpath`), Commit 3 = README. Все три цели спеки покрыты.
- [x] **Placeholder scan:** Нет `TBD`, `TODO`, "implement later". Числа observation заполняются на Step 6 Task 1.1 — это намеренный плейсхолдер, который заполняет engineer перед коммитом.
- [x] **Type consistency:** `disable_html_fastpath: bool = False` везде; `AUTODISCOVER_TIMEOUT_S` импортируется из `bse.llm`; `BSE_DISABLE_HTML_FASTPATH` env var consistent в eval + extract_engine.
- [x] **Sequencing:** Task 2.4 ставит env var в extract_engine — Task 2.3 в eval. Test 2.4 monkeypatch'ит env var напрямую, не зависит от Task 2.3. Test 2.5 (CLI wire) monkeypatch'ит `bse.eval.run_eval`, не зависит от Task 2.3 поведения.
- [x] **No assumptions:** для гипотезы выбираем по реальной телеметрии (Task 1.1), не догадкам. Engineer выполняет только один из Task 1.2 / 1.3 / 1.4.

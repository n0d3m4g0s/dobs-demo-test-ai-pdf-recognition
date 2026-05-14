# Bank Statement Extraction Agent: Design

Тестовое задание dobs.ai "Option 4: Bank Statement Extraction Agent". Эта спека описывает архитектуру решения, контракты между компонентами, evaluation harness и demo-план. План имплементации (порядок задач, фазы) будет в отдельном документе writing-plans.

## 1. Goal и scope

Функция `extract(pdf_path, txt_path=None)` принимает банковскую выписку или bundle подряд идущих выписок, возвращает структурированные данные:

- одиночная выписка -> `dict` ровно по schema из ТЗ (поля `account`, `summary`, `transactions`, плюс наши расширения);
- bundle из нескольких выписок -> `list[dict]` таких же объектов.

Обязательные требования (из ТЗ):

- Значения берутся из документа; галлюцинации недопустимы.
- Reconciliation `beginning + Σdeposits − Σwithdrawals = ending` явно проверяется и сообщается при провале.
- Generalization без правок кода для новых банков и layout'ов.

Подтверждённые в обсуждении с интервьюером решения:

- Гибридный return-type (см. выше).
- Сегментация bundle на нашей стороне.
- OCR на нашей стороне; `txt_path` не гарантирован в проде.
- Несколько счетов одного клиента в одном PDF -> N statement-ов (по одному на (account_last4, period)).
- Reconciliation провал не блокирует выдачу; помечается `reconciled: false` и delta для human review.
- Допустимо расширять output (`reconciliation`, `confidence`, `source_bbox`, `redacted`).
- LLM по API ок (Z.ai в роли стартового провайдера); OCR self-hosted/API ок; сторонние SaaS-OCR (Reducto, LandingAI, Tensorlake) не используем.
- Прототип one-provider; мультипровайдерность в backlog.
- Жёсткого лимита времени нет; цель — качество.

Out of scope для MVP:

- Авторизация, multi-tenant, persistent DB.
- Поддержка форматов кроме PDF.
- Корпоративный observability stack (Langfuse / OTel).

## 2. Архитектурный обзор

Семь логических слоёв; вышестоящий зависит только от нижестоящих.

```
L7  Streamlit UI / CLI
L6  Public API: extract(pdf_path, txt_path=None) -> dict | list[dict]
L5  Orchestrator: StatementExtractionAgent
L4  Bank Config & Auto-Discovery
L3  Extraction Engine (SLIDE map-reduce, Pydantic reconcile validator)
L2  Segmentation (anchor scanner + LLM fallback)
L1  Ingest & OCR cascade (PyMuPDF -> GLM-OCR via Z.ai API -> GLM-4.6V)
```

Сквозные сервисы:

- **LLM client** (Instructor over OpenAI-compatible Z.ai endpoint) — общий для L2 fallback, L3 extraction, L4 auto-discovery.
- **Cache** в `.cache/` по `md5(pdf)` для IR и для extraction-результатов.
- **Structured logging** (`structlog`) в `.cache/runs/<md5>.jsonl` для Streamlit agent trace и post-mortem.

Reconciliation петля распределена: validator живёт в Pydantic-схеме (L3), retry-обвязку даёт Instructor (L5), решение о селективном перепарсе принимает Orchestrator.

## 3. Внутреннее представление (IR)

Единый контракт между L1 и всем выше. Не зависит от пути извлечения (text-layer / OCR / vision).

```python
class WordBBox(BaseModel):
    text: str
    page: int
    x: float; y: float; w: float; h: float

class Page(BaseModel):
    number: int
    text: str                                    # reading-order текст
    words: list[WordBBox]
    source: Literal["text_layer", "ocr", "vision"]
    confidence: float                            # 1.0 для text-layer, иначе из OCR

class Document(BaseModel):
    pages: list[Page]
    md5: str
```

## 4. L1 Ingest & OCR Cascade

Одна страница за раз; единое IR на выходе. Кэш по `(md5, page_number)`.

```
PyMuPDF.get_text("words")
  ├─ >=30 слов И reading-order entropy < 0.3 -> Page(source="text_layer")
  └─ иначе
      |
      v
  GLM-OCR via Z.ai API на page-PNG
      ├─ непустой output -> Page(source="ocr")
      └─ иначе
          |
          v
      GLM-4.6V vision на page-PNG (last-resort)
          -> Page(source="vision")
```

Параметры reading-order entropy: доля back-jumps по `y`-координате слов превысила 0.3 от общего числа слов. Эмпирически подкручиваем на этапе валидации на sample.

Bbox для каждой страницы:

- text-layer ветка: bbox каждого слова из PyMuPDF;
- OCR ветка: парсим разметку `<|begin_of_box|>...<|end_of_box|>` GLM-OCR output;
- vision ветка: модель просят возвращать bbox для ключевых элементов, ловим best-effort.

`txt_path` от пользователя: если передан и его длина пропорциональна числу страниц PDF, используем как дополнительный источник вместо PyMuPDF text-layer (но всё равно режем по страницам через page-anchor detection в OCR-тексте). Это вариант "хороший внешний OCR доступен".

## 5. L2 Bundle Segmentation

Выход: `list[StatementSpan]`, каждый span это набор страниц одного statement-а + метаданные.

Detector-anchors (case-insensitive, robust к OCR-шуму):

- `r"beginning balance as of\s+(\d{2}/\d{2}/\d{4})"` — старт периода и дата;
- `r"ending balance as of\s+(\d{2}/\d{2}/\d{4})"` — конец и дата;
- `r"account number[:\s]+[*X]*(\d{3,4})"` — last4 (учёт маскинга);
- `r"page\s+(\d+)\s+of\s+(\d+)"` или `r"page\s+(\d+)"` — стартовая страница 1 -> новый statement.

Якоря банк-specific берутся из L4 bank-config (`period_anchors`, `section_anchors`); вышеперечисленное — generic fallback.

Правила группировки:

1. Сканируем страницы по порядку.
2. Страница с `Beginning Balance as of <date>` или `Page 1 of N` открывает новый span (предыдущий закрывается автоматически предшествующей страницей).
3. Ключ группировки `(account_last4, period_start, period_end)`. Один и тот же ключ на разных страницах -> страницы того же statement-а.
4. `account_last4` собираем со всех страниц span'а; берём самое полное значение (например, `XXXXXX4664` важнее чем просто `4664`).

LLM-fallback (только при провале detector'а):

- Триггеры: `Page 1 of N` без сопутствующего `Beginning Balance`; ни одного из anchor'ов не сматчилось; aбсурдные результаты (один span на весь bundle ясно длиннее одной выписки).
- Один tool-call на 1-2 первых страницах:

```python
class DetectedSpan(BaseModel):
    page_start: int
    page_end: int | None
    account_last4: str | None
    period_start: date | None
    period_end: date | None

class SegmentationResult(BaseModel):
    spans: list[DetectedSpan]
    confidence: float
    reasoning: str
```

Контракт L2 -> L3:

```python
class StatementSpan(BaseModel):
    pages: list[Page]
    account_last4: str | None
    period_start: date | None
    period_end: date | None
    bank_name: str | None
    detection_method: Literal["anchor", "llm_fallback"]
```

Edge cases, заложенные в дизайн:

- одиночный statement без `Page 1 of N` -> один span на весь документ;
- два sub-account-а одного клиента (как `4664` + `4623` в sep-2024 Ixonia) -> два span-а;
- continuation pages без summary -> приклеиваются к предыдущему открытому span'у;
- bundle без явных разделителей -> один span; reconciliation провалится и пометит для human review.

## 6. L3 Extraction Engine

Вход: один `StatementSpan`, опциональный `BankConfig`. Выход: `Statement` (см. Pydantic-схему ниже).

### 6.1 Pydantic-схемы

```python
class Period(BaseModel):
    start: date
    end: date

class Account(BaseModel):
    bank: str | None
    account_last4: str | None
    period: Period

class Summary(BaseModel):
    beginning_balance: Decimal
    ending_balance: Decimal
    deposits_total: Decimal
    deposits_count: int
    withdrawals_total: Decimal
    withdrawals_count: int

class BBox(BaseModel):
    page: int
    x: float; y: float; w: float; h: float

class Transaction(BaseModel):
    date: date
    description: str
    deposit: Decimal | None
    withdrawal: Decimal | None
    running_balance: Decimal | None
    source_bbox: BBox | None
    redacted: bool = False

class Reconciliation(BaseModel):
    ok: bool
    delta: Decimal              # ending - (beginning + Σdeposits - Σwithdrawals)
    iterations: int
    reason: str | None

class Statement(BaseModel):
    account: Account
    summary: Summary
    transactions: list[Transaction]
    reconciliation: Reconciliation
    confidence: float

    @model_validator(mode="after")
    def _reconcile(self) -> Self:
        deposits = sum((t.deposit or 0 for t in self.transactions), Decimal(0))
        withdrawals = sum((t.withdrawal or 0 for t in self.transactions), Decimal(0))
        expected = self.summary.beginning_balance + deposits - withdrawals
        delta = self.summary.ending_balance - expected
        if abs(delta) > Decimal("0.01"):
            raise ValueError(f"Balance equation off by {delta}; "
                             f"expected ending {expected}, got {self.summary.ending_balance}")
        return self
```

Validator бросает `ValueError`, который Instructor подхватывает и инжектит в retry. После исчерпания retry агент собирает Statement вручную с `reconciliation.ok=False` (минуя validator через `model_construct`), чтобы не блокировать выдачу наружу.

### 6.2 Pipeline

```
StatementSpan
  |
  v
[3a] Header extraction (1 LLM-вызов на первую страницу)
     response_model = HeaderResponse(Account, Summary)
  |
  v
[3b] SLIDE map: sliding-window 30 строк, overlap 4, sticky header
     N окон обрабатываются параллельно через asyncio.gather
     каждое окно: tool-call, response_model = WindowResponse(transactions: list[Transaction])
  |
  v
[3c] Reduce:
     - конкатенация окон
     - де-дуп по (date, amount, description-fuzzy-hash) с Hungarian matching на overlap'ах
     - сортировка по date, затем по running_balance (если есть)
     - bbox-привязка: для каждой транзакции находим её строку в IR span'а
       по (text, amount) и берём bbox этой строки
  |
  v
[3d] Reconciliation (Pydantic model_validator)
  |
  v (на ValueError)
[3e] Instructor retry с инъекцией delta в промпт
     max_retries = 2

     Если running_balance заполнено для >= 80% транзакций: selective re-extract —
     находим первую строку где
     running_balance[i] != running_balance[i-1] + deposit - withdrawal,
     перепарсим окно вокруг неё (window=30, центрированное на проблемной строке).

     Иначе: перепарсим всю выписку с подсказкой про delta
     (полный SLIDE-проход с инжекцией delta в каждом окне).

     После exhausted retries:
       Statement.model_construct(reconciliation.ok=False, ...)
```

### 6.3 SLIDE-параметры

- Window = 30 строк (середина диапазона 25-40, рекомендация ресёрча).
- Overlap = 4 строки.
- Sticky header = строка-заголовок таблицы (берётся из L4 bank-config или из anchor-detect) + bank_name + account_last4.

### 6.4 Что НЕ делает L3

- Не вызывает OCR (это L1, через IR).
- Не сегментирует bundle (это L2).
- Не выбирает модель/конфиг (это L5/L4).

## 7. L4 Bank Config & Auto-Discovery

### 7.1 YAML-конфиги

`configs/banks/<bank-slug>.yaml`:

```yaml
name: Ixonia Bank
aliases: [IxoniaBank, Ixonia, "Ixonia Bank, WI"]
detection:
  required_tokens: ["Ixonia Bank", "ixoniabank.com"]
  account_format: "XXXXXX####"

period:
  date_format: "%m/%d/%Y"
  period_anchors:
    start: "Beginning Balance as of"
    end: "Ending Balance as of"

table:
  section_anchors:
    transactions: ["MISCELLANEOUS DEBITS & CREDITS"]
    checks: ["CHECKS PAID"]
    fees: ["SERVICE CHARGES"]
  columns:
    date: ["Date"]
    description: ["Description"]
    deposit: ["Deposits", "Credits"]
    withdrawal: ["Withdrawals", "Debits"]
    balance: ["Balance"]
  date_in_description: false

currency:
  default: USD
  symbol: "$"

quirks:
  redaction_token: "█"
  trailing_total_line: false
```

### 7.2 Bank-detection

L5 после L1 ingest читает текст первой страницы и проверяет `detection.required_tokens` каждого YAML-конфига. Первое срабатывание -> найден; иначе -> `auto_discovery`.

### 7.3 Auto-Discovery

Один tool-call (промпт описан в Секции 5 design discussion). Output:

```python
class BankConfigCandidate(BaseModel):
    name: str
    aliases: list[str]
    period_anchors: dict[str, str]
    date_format: str
    section_anchors: dict[str, list[str]]
    columns: dict[str, list[str]]
    currency_symbol: str
    confidence: dict[str, float]   # per-field confidence
```

При `min(confidence.values()) > 0.7` — сериализуем в `configs/banks/_autodiscovered/<bank-slug>.yaml` с `auto_discovered: true` и `generated_at: <iso8601>`. На следующих прогонах того же банка переиспользуется как обычный конфиг.

При низкой confidence (хотя бы одно поле < 0.7) либо полном провале auto-discovery (exception, пустой ответ, неполные поля) -> работаем без bank-config: L3 промпты получают generic-инструкции "this is a bank statement, infer layout yourself". Это деградация, не блокер.

### 7.4 Чего НЕТ в bank-config

- Конкретных regex-экстракторов (противоречит "no code changes").
- Логики подсчёта транзакций (L3 универсальный).
- Имени модели/провайдера (L5 знает).

## 8. L5 Orchestrator и L6 Public API

```python
class ExtractionResult(BaseModel):
    statements: list[Statement]
    bundle: bool
    document_md5: str
    total_pages: int
    total_extraction_seconds: float
    total_cost_usd: float


class StatementExtractionAgent:
    def __init__(self, llm_client, ocr_client, bank_configs):
        ...

    async def run(self, pdf_path, txt_path=None) -> ExtractionResult:
        doc = ingest(pdf_path, txt_path, self.ocr)
        bank_cfg = detect_bank(doc.pages[0], self.banks) or \
                   await autodiscover_bank(doc.pages[:2], self.llm)
        spans = segment_bundle(doc, bank_cfg, llm_fallback=self.llm)
        statements = await asyncio.gather(*[
            self._extract_one(span, bank_cfg) for span in spans
        ])
        return ExtractionResult(
            statements=statements,
            bundle=len(statements) > 1,
            ...
        )


def extract(pdf_path: str, txt_path: str | None = None) -> dict | list[dict]:
    agent = StatementExtractionAgent(...)
    result = asyncio.run(agent.run(pdf_path, txt_path))
    dicts = [s.model_dump(mode="json") for s in result.statements]
    return dicts if result.bundle else dicts[0]
```

Error handling: `extract()` всегда возвращает успешный результат. Reconciliation провалы помечаются `reconciliation.ok=False`. Полностью нечитаемый документ -> dict с пустым `transactions=[]` и `reconciliation.ok=False, reason="document unreadable"`.

CLI:

```bash
python -m bse extract path/to.pdf > out.json
python -m bse extract path/to.pdf --txt path/to.txt > out.json
python -m bse eval data/ixonia_etalon.yaml
streamlit run app.py
```

## 9. L7 Streamlit Demo

`app.py` — drag&drop + две колонки + панель сверху.

Top-bar: PDF upload, bank detected, mode (cached/fresh), Run button.

Левая колонка: PDF preview через `streamlit-pdf-viewer` с annotations из `source_bbox` каждой транзакции выбранного statement-а. Клик по строке транзакции в правой колонке -> подсветка её bbox.

Правая колонка (tabs):

1. **JSON** — отрендеренный output.
2. **Transactions** — `st.dataframe` со списком транзакций; expandable details; selection -> подсветка bbox в PDF.
3. **Eval** — кнопка "Run eval on Ixonia etalon"; результат — `st.dataframe` с pandas Styler (зелёное совпадение, красное расхождение, серое отсутствие); агрегаты внизу.
4. **Trace** — стрим из `.cache/runs/<md5>.jsonl` через `st.write_stream`; `st.status` блоки для Ingest / Segment / Header / SLIDE windows / Reconcile / Retries / Done.

Top metrics row: Reconciliation status badge (`st.metric` с ✓/✗ + delta), Cost USD, Latency s.

**Reprocess-handle** (по решению пользователя добавлен как 5-й wow-компонент): на табе Transactions у каждой строки кнопка "Re-extract row". Callback берёт `source_bbox`, генерирует cropped page-PNG, шлёт в GLM-4.6V одним vision-вызовом с tool-callom, response_model = Transaction. Обновляет соответствующую запись в session_state, пересчитывает reconciliation.

Что в demo НЕ включаем: A/B diff (нет мультипровайдера в прототипе), confidence heatmap (overkill для 10 etalon).

## 10. Evaluation Harness

### 10.1 Ground truth формат

`data/ixonia_etalon.yaml` — 10 строк из etalon-таблицы ТЗ:

```yaml
- statement_id: 1
  pdf: Binder2_Redacted.pdf
  period_start: 2025-04-01
  period_end: 2025-04-30
  account_last4: "4664"
  bank: "Ixonia Bank"
  summary:
    beginning_balance: 597068.70
    ending_balance: 509121.59
    deposits_total: 1214254.05
    deposits_count: 81
    withdrawals_total: 1302201.16
    withdrawals_count: 111
  total_transactions: 192
- statement_id: 2
  ...
```

### 10.2 Метрики

1. **`balance_pass_rate`** (per-statement, главная) — доля statement-ов с `reconciliation.ok=True` (delta <= $0.01).
2. **`summary_exact_match`** — exact match каждого поля `summary` против etalon; 6 полей × 10 = 60 cells.
3. **`period_account_exact_match`** — exact match для `period.start`, `period.end`, `account_last4`; 3 × 10 = 30 cells.
4. **`reconciliation_internal_consistency`** — `summary.beginning + summary.deposits_total - summary.withdrawals_total == summary.ending`; работает без ground truth (для unseen).

Eval-report сохраняется в `eval_reports/<timestamp>.json` для версионирования прогресса. На прогоне в Streamlit отображается live-table.

### 10.3 Unseen statements

Перед демо скачиваем 2-3 sample-statements от других банков (Chase / BoA / Wells Fargo) из открытых источников их customer support. Создаём `data/<bank>_etalon.yaml` по образцу выше (минимум summary + period). Harness работает без изменений.

### 10.4 Что НЕ берём в harness

TEDS / GriTS / ANLS\* — нет ground truth по transactions[]. LLM-as-judge — слишком дорого и шумно для N=10. FinanceBench / DocVQA — не наш домен.

## 11. Тестирование

```
tests/
├── unit/                    # моки LLM, изолированные тесты L1-L4
├── integration/             # синтетический PDF (reportlab) на 3 стр, end-to-end
└── etalon/                  # @pytest.mark.live; реальные LLM-вызовы
                             # initial thresholds: balance_pass_rate >= 0.7,
                             # summary_exact_match >= 0.85
                             # калибруются на первом успешном прогоне
```

Unit-тесты покрывают: каскад ingest, bank detection, anchor segmentation, validator reconciliation, де-дуп окон SLIDE, auto-discovery JSON-парсинг.

## 12. Структура репозитория

```
dobs-test/
├── README.md
├── pyproject.toml
├── bse/                              # package
│   ├── __init__.py                   # public API: extract()
│   ├── ingest.py                     # L1
│   ├── segment.py                    # L2
│   ├── extract_engine.py             # L3
│   ├── bank_config.py                # L4
│   ├── orchestrator.py               # L5
│   ├── llm.py                        # Instructor + Z.ai client
│   ├── schemas.py                    # все Pydantic-модели + validators
│   ├── eval.py                       # eval-harness
│   └── cli.py                        # python -m bse
├── app.py                            # Streamlit
├── configs/banks/                    # YAML configs
├── data/                             # etalon + sample PDFs
├── tests/
└── docs/superpowers/specs/           # эта спека
```

## 13. Зависимости

- Python 3.11+
- `pymupdf`, `pillow` — PDF и raster.
- `instructor`, `pydantic`, `openai` — LLM-обвязка (OpenAI SDK через `base_url=https://api.z.ai/api/paas/v4`).
- `streamlit`, `streamlit-pdf-viewer`, `pandas` — UI.
- `pyyaml`, `structlog`, `tenacity` — вспомогательное (Decimal в stdlib).
- `pytest`, `pytest-asyncio`, `reportlab` (для test fixtures) — тесты.

## 14. Известные риски и митигации

| Риск | Митигация |
|---|---|
| Z.ai cloud без strict-JSON | Tool-calling mode + Pydantic post-validate + Instructor retry; плоская схема без глубоких nested |
| GLM-4.6 путает колонки на сложных layout'ах | Sticky header в каждом окне + reconciliation gate; selective re-extract по running_balance |
| Auto-discovery без unseen-данных не проверяется | Скачиваем 2-3 sample-statements других банков до демо; вручную создаём etalon-yaml |
| N=10 etalon — шумные метрики | Сообщаем confidence interval; обозначаем "self-reported on N=10"; готовы расширить etalon до 30+ |
| reconciliation.ok=False может "уйти незамеченным" | Жёсткая красная подсветка в Streamlit; раздел "Known failure modes" в README; structured logs в .cache/runs/ |
| Стоимость auto-discovery + 10 statements | Кэш IR по md5; reuse extraction-кэша между прогонами eval; LLM-fallback в L2 только при провале detector'а |
| GLM-OCR через Z.ai может ловить rate-limit на больших bundle | Параллелизация в SLIDE с asyncio.Semaphore (default 5 concurrent calls); экспоненциальный backoff |

## 15. Что НЕ берём в MVP

- LangGraph / Microsoft Agent Framework / OpenAI Agents SDK / DSPy / CrewAI / Pydantic AI — overkill для одного extract-verify цикла.
- Constrained decoding self-hosted (vLLM + xgrammar) — добавит дни на развёртывание.
- Fine-tuning собственной модели — недостаточно данных.
- Regex-based template-parsing — устарел (см. ресёрч).
- LayoutLM / Donut / Camelot / Tabula / Tesseract — устарели.
- A/B diff между моделями в demo (нет мультипровайдера в прототипе).
- Confidence heatmap в demo — overkill для N=10.
- Корпоративный observability (Langfuse / OpenTelemetry) — backlog.

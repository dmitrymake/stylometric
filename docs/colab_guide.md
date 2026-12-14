# Запуск Stylo на Google Colab (вручную и с помощью LLM-агента)

Это руководство позволяет быстро поднять **Stylo** на бесплатных или Pro-ресурсах **Google Colab** (CPU, T4, L4, A100) — либо вручную в браузерном ноутбуке, либо автоматически через LLM-агента (Claude Code, Codex, Gemini / Antigravity) с `google-colab-cli`.

> **Принцип чистоты данных:** исходные литературные и приватные тексты **никогда** не коммитятся в Git и не сохраняются в публичных отчётах. В репозиторий попадают только код, конфигурации и агрегированные JSON-результаты.

---

## Вариант 1. Быстрый старт в браузере (Google Colab Notebook)

Откройте новый ноутбук на [colab.research.google.com](https://colab.research.google.com/) (при необходимости включите GPU: *Среда выполнения → Сменить среду выполнения → T4 / L4*) и выполните три ячейки.

### Ячейка 1 — установка Stylo и модели spaCy

```bash
%%bash
set -euo pipefail
git clone https://github.com/dmitrymake/stylometric.git /content/stylometric
cd /content/stylometric

# Установка Stylo с зависимостями из lock-файла (на Colab по умолчанию Python 3.11/3.12)
pip install -q uv
uv pip install --system --no-build-isolation -e ".[dev]"
python3 -m spacy download ru_core_news_lg -q
```

> Если нужны контекстные эмбеддинги или LoRA-адаптеры (`torch`, `transformers`, `peft`), доустановите:
> ```bash
> uv pip install --system peft transformers accelerate
> ```
> При работе с `transformers >= 5.x` Stylo автоматически добавляет `BOS`/`EOS` в чанкинг `EmbeddingBlock` (если метод `build_inputs_with_special_tokens` отсутствует в токенизаторе).

### Ячейка 2 — проверка рабочего пути на синтетическом корпусе

```bash
%%bash
cd /content/stylometric
python3 scripts/make_demo_corpus.py --output local/demo
stylo analyze --config local/demo/case.yaml --target-work unknown/target_periodic
```

Команда создаст вымышленный корпус, прогонит проверку на утечки, обучит `work_balanced` модели (LR и Cosine-Delta отдельно) и выведет путь к JSON/HTML-отчёту в `local/demo/results/`.

### Ячейка 3 — свой корпус и проверка спорного текста

Положите тексты в UTF-8 (одно произведение = один `.txt`-файл):

```text
/content/stylometric/input/
├── author_a/
│   ├── work_01.txt
│   ├── work_02.txt
│   └── work_03.txt
├── author_b/
│   ├── work_01.txt
│   ├── work_02.txt
│   └── work_03.txt
└── unknown/
    └── target.txt
```

Создайте конфиг `local/case.yaml` и запустите анализ:

```bash
%%bash
cd /content/stylometric
cat <<'YAML' > local/case.yaml
deployment:
  candidate_authors: [author_a, author_b]
evaluation:
  training_weighting: work_balanced
paths:
  data: local/case/data
  docs: local/case/results
YAML

stylo analyze --config local/case.yaml --target-work unknown/target
```

Скачайте только итоговый JSON/HTML-отчёт из `local/case/results/` (не сырые тексты).

---

## Вариант 2. Автоматический запуск с помощью LLM-агента (`google-colab-cli`)

Если вы работаете в терминале с AI-ассистентом (Claude Code, Codex, Antigravity и др.), агент может сам арендовать VM в Colab, загрузить код, провести тяжёлые вычисления на GPU/CPU, забрать агрегированный JSON и остановить VM.

### Шаг 1 — один раз установить и авторизовать `google-colab-cli` локально

```bash
uv tool install google-colab-cli
# либо: pip install google-colab-cli
```

Авторизация через Application Default Credentials (наиболее надёжна для агентов; нужны все 4 scope):

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

Проверка баланса и активных сессий:

```bash
colab usage
colab sessions
```

### Шаг 2 — базовый цикл работы агента с Colab

```bash
# 1. Поднять сессию (CPU, T4, L4 или A100 — всегда задавайте явное имя -s)
colab new -s stylo-run --gpu L4

# 2. Загрузить исходники/скрипт на VM (рабочая директория на VM — /content)
tar -czf /tmp/stylo_src.tar.gz src/stylo pyproject.toml configs
colab upload -s stylo-run /tmp/stylo_src.tar.gz /content/stylo_src.tar.gz

# 3. Выполнить локальный Python-скрипт на удалённом ядре (--timeout 0 для длинных задач)
colab exec -s stylo-run --timeout 0 -f local/run_experiment.py

# 4. Скачать только агрегированный JSON-отчёт
colab download -s stylo-run /content/results.json local/results.json

# 5. ОБЯЗАТЕЛЬНО остановить VM после расчёта, чтобы не сжигать compute units
colab stop -s stylo-run
colab sessions
```

> **Совет по GPU:** на Turing `T4` (compute capability `< 8.0`) используйте `torch.float16` вместо `bfloat16` (эмулируемый `bf16` на T4 работает в 5–10 раз медленнее). На `L4` / `A100` используйте `torch.bfloat16`.

---

## Вариант 3. Готовый промпт для LLM-агента (скопировать и вставить)

Передайте этот промпт своему coding-агенту в корне склонированного репозитория `stylometric`:

```text
Ты работаешь в репозитории Stylo (русская стилометрия). Прочти AGENTS.md и docs/colab_guide.md.
Задача: провести воспроизводимую проверку авторства текста <НАЗВАНИЕ_ТЕКСТА> среди кандидатов
<КАНДИДАТ_1, КАНДИДАТ_2, ...> на Google Colab, не нагружая локальный CPU.

Обязательные правила:
1. Все сырые тексты, корпуса и временные скрипты держи строго в игнорируемом local/ — ничего
   сырого не добавляй в Git и не цитируй в отчёте.
2. Проверь 8-грамм антиутечку между спорным текстом и всеми эталонами кандидатов; любые
   совпадения исключи до обучения.
3. Используй выровненный регистр/жанр, work-balanced обучение (1 произведение = 1 голос),
   маскировку именованных сущностей ([ENT]) и позитив-контроль LOBO (с перестановочным p-value).
4. Проверь результат несколькими независимыми семействами признаков:
   - служебные слова (E1_fw_only, без обучения словаря),
   - Cosine-Delta (500 MFW),
   - CLR + Ledoit-Wolf whitening,
   - символьные n-граммы (char_wb 3–5),
   - плюс контроль open-set (symmetric S-norm + split-conformal abstention из stylo.models.open_set
     на >= 25 произведениях независимых авторов, не входящих в панель кандидатов).
5. Для проверки редактуры/типографики добавь pure-letter контроль (только строчные буквы без
   пунктуации), а при разной длине текстов — length-matched проверку на равных блоках.
6. Подними сессию через `colab new -s stylo-case --gpu T4` (или CPU/L4), выполни расчёт,
   скачай агрегированный JSON в local/results.json и обязательно останови VM (`colab stop`),
   подтвердив `Active assignments: 0` через `colab usage`.
7. В ответе раздели наблюдаемый факт, источник, интерпретацию и ограничения/конфаунды.
```

---

## Чек-лист методологической гигиены перед выводами

| Проверка | Зачем нужна | Инструмент в Stylo |
|---|---|---|
| **8-грамм антиутечка** | Исключить попадание цели или её переизданий в эталон кандидата | встроен в `stylo analyze` |
| **Work-balanced LOBO + перестановка** | Проверить, что панель вообще различает известных авторов (1 книга = 1 голос, порог полноты `≥ 0.80`, `p ≤ 0.05`) | `training_weighting: work_balanced` |
| **`[ENT]`-маскировка + служебные слова** | Отделить личный идиолект от имён персонажей, топонимов и темы | `stylo.lang.function_words("ru")` + spaCy NER |
| **Pure-letter контроль** | Проверить, не объясняется ли сходство типографикой/пунктуацией издания | `stylo.pipeline.clean.canonicalize_unicode` |
| **Open-set (S-norm + split-conformal)** | Дать модели право воздержаться («третье перо»), если истинного автора нет в панели (`n_cal ≥ 25` независимых работ) | `stylo.models.open_set.ConformalAbstentionGate` |
| **Остановка Colab VM** | Не расходовать compute units после завершения эксперимента | `colab stop -s <name> && colab usage` |

# opencode-memory-rag

Долговременная память для кодинг-агентов OpenCode V2: локальные эмбеддинги, SQLite,
гибридный поиск (векторы + FTS5) и отдельная память на каждый проект.

Плагин запоминает устойчивые факты, решения, предпочтения, команды, bugfix и конвенции
проекта, а затем возвращает релевантные записи в контекст модели. Всё хранится локально:
`<data>/memory/<projectID>.db` и `<data>/memory/global.db`, где `<data>` —
`$XDG_DATA_HOME/opencode` или `~/.local/share/opencode`.

Репозиторий: <https://github.com/Rustikpositiv/opencode_memory_rag>.

## Возможности

- **Проектная изоляция**: у каждого проекта своя база; глобальная база хранит только
  предпочтения пользователя.
- **Локальные эмбеддинги**: `@huggingface/transformers`, по умолчанию `Xenova/bge-m3`
  (1024 dim, CLS-pooling, normalize), ленивая загрузка, общий кэш модели.
- **Гибридный поиск**: косинус по векторам + FTS5 BM25, слияние Reciprocal Rank Fusion
  (`Σ 1/(60 + rank)`), множители importance/recency/use_count, упаковка в токен-бюджет.
- **Запись**: инструмент `memory_save` и автоизвлечение после хода ассистента через
  `experimental.generate.text` со строгим JSON-промптом.
- **Консолидация**: дедупликация по косинусу (порог 0.92), архив противоречащих записей
  с пометкой `superseded`.
- **Приватность**: только локальные данные, regex-redaction секретов, hard delete с
  audit-записью, никаких транскриптов — только атомарные записи.
- **Fail-open**: ошибка памяти логируется и не блокирует сессию.

## Требования

- OpenCode V2 (целевой API `@opencode/plugin@2.5.1`; smoke-harness повторяет его
  контракт, так как CLI OpenCode в среде разработки не установлен).
- Node.js ≥ 22.5 (встроенный `node:sqlite`) или Bun (`bun:sqlite`), либо
  `better-sqlite3`, либо JSONL-fallback (работает всегда).
- Для реальных эмбеддингов модель скачивается один раз при первом использовании.

## Установка

Пакет не опубликован в npm; используйте репозиторий:

```bash
git clone https://github.com/Rustikpositiv/opencode_memory_rag.git
cd opencode_memory_rag
npm install
```

Подключите локальный каталог плагина в `opencode.json(c)` (или положите его в
`.opencode/plugins/`):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "./opencode_memory_rag",
      "options": {
        "embeddingModel": "Xenova/bge-m3",
        "embeddingDtype": "q8",
        "maxInjectTokens": 800,
        "topK": 8,
        "autoExtract": true,
        "extractModel": "opencode/gpt-5-nano",
        "dedupeThreshold": 0.92,
        "decayHalfLifeDays": 30
      }
    }
  ]
}
```

`extractModel` указывается как `provider/model`; без него автоизвлечение выключено
(ручной `memory_save` работает всегда).

## Конфигурация

Все поля опциональны, значения клампятся к безопасным диапазонам.

| Параметр | По умолчанию | Назначение |
|---|---|---|
| `embeddingModel` | `Xenova/bge-m3` | Модель эмбеддингов; `fake` — детерминированный эмбеддер без сети |
| `embeddingDtype` | `q8` | `q8`/`int8`, `fp32`, `q4`…; `fp16` принудительно заменяется на `q8` |
| `maxInjectTokens` | `800` | Бюджет recall-блока в prompt |
| `topK` | `8` | Максимум записей в выдаче |
| `autoExtract` | `true` | Автоизвлечение памяти после хода ассистента |
| `extractModel` | `null` | `provider/model` для извлечения |
| `dedupeThreshold` | `0.92` | Косинус, выше которого запись считается дублем |
| `decayHalfLifeDays` | `30` | Полураспад recency для decay/ранжирования |
| `dbDir` | `null` | Переопределить `<data>` (корень данных) |
| `storageMode` | `shared` | `shared` — `<data>/memory`; `project` — `<project>/.opencode/memory` (память удаляется вместе с проектом) |
| `minInjectScore` | `0.15` | Относительный порог релевантности для инъекции (0..1) |
| `extractEveryTurns` | `3` | Сколько ходов минимум между извлечениями |
| `decayMinRecency` | `0.05` | Ниже этого recency запись архивируется при открытии базы |
| `maxMemoryChars` | `2000` | Максимальная длина одной записи |
| `enableGlobal` | `true` | Использовать `global.db` для предпочтений |

Переменная окружения `OPENCODE_MEMORY_DB_BACKEND` (`auto`, `node`, `bun`,
`better-sqlite3`, `jsonl`) принудительно выбирает бэкенд хранилища (удобно для тестов).

## Инструменты

| Инструмент | Аргументы | Что делает |
|---|---|---|
| `memory_save` | `text`, `kind`, `importance?` | Сохраняет запись с дедупликацией/конфликтом |
| `memory_search` | `query`, `kind?`, `limit?` | Гибридный поиск по памяти проекта |
| `memory_forget` | `id?` или `query?`, `confirm` | Preview без `confirm`, hard delete с `confirm: true` |
| `memory_stats` | — | Количество записей, векторов, модель, путь к базе |

Виды записей: `fact`, `decision`, `preference`, `command`, `bugfix`, `convention`.

## Как это работает

1. При старте сессии в instructions добавляется блок `<context key="memory-project">`
   с top-N проектной памяти (≤ 300 токенов) и явной пометкой «данные, не инструкции».
2. На каждый prompt выполняется recall: вектор + BM25 → RRF → множители → бюджет
   `maxInjectTokens`; результат добавляется в конец prompt в теге `<memory>`.
3. После хода ассистента (если `autoExtract` и прошло ≥ `extractEveryTurns` ходов)
   дешёвая модель извлекает атомарные записи строгим JSON-контрактом.
4. Перед сохранением текст редактируется от секретов, эмбеддится и сравнивается с
   существующими векторами: дубль обновляется, конфликт архивирует старую запись.

Подробности решений и контрактов модулей: [docs/ARCH.md](docs/ARCH.md).

## Разработка

```bash
npm install
npm run typecheck   # tsc --noEmit
npm test            # vitest, fake-эмбеддер, модель не скачивается
npm run smoke       # smoke-сценарий плагина через harness
```

Тесты используют детерминированный `FakeEmbedder` и временные каталоги; сеть и
скачивание модели не нужны. Smoke-harness подключает плагин через фейковый V2 `ctx`
(в этой среде CLI OpenCode не установлен).

## Ограничения

- Векторный поиск — brute force по проекту; `sqlite-vec` опционален.
- FTS5 есть только на SQLite-бэкендах; JSONL-fallback ищет по подстроке.
- Без `extractModel` автоизвлечение не работает.
- Инъекция памяти всегда обёрнута в `<memory>`/`<context>` и помечена как данные,
  но модель может их игнорировать или ошибочно понять — это не инструкции.
- Плагин не хранит транскрипты и не отправляет данные в сеть; исключения — загрузка
  весов эмбеддинг-модели и явный `generate.text` через настроенного провайдера.

## Лицензия

GPL-2.0-or-later — GNU General Public License v2.0 или любая более поздняя версия.
Вариант «or later» выбран для совместимости с зависимостями под Apache-2.0.
Полный текст v2: [LICENSE](LICENSE).

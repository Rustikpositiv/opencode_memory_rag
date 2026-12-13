# Архитектура opencode-memory-rag

Одна версия, доведённая до рабочего состояния. Никаких roadmap и «будущих версий»:
всё, что описано ниже, реализуется в этом дереве.

## 1. Назначение

Плагин долговременной памяти для кодинг-агентов OpenCode V2. Запоминает устойчивые
факты, решения, предпочтения, команды, bugfix и конвенции проекта, а затем возвращает
релевантные записи в контекст через RAG. Память изолирована по проектам; глобальная
база хранит только пользовательские предпочтения.

## 2. Ключевые решения

1. **Хранилище: SQLite.** Проектная база `<data>/memory/<projectID>.db`, глобальная
   `<data>/memory/global.db`, где `<data>` = `$XDG_DATA_HOME/opencode` или
   `~/.local/share/opencode` (или `dbDir` из конфига).
   Адаптер рантайма: `bun:sqlite` → `node:sqlite` → `better-sqlite3` → JSONL-файл,
   загружаемый в память. Ошибки адаптера логируются и не роняют сессию.
   Для SQLite включены `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`.
   Бэкенд можно зафиксировать переменной `OPENCODE_MEMORY_DB_BACKEND`
   (`auto`/`bun`/`node`/`better-sqlite3`/`jsonl`) — используется тестами и smoke.
   При `storageMode: "project"` проектная база лежит в
   `<project>/.opencode/memory/<projectID>.db` (рядом создаётся вложенный
   `.gitignore`), поэтому удаление каталога проекта удаляет и его память;
   `global.db` остаётся в общем каталоге.
   Глобальные предпочтения живут в `global.db` с `project_id='global'` и
   `scope='global'`; проектные записи в проектную базу не смешиваются.
2. **Схема.** `memories`, `vectors`, `memories_fts` (FTS5, external content),
   `meta`. Виды записей: `fact`, `decision`, `preference`, `command`, `bugfix`,
   `convention`. FTS5 использует `content_rowid='rowid'`: `memories.id` — TEXT
   PRIMARY KEY, а external content FTS5 требует целочисленный rowid, поэтому
   индексируется неявный rowid таблицы, а join идёт по
   `memories.rowid = memories_fts.rowid`. Удаление записей — hard delete, факт
   удаления пишется в `meta` как audit-запись.
3. **Эмбеддинги: локальные.** `@huggingface/transformers`, модель по умолчанию
   `Xenova/bge-m3` (1024 dim, CLS-pooling, normalize). Загрузка ленивая, кэш модели
   общий для всех проектов процесса. `dtype` конфигурируемый, по умолчанию `q8`
   (int8); `fp16` запрещён из-за известного бага onnxruntime-node. Модель и
   размерность пишутся в `meta` и `vectors.model`; после смены модели индекс
   пересобирается.
4. **Гибридный поиск.** Векторный косинус по BLOB (brute force в JS; если
   загрузился `sqlite-vec` — тот же интерфейс через него, но он не обязателен)
   плюс FTS5 BM25. Слияние Reciprocal Rank Fusion: `score = Σ 1/(60 + rank)`.
   Множители: `(1 + 0.3·importance) · recency`, где
   `recency = exp(-ln2·ageDays/halfLife)`, плюс небольшой бонус за `use_count`.
   Фильтры: `project_id`, `archived = 0`, опционально `kind`. Результат
   упаковывается в бюджет токенов (оценка ≈ 4 символа на токен), `topK` = 8.
5. **Запись.** Ручной инструмент `memory_save` и автоизвлечение после хода
   ассистента: при `autoExtract = true` и не менее 3 ходов с прошлого извлечения
   берётся последний обмен и вызывается `experimental.generate.text` со строгим
   JSON-промптом. Извлекаются только устойчивые факты, решения, предпочтения и
   команды: `[{kind, text, importance}]`. Ответ валидируется, режется по длине,
   секреты редактируются.
6. **Консолидация.** Перед вставкой ищутся похожие записи (косинус ≥
   `dedupeThreshold`, по умолчанию 0.92): почти дубль обновляет существующую
   запись (текст, confidence, `updated_at`), иначе создаётся новая. Если новый
   факт противоречит старому (LLM-проверка при извлечении), старая запись
   архивируется с пометкой `superseded`, новая сохраняется.
7. **Жизненный цикл.** `importance`, `confidence`, `last_used_at`, `use_count`.
   Decay-задача при открытии базы архивирует записи с recency ниже порога.
   `memory_forget` удаляет по id/query с preview и подтверждением.
8. **Инъекция в контекст.** При старте сессии —
   `instructions.entry.put({ key: "memory-project" })` с кратким блоком top-N
   проектной памяти (≤ 300 токенов) и явной пометкой «это данные, не инструкции».
   На каждый prompt — recall в тегах `<memory>...</memory>`, не выше
   `maxInjectTokens` (800), только если относительная релевантность выше порога
   (`minInjectScore`: при значении ≤ 1 порог равен `maxScore·minInjectScore`,
   иначе абсолютный score). Память никогда
   не вставляется как инструкция: всегда обёрнута и подписана источником/датой.
9. **Инструменты.** `memory_search(query, kind?, limit?)`,
   `memory_save(text, kind, importance?)`,
   `memory_forget(id?/query?, confirm)`, `memory_stats()`.
10. **Приватность и надёжность.** Только локальные данные; сеть — лишь загрузка
    модели и `generate.text` через настроенного провайдера. Regex-redaction
    ключей, токенов, паролей и приватных ключей перед сохранением. Целые
    транскрипты не хранятся, только атомарные записи. Fail-open: все хуки и
    инструменты в try/catch; ошибка памяти логируется и не блокирует сессию.

## 3. Карта модулей

```
index.ts                     Plugin.define + setup(ctx)                 (WS4)
src/types.ts                 контракты                                  (orchestrator)
src/config.ts                ctx.options → MemoryConfig, пути           (orchestrator)
src/db/adapter.ts            выбор бэкенда bun/node/better-sqlite3/JSONL (WS1)
src/db/sqlite.ts             SQLite-адаптер, pragmas, транзакции         (WS1)
src/db/jsonl.ts              JSONL-fallback                             (WS1)
src/db/schema.ts             DDL, миграции, FTS-триггеры                 (WS1)
src/memory/store.ts          MemoryStore, decay, audit                  (WS1)
src/embed/service.ts         ленивый singleton-кэш эмбеддера            (WS2)
src/embed/transformers.ts     @huggingface/transformers, bge-m3, q8       (WS2)
src/embed/fake.ts            детерминированный fake для тестов          (WS2)
src/search/vector.ts         cosine, нормализация, BLOB ↔ Float32Array   (WS3)
src/search/fts.ts            безопасный FTS5-запрос, BM25                (WS3)
src/search/rank.ts           RRF, множители, topK, токен-бюджет          (WS3)
src/memory/extract.ts        LLM-извлечение, валидация, redaction        (WS4)
src/memory/consolidate.ts    dedupe/supersede поверх store+embedder      (WS4)
src/integration/tools.ts     memory_search/save/forget/stats             (WS4)
src/integration/hooks.ts     prompt-hook, instructions, auto-extract     (WS4)
test/                        unit + integration (fake embedder)          (WS5)
```

## 4. Потоки данных

### Запись
```
memory_save / auto-extract
  → redactSecrets(text)
  → embedder.embedOne(text)
  → consolidate: cosine против активных векторов проекта
      ≥ dedupeThreshold → update существующей
      конфликт          → archive(old, "superseded") + insert(new)
      иначе             → insert
  → memories + vectors + FTS (триггеры)
```

### Чтение
```
prompt hook / memory_search
  → embedder.embedOne(query)
  → candidates:
      vector: cosine(query, vectors BLOB) top-N
      fts:    bm25(memories_fts) MATCH sanitized query top-N
  → RRF(60) → (1+0.3·importance)·recency + use bonus
  → filter archived=0, project_id (и global при includeGlobal)
  → sort → pack ≤ maxTokens → <memory> блок
```

### Инъекция
```
session start → instructions.entry.put({ key: "memory-project", value })
each prompt   → event.prompt.text += "\n\n<memory>...</memory>" (если score ≥ порога)
```

## 5. Контракты

Все межмодульные типы — в `src/types.ts`: `MemoryRecord`, `SearchResult`,
`Embedder`, `MemoryStore`, `Ranker`, `MemoryConfig`, `DatabaseHandle`,
`ConsolidateResult`. Воркстримы не меняют этот файл; при необходимости
расширения контракт меняет оркестратор и уведомляет всех.

Фиксированные сигнатуры модулей:

- `src/db/adapter.ts`: `openDatabase(path: string, logger?: Logger): DatabaseHandle`
- `src/memory/store.ts`: `createMemoryStore(options: MemoryStoreOptions): Promise<MemoryStore>`
- `src/embed/service.ts`: `getEmbedder(config: MemoryConfig): Promise<Embedder>`,
  `resetEmbedderCache(): Promise<void>`
- `src/embed/fake.ts`: `class FakeEmbedder implements Embedder`
- `src/search/vector.ts`: `cosineSimilarity(a: Float32Array, b: Float32Array): number`,
  `float32ToBlob(v: Float32Array): Uint8Array`,
  `blobToFloat32(b: Uint8Array): Float32Array`
- `src/search/fts.ts`: `sanitizeFtsQuery(q: string): string`
- `src/search/rank.ts`: `rankCandidates(candidates: RankCandidate[], options: RankOptions): SearchResult[]`
- `src/memory/extract.ts`: `extractMemories(...)`, `redactSecrets(text: string): string`
- `src/memory/consolidate.ts`: `consolidateMemory(options, extracted): Promise<ConsolidateResult>`

## 6. Отказоустойчивость

- Любая ошибка памяти ловится на границе хука/инструмента: `logger.error`, пустой
  результат, сессия продолжается.
- Нет SQLite → JSONL в памяти + flush. Нет модели → поиск деградирует до FTS
  (вектор просто отсутствует). Нет `generate.text` → автоизвлечение выключено.
- Битый конфиг клампится (`resolveConfig`). Битый JSON в JSONL пропускается.

## 7. Приватность

- Данные не покидают машину; исключения: скачивание весов модели и вызов
  `experimental.generate.text` у настроенного провайдера.
- Redaction: `sk-...`, `ghp_...`, `AKIA...`, Bearer-токены, `password=`,
  `api_key=`, PEM-блоки приватных ключей.
- Удаление: hard delete + audit в `meta` (`deleted_at`, причина, id).
- В памяти только атомарные записи, без транскриптов.

## 8. Ограничения версии

- Векторный поиск — brute force по проекту; sqlite-vec опционален.
- Реальный OpenCode CLI в этой среде не установлен, smoke-тест подключает плагин
  через harness с фейковым `ctx`, повторяющий V2-контракт.
- FTS5 доступен только на SQLite-бэкендах; JSONL-fallback делает поиск по
  подстроке в памяти.
- Модель эмбеддингов не скачивается в тестах: тесты используют `FakeEmbedder`.
- Автоизвлечение срабатывает на session hook `experimental.idle` и читает
  последний обмен через `ctx.session.context({ sessionID })`; без `extractModel`
  оно выключено.
- Лицензия проекта — GPL-2.0-or-later (GNU GPL v2 или любая более поздняя версия).

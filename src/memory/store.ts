/**
 * MemoryStore: the durable memory layer.
 *
 * One implementation serves both backends:
 * - SQLite (`node:sqlite`, `bun:sqlite` or `better-sqlite3`) with the schema
 *   from `src/db/schema.ts`, FTS5/BM25 and BLOB vectors;
 * - JSONL fallback: the same records replayed into in-memory maps and flushed
 *   through `JsonlDatabase` (substring search instead of FTS).
 *
 * Every public method is fail-open: a storage error is logged and the method
 * returns an empty/neutral value. Only `init()` may throw, for genuine
 * programming errors (bad SQL, a broken schema).
 */

import { randomUUID } from "node:crypto";
import type {
  CandidateQuery,
  ForgetFilter,
  ForgetOptions,
  JsonlDatabase,
  Logger,
  MemoryKind,
  MemoryListFilter,
  MemoryPatch,
  MemoryRecord,
  MemoryStats,
  MemoryStore,
  MemoryStoreOptions,
  RankCandidate,
  SaveMemoryInput,
  SearchQuery,
  SearchResult,
  SqlDatabase,
  SqlValue,
  VectorRow,
} from "../types.js";
import { openDatabase } from "../db/adapter.js";
import { initSchema, SCHEMA_VERSION } from "../db/schema.js";
import { sanitizeFtsQuery } from "../search/fts.js";
import {
  blobToFloat32,
  cosineSimilarity,
  float32ToBlob,
} from "../search/vector.js";

const DECAY_INTERVAL_MS = 6 * 60 * 60 * 1000;
const AUDIT_LOG_CAP = 500;
const MILLISECONDS_PER_DAY = 86_400_000;

interface MemoryRow {
  id: string;
  scope: string;
  project_id: string | null;
  kind: string;
  text: string;
  source_session: string | null;
  source_message: string | null;
  created_at: number;
  updated_at: number;
  importance: number;
  confidence: number;
  last_used_at: number | null;
  use_count: number;
  archived: number;
  deleted_at: number | null;
}

interface StoredVector {
  memoryId: string;
  model: string;
  dim: number;
  embedding: Float32Array;
}

interface JsonlState {
  memories: Map<string, MemoryRecord>;
  vectors: Map<string, StoredVector>;
  meta: Map<string, string>;
}

const consoleLogger: Logger = {
  debug: () => {},
  info: () => {},
  warn: (message, meta) => {
    if (meta === undefined) console.warn(message);
    else console.warn(message, meta);
  },
  error: (message, meta) => {
    if (meta === undefined) console.error(message);
    else console.error(message, meta);
  },
};

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.min(1, Math.max(0, value));
}

function numberOr(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function vectorKey(memoryId: string, model: string): string {
  return `${memoryId}\u0000${model}`;
}

/** Escape LIKE wildcards; pair with `ESCAPE '\'`. */
function escapeLike(value: string): string {
  return value.replace(/[\\%_]/g, (char) => `\\${char}`);
}

function rowToRecord(row: MemoryRow): MemoryRecord {
  return {
    id: row.id,
    scope: row.scope === "global" ? "global" : "project",
    projectId: row.project_id,
    kind: row.kind as MemoryKind,
    text: row.text,
    sourceSession: row.source_session,
    sourceMessage: row.source_message,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    importance: row.importance,
    confidence: row.confidence,
    lastUsedAt: row.last_used_at,
    useCount: row.use_count,
    archived: row.archived ? 1 : 0,
    deletedAt: row.deleted_at,
  };
}

function jsonRecordToMemory(record: Record<string, unknown>): MemoryRecord | null {
  if (typeof record.id !== "string" || typeof record.text !== "string") {
    return null;
  }
  return {
    id: record.id,
    scope: record.scope === "global" ? "global" : "project",
    projectId: typeof record.projectId === "string" ? record.projectId : null,
    kind: (typeof record.kind === "string" ? record.kind : "fact") as MemoryKind,
    text: record.text,
    sourceSession:
      typeof record.sourceSession === "string" ? record.sourceSession : null,
    sourceMessage:
      typeof record.sourceMessage === "string" ? record.sourceMessage : null,
    createdAt: numberOr(record.createdAt, 0),
    updatedAt: numberOr(record.updatedAt, 0),
    importance: clamp01(numberOr(record.importance, 0.5)),
    confidence: clamp01(numberOr(record.confidence, 0.5)),
    lastUsedAt:
      typeof record.lastUsedAt === "number" ? record.lastUsedAt : null,
    useCount: Math.max(0, Math.floor(numberOr(record.useCount, 0))),
    archived: record.archived === 1 || record.archived === true ? 1 : 0,
    deletedAt: typeof record.deletedAt === "number" ? record.deletedAt : null,
  };
}

function matchesProjectFilter(
  memory: MemoryRecord,
  projectId: string,
  includeGlobal?: boolean,
): boolean {
  if (memory.projectId === projectId) return true;
  return includeGlobal === true && memory.scope === "global";
}

/** Cheap ordering of merged candidates before the real ranker runs. */
function preliminaryScore(candidate: RankCandidate): number {
  let score = 0;
  if (typeof candidate.ftsRank === "number" && candidate.ftsRank > 0) {
    score += 1 / (60 + candidate.ftsRank);
  }
  if (typeof candidate.vectorRank === "number" && candidate.vectorRank > 0) {
    score += 1 / (60 + candidate.vectorRank);
  }
  return score;
}

class MemoryStoreImpl implements MemoryStore {
  readonly dbPath: string;
  private readonly options: MemoryStoreOptions;
  private readonly logger: Logger;
  private sql: SqlDatabase | null = null;
  private jsonl: JsonlDatabase | null = null;
  private fts = false;
  private backendName = "jsonl";
  private initialized = false;
  private closed = false;
  private transactionDepth = 0;
  private readonly jsonState: JsonlState = {
    memories: new Map<string, MemoryRecord>(),
    vectors: new Map<string, StoredVector>(),
    meta: new Map<string, string>(),
  };

  constructor(options: MemoryStoreOptions) {
    this.options = options;
    this.dbPath = options.dbPath;
    this.logger = options.logger ?? consoleLogger;
  }

  get backend(): string {
    return this.backendName;
  }

  async init(): Promise<void> {
    if (this.initialized && !this.closed) return;

    const handle = await openDatabase(this.dbPath, this.logger);
    if (handle.kind === "sqlite") {
      this.sql = handle.db;
      this.jsonl = null;
      this.backendName = handle.db.name;
      const schema = initSchema(handle.db);
      this.fts = schema.fts;
      if (!schema.fts) {
        this.logger.warn(
          "memory: FTS5 is unavailable, search falls back to LIKE",
        );
      }
    } else {
      this.sql = null;
      this.jsonl = handle.db;
      this.backendName = "jsonl";
      this.fts = false;
      this.replayJsonl();
    }

    this.initialized = true;
    this.closed = false;
    this.ensureMeta("schema_version", String(SCHEMA_VERSION));
    this.ensureMeta("created_at", String(Date.now()));
    await this.runDecay();
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      if (this.jsonl) {
        try {
          // Compact the append log into a snapshot before closing.
          this.rewriteJsonl();
        } catch (error) {
          this.logError("close", error);
        }
        this.jsonl.close();
      }
      this.sql?.close();
    } catch (error) {
      this.logError("close", error);
    } finally {
      this.sql = null;
      this.jsonl = null;
      this.initialized = false;
    }
  }

  // ---------------------------------------------------------------- writing

  async insert(
    input: SaveMemoryInput,
    embedding?: Float32Array | null,
  ): Promise<MemoryRecord> {
    const now = input.now ?? Date.now();
    const record: MemoryRecord = {
      id: randomUUID(),
      scope: input.scope ?? "project",
      projectId:
        input.projectId !== undefined ? input.projectId : this.options.projectId,
      kind: input.kind,
      text: input.text,
      sourceSession: input.sourceSession ?? null,
      sourceMessage: input.sourceMessage ?? null,
      createdAt: now,
      updatedAt: now,
      importance: clamp01(input.importance ?? 0.5),
      confidence: clamp01(input.confidence ?? 0.5),
      lastUsedAt: null,
      useCount: 0,
      archived: 0,
      deletedAt: null,
    };

    try {
      this.writeMemory(record);
      if (embedding && embedding.length > 0) {
        const model =
          this.options.embedder?.model ?? this.getMeta("embedding_model");
        if (model) this.storeVector(record.id, model, embedding);
      }
    } catch (error) {
      this.logError("insert", error);
    }
    return { ...record };
  }

  async update(id: string, patch: MemoryPatch): Promise<MemoryRecord | null> {
    try {
      const existing = this.getRecord(id);
      if (!existing) return null;
      const updated: MemoryRecord = {
        ...existing,
        ...(patch.text !== undefined ? { text: patch.text } : {}),
        ...(patch.kind !== undefined ? { kind: patch.kind } : {}),
        ...(patch.importance !== undefined
          ? { importance: clamp01(patch.importance) }
          : {}),
        ...(patch.confidence !== undefined
          ? { confidence: clamp01(patch.confidence) }
          : {}),
        ...(patch.lastUsedAt !== undefined
          ? { lastUsedAt: patch.lastUsedAt }
          : {}),
        ...(patch.useCount !== undefined ? { useCount: patch.useCount } : {}),
        ...(patch.archived !== undefined ? { archived: patch.archived } : {}),
        ...(patch.deletedAt !== undefined
          ? { deletedAt: patch.deletedAt }
          : {}),
        updatedAt: patch.updatedAt ?? Date.now(),
      };

      // A text change makes the stored vector stale. Re-embed before opening
      // the transaction (the embedder is async, the transaction is not) and
      // write both rows together below.
      const newText = patch.text;
      const textChanged = newText !== undefined && newText !== existing.text;
      let refreshed: { model: string; embedding: Float32Array } | null = null;
      if (textChanged && newText !== undefined) {
        const embedder = this.options.embedder;
        if (embedder) {
          try {
            refreshed = {
              model: embedder.model,
              embedding: await embedder.embedOne(newText),
            };
          } catch (error) {
            this.logger.warn(
              "memory: re-embedding the updated text failed, keeping the old vector",
              error,
            );
          }
        } else {
          this.logger.debug(
            "memory: no embedder available, keeping the old vector after a text update",
            { id },
          );
        }
      }

      this.inTransaction(() => {
        this.writeMemory(updated);
        if (refreshed && refreshed.embedding.length > 0) {
          try {
            this.storeVector(updated.id, refreshed.model, refreshed.embedding);
          } catch (error) {
            // Fail-open: the text update is kept even if the vector refresh fails.
            this.logError("update:vector", error);
          }
        }
      });
      return { ...updated };
    } catch (error) {
      this.logError("update", error);
      return null;
    }
  }

  async markUsed(ids: string[], now: number = Date.now()): Promise<void> {
    if (ids.length === 0) return;
    try {
      if (this.sql) {
        const placeholders = ids.map(() => "?").join(", ");
        this.sql
          .prepare(
            `UPDATE memories SET use_count = use_count + 1, last_used_at = ? WHERE id IN (${placeholders})`,
          )
          .run(now, ...ids);
        return;
      }
      for (const id of ids) {
        const memory = this.jsonState.memories.get(id);
        if (!memory) continue;
        const updated: MemoryRecord = {
          ...memory,
          useCount: memory.useCount + 1,
          lastUsedAt: now,
        };
        this.jsonState.memories.set(id, updated);
        this.jsonl?.append({ type: "memory", ...updated });
      }
    } catch (error) {
      this.logError("markUsed", error);
    }
  }

  async archive(
    id: string,
    reason: string,
    supersededBy?: string,
  ): Promise<void> {
    try {
      const memory = this.getRecord(id);
      if (!memory) return;
      const updated: MemoryRecord = {
        ...memory,
        archived: 1,
        updatedAt: Date.now(),
      };
      this.writeMemory(updated);
      this.auditSync("archive", {
        id,
        reason,
        supersededBy: supersededBy ?? null,
      });
    } catch (error) {
      this.logError("archive", error);
    }
  }

  async audit(action: string, detail: Record<string, unknown>): Promise<void> {
    try {
      this.auditSync(action, detail);
    } catch (error) {
      this.logError("audit", error);
    }
  }

  async forget(
    filter: ForgetFilter,
    options: ForgetOptions = {},
  ): Promise<MemoryRecord[]> {
    try {
      if (options.confirm !== true) return [];
      const now = options.now ?? Date.now();

      let targets: MemoryRecord[] = [];
      if (filter.id) {
        const memory = this.getRecord(filter.id);
        if (memory) targets = [memory];
      } else if (filter.query) {
        const results = await this.search({
          projectId: filter.projectId ?? this.options.projectId,
          query: filter.query,
          ...(filter.kind !== undefined ? { kind: filter.kind } : {}),
          limit: Math.max(1, options.limit ?? 10),
          now,
        });
        targets = results.map((result) => result.memory);
      }

      if (filter.kind) {
        targets = targets.filter((memory) => memory.kind === filter.kind);
      }
      if (filter.projectId) {
        targets = targets.filter(
          (memory) => memory.projectId === filter.projectId,
        );
      }

      const deleted: MemoryRecord[] = [];
      for (const memory of targets) {
        this.deleteMemory(memory.id);
        this.auditSync("forget", {
          id: memory.id,
          kind: memory.kind,
          projectId: memory.projectId,
          reason: filter.query ? `query:${filter.query}` : "id",
        });
        this.setMeta(
          `deleted:${memory.id}`,
          JSON.stringify({
            at: now,
            id: memory.id,
            kind: memory.kind,
            text: memory.text.slice(0, 200),
          }),
        );
        deleted.push(memory);
      }
      // A JSONL delete is only durable once the log is compacted.
      if (deleted.length > 0 && this.jsonl) this.rewriteJsonl();
      return deleted;
    } catch (error) {
      this.logError("forget", error);
      return [];
    }
  }

  // ---------------------------------------------------------------- reading

  async get(id: string): Promise<MemoryRecord | null> {
    try {
      return this.getRecord(id);
    } catch (error) {
      this.logError("get", error);
      return null;
    }
  }

  async list(filter: MemoryListFilter = {}): Promise<MemoryRecord[]> {
    try {
      if (this.sql) {
        const clauses: string[] = [];
        const params: SqlValue[] = [];
        if (filter.projectId !== undefined) {
          clauses.push("project_id = ?");
          params.push(filter.projectId);
        }
        if (filter.scope !== undefined) {
          clauses.push("scope = ?");
          params.push(filter.scope);
        }
        if (filter.kind !== undefined) {
          clauses.push("kind = ?");
          params.push(filter.kind);
        }
        if (filter.includeArchived !== true) clauses.push("archived = 0");
        if (filter.includeDeleted !== true) clauses.push("deleted_at IS NULL");

        let query = "SELECT * FROM memories";
        if (clauses.length > 0) query += ` WHERE ${clauses.join(" AND ")}`;
        query += " ORDER BY updated_at DESC, id ASC";
        if (filter.limit !== undefined && filter.limit > 0) {
          query += " LIMIT ?";
          params.push(Math.floor(filter.limit));
        }
        return this.sql.prepare(query).all<MemoryRow>(...params).map(rowToRecord);
      }

      let records = [...this.jsonState.memories.values()];
      if (filter.projectId !== undefined) {
        records = records.filter(
          (memory) => memory.projectId === filter.projectId,
        );
      }
      if (filter.scope !== undefined) {
        records = records.filter((memory) => memory.scope === filter.scope);
      }
      if (filter.kind !== undefined) {
        records = records.filter((memory) => memory.kind === filter.kind);
      }
      if (filter.includeArchived !== true) {
        records = records.filter((memory) => memory.archived === 0);
      }
      if (filter.includeDeleted !== true) {
        records = records.filter((memory) => memory.deletedAt === null);
      }
      records.sort(
        (a, b) => b.updatedAt - a.updatedAt || a.id.localeCompare(b.id),
      );
      if (filter.limit !== undefined && filter.limit > 0) {
        records = records.slice(0, Math.floor(filter.limit));
      }
      return records.map((memory) => ({ ...memory }));
    } catch (error) {
      this.logError("list", error);
      return [];
    }
  }

  async recent(projectId: string, limit: number = 10): Promise<MemoryRecord[]> {
    try {
      const capped = Math.max(1, Math.floor(limit));
      if (this.sql) {
        return this.sql
          .prepare(
            "SELECT * FROM memories WHERE project_id = ? AND archived = 0 AND deleted_at IS NULL ORDER BY updated_at DESC, id ASC LIMIT ?",
          )
          .all<MemoryRow>(projectId, capped)
          .map(rowToRecord);
      }
      return [...this.jsonState.memories.values()]
        .filter(
          (memory) =>
            memory.projectId === projectId &&
            memory.archived === 0 &&
            memory.deletedAt === null,
        )
        .sort((a, b) => b.updatedAt - a.updatedAt || a.id.localeCompare(b.id))
        .slice(0, capped)
        .map((memory) => ({ ...memory }));
    } catch (error) {
      this.logError("recent", error);
      return [];
    }
  }

  async getVector(
    memoryId: string,
    model: string,
  ): Promise<Float32Array | null> {
    try {
      if (this.sql) {
        const row = this.sql
          .prepare(
            "SELECT embedding FROM vectors WHERE memory_id = ? AND model = ?",
          )
          .get<{ embedding: Uint8Array }>(memoryId, model);
        return row ? blobToFloat32(row.embedding) : null;
      }
      const vector = this.jsonState.vectors.get(vectorKey(memoryId, model));
      return vector ? Float32Array.from(vector.embedding) : null;
    } catch (error) {
      this.logError("getVector", error);
      return null;
    }
  }

  async listVectors(model: string, projectId?: string): Promise<VectorRow[]> {
    try {
      if (this.sql) {
        const clauses: string[] = [
          "v.model = ?",
          "m.archived = 0",
          "m.deleted_at IS NULL",
        ];
        const params: SqlValue[] = [model];
        if (projectId !== undefined) {
          clauses.push("m.project_id = ?");
          params.push(projectId);
        }
        return this.sql
          .prepare(
            `SELECT v.memory_id AS memory_id, v.embedding AS embedding
             FROM vectors v JOIN memories m ON m.id = v.memory_id
             WHERE ${clauses.join(" AND ")}
             ORDER BY v.memory_id`,
          )
          .all<{ memory_id: string; embedding: Uint8Array }>(...params)
          .map((row) => ({
            memoryId: row.memory_id,
            embedding: blobToFloat32(row.embedding),
          }));
      }

      const rows: VectorRow[] = [];
      for (const vector of this.jsonState.vectors.values()) {
        if (vector.model !== model) continue;
        const memory = this.jsonState.memories.get(vector.memoryId);
        if (!memory || memory.archived !== 0 || memory.deletedAt !== null) {
          continue;
        }
        if (projectId !== undefined && memory.projectId !== projectId) continue;
        rows.push({
          memoryId: vector.memoryId,
          embedding: Float32Array.from(vector.embedding),
        });
      }
      return rows;
    } catch (error) {
      this.logError("listVectors", error);
      return [];
    }
  }

  async stats(): Promise<MemoryStats> {
    try {
      const model = this.getMeta("embedding_model");
      const dim = this.metaNumber("embedding_dim");

      if (this.sql) {
        const sql = this.sql;
        const count = (query: string, ...params: SqlValue[]): number =>
          Number(sql.prepare(query).get<{ c: number }>(...params)?.c ?? 0);
        const byKind: Record<string, number> = {};
        for (const row of sql
          .prepare(
            "SELECT kind, COUNT(*) AS c FROM memories WHERE deleted_at IS NULL GROUP BY kind",
          )
          .all<{ kind: string; c: number }>()) {
          byKind[row.kind] = Number(row.c);
        }
        return {
          dbPath: this.dbPath,
          backend: this.backendName,
          total: count("SELECT COUNT(*) AS c FROM memories"),
          active: count(
            "SELECT COUNT(*) AS c FROM memories WHERE archived = 0 AND deleted_at IS NULL",
          ),
          archived: count(
            "SELECT COUNT(*) AS c FROM memories WHERE archived = 1 AND deleted_at IS NULL",
          ),
          deleted: count(
            "SELECT COUNT(*) AS c FROM memories WHERE deleted_at IS NOT NULL",
          ),
          byKind,
          vectors: count("SELECT COUNT(*) AS c FROM vectors"),
          model,
          dim,
        };
      }

      const all = [...this.jsonState.memories.values()];
      const byKind: Record<string, number> = {};
      for (const memory of all) {
        if (memory.deletedAt !== null) continue;
        byKind[memory.kind] = (byKind[memory.kind] ?? 0) + 1;
      }
      return {
        dbPath: this.dbPath,
        backend: this.backendName,
        total: all.length,
        active: all.filter(
          (memory) => memory.archived === 0 && memory.deletedAt === null,
        ).length,
        archived: all.filter(
          (memory) => memory.archived === 1 && memory.deletedAt === null,
        ).length,
        deleted: all.filter((memory) => memory.deletedAt !== null).length,
        byKind,
        vectors: this.jsonState.vectors.size,
        model,
        dim,
      };
    } catch (error) {
      this.logError("stats", error);
      return {
        dbPath: this.dbPath,
        backend: this.backendName,
        total: 0,
        active: 0,
        archived: 0,
        deleted: 0,
        byKind: {},
        vectors: 0,
        model: null,
        dim: null,
      };
    }
  }

  // ---------------------------------------------------------------- search

  async searchCandidates(query: CandidateQuery): Promise<RankCandidate[]> {
    try {
      const limit = Math.max(
        1,
        Math.floor(query.limit ?? Math.max(10, this.options.config.topK * 4)),
      );
      const merged = new Map<string, RankCandidate>();

      if (query.query.trim().length > 0) {
        let textRows: Array<{ memory: MemoryRecord; score: number }>;
        try {
          textRows = this.fts
            ? this.ftsCandidates(query, limit)
            : this.likeCandidates(query, limit);
        } catch (error) {
          this.logger.warn(
            "memory: text search failed, falling back to LIKE",
            error,
          );
          textRows = this.likeCandidates(query, limit);
        }
        textRows.forEach((row, index) => {
          const rank = index + 1;
          const existing = merged.get(row.memory.id);
          if (existing) {
            existing.ftsScore = row.score;
            existing.ftsRank = rank;
          } else {
            merged.set(row.memory.id, {
              memory: row.memory,
              ftsScore: row.score,
              ftsRank: rank,
            });
          }
        });
      }

      const queryEmbedding = query.queryEmbedding;
      if (queryEmbedding && queryEmbedding.length > 0) {
        const model = query.model ?? this.getMeta("embedding_model");
        if (model) {
          this.vectorRows(model, query)
            .map((row) => ({
              memory: row.memory,
              score: cosineSimilarity(queryEmbedding, row.embedding),
            }))
            .sort((a, b) => b.score - a.score)
            .slice(0, limit)
            .forEach((row, index) => {
              const rank = index + 1;
              const existing = merged.get(row.memory.id);
              if (existing) {
                existing.vectorScore = row.score;
                existing.vectorRank = rank;
              } else {
                merged.set(row.memory.id, {
                  memory: row.memory,
                  vectorScore: row.score,
                  vectorRank: rank,
                });
              }
            });
        }
      }

      return [...merged.values()].sort(
        (a, b) => preliminaryScore(b) - preliminaryScore(a),
      );
    } catch (error) {
      this.logError("searchCandidates", error);
      return [];
    }
  }

  async search(query: SearchQuery): Promise<SearchResult[]> {
    try {
      const ranker = this.options.ranker;
      if (!ranker) return [];

      const now = query.now ?? Date.now();
      const resultLimit = Math.max(1, query.limit ?? this.options.config.topK);

      let queryEmbedding: Float32Array | null = null;
      let model: string | undefined;
      if (this.options.embedder) {
        try {
          queryEmbedding = await this.options.embedder.embedOne(query.query);
          model = this.options.embedder.model;
        } catch (error) {
          this.logger.warn(
            "memory: query embedding failed, using text search only",
            error,
          );
        }
      }

      const candidates = await this.searchCandidates({
        projectId: query.projectId,
        query: query.query,
        queryEmbedding,
        model,
        ...(query.kind !== undefined ? { kind: query.kind } : {}),
        ...(query.includeGlobal !== undefined
          ? { includeGlobal: query.includeGlobal }
          : {}),
        limit: Math.max(10, resultLimit * 5),
      });
      if (candidates.length === 0) return [];

      const results = ranker.rank(candidates, {
        now,
        halfLifeDays:
          query.halfLifeDays ?? this.options.config.decayHalfLifeDays,
        limit: resultLimit,
        maxTokens: query.maxTokens ?? this.options.config.maxInjectTokens,
      });
      await this.markUsed(
        results.map((result) => result.memory.id),
        now,
      );
      return results;
    } catch (error) {
      this.logError("search", error);
      return [];
    }
  }

  private ftsCandidates(
    query: CandidateQuery,
    limit: number,
  ): Array<{ memory: MemoryRecord; score: number }> {
    const sql = this.sql;
    if (!sql) return [];
    const match = sanitizeFtsQuery(query.query);
    if (!match) return [];

    const clauses: string[] = [
      "memories_fts MATCH ?",
      "m.archived = 0",
      "m.deleted_at IS NULL",
    ];
    const params: SqlValue[] = [match];
    this.pushProjectClause(clauses, params, query);
    if (query.kind !== undefined) {
      clauses.push("m.kind = ?");
      params.push(query.kind);
    }

    const rows = sql
      .prepare(
        `SELECT m.*, bm25(memories_fts) AS bm25_score
         FROM memories_fts
         JOIN memories m ON m.rowid = memories_fts.rowid
         WHERE ${clauses.join(" AND ")}
         ORDER BY bm25_score
         LIMIT ?`,
      )
      .all<MemoryRow & { bm25_score: number }>(...params, limit);
    // bm25() is negative and lower is better; flip it so higher is better.
    return rows.map((row) => ({
      memory: rowToRecord(row),
      score: -row.bm25_score,
    }));
  }

  private likeCandidates(
    query: CandidateQuery,
    limit: number,
  ): Array<{ memory: MemoryRecord; score: number }> {
    const needle = query.query.trim();
    if (!needle) return [];

    if (this.sql) {
      const clauses: string[] = [
        "m.text LIKE ? ESCAPE '\\'",
        "m.archived = 0",
        "m.deleted_at IS NULL",
      ];
      const params: SqlValue[] = [`%${escapeLike(needle)}%`];
      this.pushProjectClause(clauses, params, query);
      if (query.kind !== undefined) {
        clauses.push("m.kind = ?");
        params.push(query.kind);
      }
      return this.sql
        .prepare(
          `SELECT m.* FROM memories m
           WHERE ${clauses.join(" AND ")}
           ORDER BY m.updated_at DESC, m.id ASC
           LIMIT ?`,
        )
        .all<MemoryRow>(...params, limit)
        .map((row, index) => ({
          memory: rowToRecord(row),
          score: 1 / (index + 1),
        }));
    }

    const lower = needle.toLowerCase();
    return [...this.jsonState.memories.values()]
      .filter(
        (memory) =>
          memory.archived === 0 &&
          memory.deletedAt === null &&
          matchesProjectFilter(
            memory,
            query.projectId,
            query.includeGlobal,
          ) &&
          (query.kind === undefined || memory.kind === query.kind) &&
          memory.text.toLowerCase().includes(lower),
      )
      .sort((a, b) => b.updatedAt - a.updatedAt || a.id.localeCompare(b.id))
      .slice(0, limit)
      .map((memory, index) => ({
        memory: { ...memory },
        score: 1 / (index + 1),
      }));
  }

  private vectorRows(
    model: string,
    query: CandidateQuery,
  ): Array<{ memory: MemoryRecord; embedding: Float32Array }> {
    if (this.sql) {
      const clauses: string[] = [
        "v.model = ?",
        "m.archived = 0",
        "m.deleted_at IS NULL",
      ];
      const params: SqlValue[] = [model];
      this.pushProjectClause(clauses, params, query);
      if (query.kind !== undefined) {
        clauses.push("m.kind = ?");
        params.push(query.kind);
      }
      return this.sql
        .prepare(
          `SELECT m.*, v.embedding AS embedding
           FROM vectors v JOIN memories m ON m.id = v.memory_id
           WHERE ${clauses.join(" AND ")}`,
        )
        .all<MemoryRow & { embedding: Uint8Array }>(...params)
        .map((row) => ({
          memory: rowToRecord(row),
          embedding: blobToFloat32(row.embedding),
        }));
    }

    const rows: Array<{ memory: MemoryRecord; embedding: Float32Array }> = [];
    for (const vector of this.jsonState.vectors.values()) {
      if (vector.model !== model) continue;
      const memory = this.jsonState.memories.get(vector.memoryId);
      if (!memory || memory.archived !== 0 || memory.deletedAt !== null) {
        continue;
      }
      if (query.kind !== undefined && memory.kind !== query.kind) continue;
      if (
        !matchesProjectFilter(memory, query.projectId, query.includeGlobal)
      ) {
        continue;
      }
      rows.push({
        memory: { ...memory },
        embedding: Float32Array.from(vector.embedding),
      });
    }
    return rows;
  }

  private pushProjectClause(
    clauses: string[],
    params: SqlValue[],
    query: CandidateQuery,
  ): void {
    if (query.includeGlobal === true) {
      clauses.push("(m.project_id = ? OR m.scope = 'global')");
    } else {
      clauses.push("m.project_id = ?");
    }
    params.push(query.projectId);
  }

  // ---------------------------------------------------------------- decay

  private async runDecay(): Promise<void> {
    try {
      const now = Date.now();
      const last = this.metaNumber("last_decay_at") ?? 0;
      if (now - last < DECAY_INTERVAL_MS) return;

      const halfLifeDays = this.options.config.decayHalfLifeDays;
      if (!(halfLifeDays > 0)) return;
      const minRecency = this.options.config.decayMinRecency;

      const active = await this.list({ includeArchived: false });
      for (const memory of active) {
        const reference =
          memory.lastUsedAt ?? memory.updatedAt ?? memory.createdAt;
        const ageDays = Math.max(0, (now - reference) / MILLISECONDS_PER_DAY);
        const recency = Math.exp((-Math.LN2 * ageDays) / halfLifeDays);
        if (recency < minRecency) {
          await this.archive(memory.id, "decay");
        }
      }
      this.setMeta("last_decay_at", String(now));
    } catch (error) {
      this.logError("decay", error);
    }
  }

  // ---------------------------------------------------------------- helpers

  private logError(method: string, error: unknown): void {
    this.logger.error(`memory store: ${method} failed`, error);
  }

  /**
   * Run `fn` inside a SQLite transaction when a SQL database is attached.
   * JSONL has no transactions; it simply runs `fn` (the op log is written
   * through immediately). Nested calls join the outer transaction.
   */
  private inTransaction<T>(fn: () => T): T {
    const sql = this.sql;
    if (!sql || this.transactionDepth > 0) return fn();
    sql.exec("BEGIN IMMEDIATE");
    this.transactionDepth++;
    try {
      const result = fn();
      sql.exec("COMMIT");
      return result;
    } catch (error) {
      try {
        sql.exec("ROLLBACK");
      } catch {
        // Nothing left to roll back.
      }
      throw error;
    } finally {
      this.transactionDepth--;
    }
  }

  private getRecord(id: string): MemoryRecord | null {
    if (this.sql) {
      const row = this.sql
        .prepare("SELECT * FROM memories WHERE id = ?")
        .get<MemoryRow>(id);
      return row ? rowToRecord(row) : null;
    }
    const memory = this.jsonState.memories.get(id);
    return memory ? { ...memory } : null;
  }

  private writeMemory(record: MemoryRecord): void {
    if (this.sql) {
      this.sql
        .prepare(
          `INSERT INTO memories (
             id, scope, project_id, kind, text, source_session, source_message,
             created_at, updated_at, importance, confidence, last_used_at,
             use_count, archived, deleted_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             scope = excluded.scope,
             project_id = excluded.project_id,
             kind = excluded.kind,
             text = excluded.text,
             source_session = excluded.source_session,
             source_message = excluded.source_message,
             created_at = excluded.created_at,
             updated_at = excluded.updated_at,
             importance = excluded.importance,
             confidence = excluded.confidence,
             last_used_at = excluded.last_used_at,
             use_count = excluded.use_count,
             archived = excluded.archived,
             deleted_at = excluded.deleted_at`,
        )
        .run(
          record.id,
          record.scope,
          record.projectId,
          record.kind,
          record.text,
          record.sourceSession,
          record.sourceMessage,
          record.createdAt,
          record.updatedAt,
          record.importance,
          record.confidence,
          record.lastUsedAt,
          record.useCount,
          record.archived,
          record.deletedAt,
        );
      return;
    }
    this.jsonState.memories.set(record.id, record);
    this.jsonl?.append({ type: "memory", ...record });
  }

  /**
   * Persist a vector and keep the model metadata in sync. Shared by `insert`
   * and `update` so both follow the same path, including the index rebuild
   * when the embedding model changes.
   */
  private storeVector(
    memoryId: string,
    model: string,
    embedding: Float32Array,
  ): void {
    const previous = this.getMeta("embedding_model");
    if (previous !== null && previous !== model) {
      // The embedding model changed: old vectors are meaningless.
      this.deleteVectorsExceptModel(model);
    }
    this.writeVector(memoryId, model, embedding);
    this.setMeta("embedding_model", model);
    this.setMeta("embedding_dim", String(embedding.length));
  }

  private writeVector(
    memoryId: string,
    model: string,
    embedding: Float32Array,
  ): void {
    if (this.sql) {
      this.sql
        .prepare(
          `INSERT INTO vectors (memory_id, model, dim, embedding) VALUES (?, ?, ?, ?)
           ON CONFLICT(memory_id, model) DO UPDATE SET
             dim = excluded.dim,
             embedding = excluded.embedding`,
        )
        .run(memoryId, model, embedding.length, float32ToBlob(embedding));
      return;
    }
    const stored: StoredVector = {
      memoryId,
      model,
      dim: embedding.length,
      embedding: Float32Array.from(embedding),
    };
    this.jsonState.vectors.set(vectorKey(memoryId, model), stored);
    this.jsonl?.append({
      type: "vector",
      memoryId,
      model,
      dim: stored.dim,
      embedding: Array.from(stored.embedding),
    });
  }

  private deleteVectorsExceptModel(model: string): void {
    if (this.sql) {
      this.sql.prepare("DELETE FROM vectors WHERE model != ?").run(model);
      return;
    }
    for (const [key, vector] of [...this.jsonState.vectors]) {
      if (vector.model === model) continue;
      this.jsonState.vectors.delete(key);
      this.jsonl?.append({
        type: "vector-delete",
        memoryId: vector.memoryId,
        model: vector.model,
      });
    }
  }

  private deleteMemory(id: string): void {
    if (this.sql) {
      // Explicit even though the FK cascades: works if foreign_keys is off.
      this.sql.prepare("DELETE FROM vectors WHERE memory_id = ?").run(id);
      this.sql.prepare("DELETE FROM memories WHERE id = ?").run(id);
      return;
    }
    this.jsonState.memories.delete(id);
    this.dropVectorsOf(id);
    this.jsonl?.append({ type: "memory-delete", id });
  }

  private dropVectorsOf(memoryId: string): void {
    const prefix = `${memoryId}\u0000`;
    for (const key of [...this.jsonState.vectors.keys()]) {
      if (key.startsWith(prefix)) this.jsonState.vectors.delete(key);
    }
  }

  private getMeta(key: string): string | null {
    if (this.sql) {
      const row = this.sql
        .prepare("SELECT value FROM meta WHERE key = ?")
        .get<{ value: string }>(key);
      return row?.value ?? null;
    }
    return this.jsonState.meta.get(key) ?? null;
  }

  private setMeta(key: string, value: string): void {
    if (this.sql) {
      this.sql
        .prepare(
          "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        )
        .run(key, value);
      return;
    }
    this.jsonState.meta.set(key, value);
    this.jsonl?.append({ type: "meta", key, value });
  }

  private ensureMeta(key: string, value: string): void {
    if (this.getMeta(key) !== null) return;
    this.setMeta(key, value);
  }

  private metaNumber(key: string): number | null {
    const raw = this.getMeta(key);
    if (raw === null) return null;
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
  }

  private auditSync(action: string, detail: Record<string, unknown>): void {
    const raw = this.getMeta("audit_log");
    let entries: unknown[] = [];
    if (raw) {
      try {
        const parsed: unknown = JSON.parse(raw);
        if (Array.isArray(parsed)) entries = parsed;
      } catch {
        entries = [];
      }
    }
    entries.push({ action, detail, at: Date.now() });
    while (entries.length > AUDIT_LOG_CAP) entries.shift();
    this.setMeta("audit_log", JSON.stringify(entries));
  }

  // ---------------------------------------------------------------- JSONL

  private replayJsonl(): void {
    this.jsonState.memories.clear();
    this.jsonState.vectors.clear();
    this.jsonState.meta.clear();
    if (!this.jsonl) return;

    for (const raw of this.jsonl.readAll()) {
      if (!raw || typeof raw !== "object") continue;
      const record = raw as Record<string, unknown>;
      switch (record.type) {
        case "memory": {
          const memory = jsonRecordToMemory(record);
          if (memory) this.jsonState.memories.set(memory.id, memory);
          break;
        }
        case "memory-delete": {
          const id = typeof record.id === "string" ? record.id : "";
          if (!id) break;
          this.jsonState.memories.delete(id);
          this.dropVectorsOf(id);
          break;
        }
        case "vector": {
          const memoryId =
            typeof record.memoryId === "string" ? record.memoryId : "";
          const model = typeof record.model === "string" ? record.model : "";
          if (!memoryId || !model || !Array.isArray(record.embedding)) break;
          const embedding = Float32Array.from(
            record.embedding.map((value) => numberOr(value, 0)),
          );
          this.jsonState.vectors.set(vectorKey(memoryId, model), {
            memoryId,
            model,
            dim: embedding.length,
            embedding,
          });
          break;
        }
        case "vector-delete": {
          const memoryId =
            typeof record.memoryId === "string" ? record.memoryId : "";
          if (!memoryId) break;
          if (typeof record.model === "string") {
            this.jsonState.vectors.delete(vectorKey(memoryId, record.model));
          } else {
            this.dropVectorsOf(memoryId);
          }
          break;
        }
        case "meta": {
          if (typeof record.key !== "string") break;
          this.jsonState.meta.set(record.key, String(record.value ?? ""));
          break;
        }
        case "meta-delete": {
          if (typeof record.key === "string") {
            this.jsonState.meta.delete(record.key);
          }
          break;
        }
        default:
          break;
      }
    }
  }

  private rewriteJsonl(): void {
    if (!this.jsonl) return;
    const records: unknown[] = [];
    for (const [key, value] of this.jsonState.meta) {
      records.push({ type: "meta", key, value });
    }
    for (const memory of this.jsonState.memories.values()) {
      records.push({ type: "memory", ...memory });
    }
    for (const vector of this.jsonState.vectors.values()) {
      records.push({
        type: "vector",
        memoryId: vector.memoryId,
        model: vector.model,
        dim: vector.dim,
        embedding: Array.from(vector.embedding),
      });
    }
    this.jsonl.rewrite(records);
  }
}

export async function createMemoryStore(
  options: MemoryStoreOptions,
): Promise<MemoryStore> {
  const store = new MemoryStoreImpl(options);
  await store.init();
  return store;
}

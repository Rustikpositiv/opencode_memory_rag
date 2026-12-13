/**
 * Shared contracts for opencode-memory-rag.
 *
 * This file is the single source of truth for cross-module types. The
 * orchestrator owns it; workstreams code against it and may add private
 * helper types inside their own modules, never here.
 */

export type MemoryScope = "project" | "global";

/** Where project databases live: the shared data dir or inside the project. */
export type MemoryStorageMode = "shared" | "project";

export type MemoryKind =
  | "fact"
  | "decision"
  | "preference"
  | "command"
  | "bugfix"
  | "convention";

export const MEMORY_KINDS: readonly MemoryKind[] = [
  "fact",
  "decision",
  "preference",
  "command",
  "bugfix",
  "convention",
] as const;

export function isMemoryKind(value: unknown): value is MemoryKind {
  return (
    typeof value === "string" &&
    (MEMORY_KINDS as readonly string[]).includes(value)
  );
}

/** One atomic memory row (the `memories` table). */
export interface MemoryRecord {
  id: string;
  scope: MemoryScope;
  projectId: string | null;
  kind: MemoryKind;
  text: string;
  sourceSession: string | null;
  sourceMessage: string | null;
  createdAt: number;
  updatedAt: number;
  importance: number;
  confidence: number;
  lastUsedAt: number | null;
  useCount: number;
  archived: 0 | 1;
  deletedAt: number | null;
}

export interface MemoryPatch {
  text?: string;
  kind?: MemoryKind;
  importance?: number;
  confidence?: number;
  lastUsedAt?: number | null;
  useCount?: number;
  archived?: 0 | 1;
  deletedAt?: number | null;
  updatedAt?: number;
}

export interface SaveMemoryInput {
  text: string;
  kind: MemoryKind;
  importance?: number;
  confidence?: number;
  scope?: MemoryScope;
  projectId?: string | null;
  sourceSession?: string | null;
  sourceMessage?: string | null;
  now?: number;
}

export type SaveAction = "inserted" | "updated" | "superseded";

export interface SaveMemoryResult {
  action: SaveAction;
  record: MemoryRecord;
  supersededId?: string;
}

export interface SearchQuery {
  projectId: string;
  query: string;
  kind?: MemoryKind;
  limit?: number;
  maxTokens?: number;
  includeGlobal?: boolean;
  now?: number;
  halfLifeDays?: number;
}

export interface RankBreakdown {
  rrf: number;
  importanceMultiplier: number;
  recency: number;
  useBonus: number;
  vectorRank: number | null;
  ftsRank: number | null;
}

export interface SearchResult {
  memory: MemoryRecord;
  score: number;
  vectorRank?: number | null;
  ftsRank?: number | null;
  breakdown?: RankBreakdown;
}

export interface RankCandidate {
  memory: MemoryRecord;
  vectorScore?: number | null;
  vectorRank?: number | null;
  ftsScore?: number | null;
  ftsRank?: number | null;
}

export interface RankOptions {
  now: number;
  halfLifeDays: number;
  limit: number;
  maxTokens?: number;
  rrfK?: number;
}

/** Pure fusion + ranking + token packing. Implemented in src/search/rank.ts. */
export interface Ranker {
  rank(candidates: RankCandidate[], options: RankOptions): SearchResult[];
}

export interface ForgetFilter {
  id?: string;
  query?: string;
  projectId?: string;
  kind?: MemoryKind;
}

export interface ForgetOptions {
  confirm?: boolean;
  now?: number;
  limit?: number;
}

export interface MemoryStats {
  dbPath: string;
  backend: string;
  total: number;
  active: number;
  archived: number;
  deleted: number;
  byKind: Record<string, number>;
  vectors: number;
  model: string | null;
  dim: number | null;
}

/**
 * Embedding backend. Implementations must be lazy: no model is loaded until
 * the first embed() call. Vectors are L2-normalized.
 */
export interface Embedder {
  readonly model: string;
  readonly dim: number;
  embed(texts: string[]): Promise<Float32Array[]>;
  embedOne(text: string): Promise<Float32Array>;
  dispose(): Promise<void>;
}

export interface MemoryListFilter {
  projectId?: string;
  scope?: MemoryScope;
  kind?: MemoryKind;
  includeArchived?: boolean;
  includeDeleted?: boolean;
  limit?: number;
}

export interface VectorRow {
  memoryId: string;
  embedding: Float32Array;
}

export interface CandidateQuery {
  projectId: string;
  query: string;
  queryEmbedding?: Float32Array | null;
  model?: string;
  kind?: MemoryKind;
  includeGlobal?: boolean;
  limit?: number;
}

/** Durable store. Exactly one instance per project database. */
export interface MemoryStore {
  readonly dbPath: string;
  readonly backend: string;
  init(): Promise<void>;
  close(): Promise<void>;
  insert(
    input: SaveMemoryInput,
    embedding?: Float32Array | null,
  ): Promise<MemoryRecord>;
  update(id: string, patch: MemoryPatch): Promise<MemoryRecord | null>;
  get(id: string): Promise<MemoryRecord | null>;
  list(filter?: MemoryListFilter): Promise<MemoryRecord[]>;
  getVector(memoryId: string, model: string): Promise<Float32Array | null>;
  listVectors(model: string, projectId?: string): Promise<VectorRow[]>;
  searchCandidates(query: CandidateQuery): Promise<RankCandidate[]>;
  search(query: SearchQuery): Promise<SearchResult[]>;
  forget(
    filter: ForgetFilter,
    options?: ForgetOptions,
  ): Promise<MemoryRecord[]>;
  stats(): Promise<MemoryStats>;
  markUsed(ids: string[], now?: number): Promise<void>;
  archive(id: string, reason: string, supersededBy?: string): Promise<void>;
  audit(action: string, detail: Record<string, unknown>): Promise<void>;
  recent(projectId: string, limit?: number): Promise<MemoryRecord[]>;
}

export interface Logger {
  debug(message: string, meta?: unknown): void;
  info(message: string, meta?: unknown): void;
  warn(message: string, meta?: unknown): void;
  error(message: string, meta?: unknown): void;
}

export interface MemoryStoreOptions {
  dbPath: string;
  projectId: string;
  config: MemoryConfig;
  embedder?: Embedder | null;
  ranker?: Ranker | null;
  logger?: Logger;
}

export type MemoryStoreFactory = (
  options: MemoryStoreOptions,
) => Promise<MemoryStore>;

export type SqlValue = string | number | bigint | null | Uint8Array;

export interface SqlStatement {
  run(...params: SqlValue[]): { changes: number; lastInsertRowid: number | bigint };
  get<T = Record<string, unknown>>(...params: SqlValue[]): T | undefined;
  all<T = Record<string, unknown>>(...params: SqlValue[]): T[];
}

export interface SqlDatabase {
  readonly name: string;
  readonly path: string;
  exec(sql: string): void;
  prepare(sql: string): SqlStatement;
  close(): void;
}

/**
 * Minimal durable JSONL fallback used when no SQLite runtime is available.
 * The store keeps its working set in memory and flushes through this handle.
 */
export interface JsonlDatabase {
  readonly name: string;
  readonly path: string;
  readAll<T = Record<string, unknown>>(): T[];
  append(record: unknown): void;
  rewrite(records: unknown[]): void;
  close(): void;
}

export type DatabaseHandle =
  | { kind: "sqlite"; db: SqlDatabase }
  | { kind: "jsonl"; db: JsonlDatabase };

/** Plugin configuration (ctx.options), fully resolved with defaults. */
export interface MemoryConfig {
  embeddingModel: string;
  embeddingDtype: string;
  maxInjectTokens: number;
  topK: number;
  autoExtract: boolean;
  extractModel: string | null;
  dedupeThreshold: number;
  decayHalfLifeDays: number;
  dbDir: string | null;
  minInjectScore: number;
  extractEveryTurns: number;
  decayMinRecency: number;
  maxMemoryChars: number;
  enableGlobal: boolean;
  storageMode: MemoryStorageMode;
}

/** A validated record produced by the extraction model. */
export interface ExtractedMemory {
  kind: MemoryKind;
  text: string;
  importance: number;
  conflictWith?: string | null;
}

export interface ConsolidateOptions {
  projectId: string;
  config: MemoryConfig;
  store: MemoryStore;
  embedder: Embedder;
  now?: number;
}

export interface ConsolidateResult {
  action: SaveAction;
  record: MemoryRecord;
  supersededId?: string;
  duplicateOf?: string;
}

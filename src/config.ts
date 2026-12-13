import { homedir } from "node:os";
import { join, resolve } from "node:path";
import type { MemoryConfig, MemoryStorageMode } from "./types.js";

export const MEMORY_DIR_NAME = "memory";

export const DEFAULT_CONFIG: MemoryConfig = {
  embeddingModel: "Xenova/bge-m3",
  embeddingDtype: "q8",
  maxInjectTokens: 800,
  topK: 8,
  autoExtract: true,
  extractModel: null,
  dedupeThreshold: 0.92,
  decayHalfLifeDays: 30,
  dbDir: null,
  minInjectScore: 0.15,
  extractEveryTurns: 3,
  decayMinRecency: 0.05,
  maxMemoryChars: 2000,
  enableGlobal: true,
  storageMode: "shared",
};

function asString(value: unknown, fallback: string): string {
  return typeof value === "string" && value.trim() ? value.trim() : fallback;
}

function asNumber(
  value: unknown,
  fallback: number,
  min: number,
  max: number,
): number {
  const n = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function asBoolean(value: unknown, fallback: boolean): boolean {
  if (typeof value === "boolean") return value;
  if (value === "true") return true;
  if (value === "false") return false;
  return fallback;
}

/**
 * Merge ctx.options over defaults. Unknown keys are ignored; every numeric
 * value is clamped so a bad config can never break a session.
 */
export function resolveConfig(
  options?: Record<string, unknown> | null,
): MemoryConfig {
  const o = options ?? {};
  return {
    embeddingModel: asString(o.embeddingModel, DEFAULT_CONFIG.embeddingModel),
    embeddingDtype: asString(o.embeddingDtype, DEFAULT_CONFIG.embeddingDtype),
    maxInjectTokens: Math.floor(
      asNumber(o.maxInjectTokens, DEFAULT_CONFIG.maxInjectTokens, 64, 32_000),
    ),
    topK: Math.floor(asNumber(o.topK, DEFAULT_CONFIG.topK, 1, 50)),
    autoExtract: asBoolean(o.autoExtract, DEFAULT_CONFIG.autoExtract),
    extractModel:
      typeof o.extractModel === "string" && o.extractModel.trim()
        ? o.extractModel.trim()
        : DEFAULT_CONFIG.extractModel,
    dedupeThreshold: asNumber(
      o.dedupeThreshold,
      DEFAULT_CONFIG.dedupeThreshold,
      0,
      1,
    ),
    decayHalfLifeDays: asNumber(
      o.decayHalfLifeDays,
      DEFAULT_CONFIG.decayHalfLifeDays,
      1,
      3650,
    ),
    dbDir:
      typeof o.dbDir === "string" && o.dbDir.trim() ? o.dbDir.trim() : null,
    minInjectScore: asNumber(
      o.minInjectScore,
      DEFAULT_CONFIG.minInjectScore,
      0,
      10,
    ),
    extractEveryTurns: Math.floor(
      asNumber(o.extractEveryTurns, DEFAULT_CONFIG.extractEveryTurns, 1, 100),
    ),
    decayMinRecency: asNumber(
      o.decayMinRecency,
      DEFAULT_CONFIG.decayMinRecency,
      0,
      1,
    ),
    maxMemoryChars: Math.floor(
      asNumber(o.maxMemoryChars, DEFAULT_CONFIG.maxMemoryChars, 80, 20_000),
    ),
    enableGlobal: asBoolean(o.enableGlobal, DEFAULT_CONFIG.enableGlobal),
    storageMode:
      o.storageMode === "project" || o.storageMode === "per-project"
        ? ("project" as MemoryStorageMode)
        : ("shared" as MemoryStorageMode),
  };
}

/**
 * Base data dir: explicit dbDir, else $XDG_DATA_HOME/opencode, else
 * ~/.local/share/opencode.
 */
export function resolveDataDir(dbDir?: string | null): string {
  if (dbDir && dbDir.trim()) return resolve(dbDir.trim());
  const xdg = process.env.XDG_DATA_HOME;
  const base = xdg && xdg.trim() ? xdg : join(homedir(), ".local", "share");
  return join(base, "opencode");
}

export function projectDbPath(dataDir: string, projectId: string): string {
  return join(dataDir, MEMORY_DIR_NAME, `${sanitizeProjectId(projectId)}.db`);
}

/**
 * Project-local database: `<project>/.opencode/memory/<projectID>.db`.
 * Deleting the project directory then deletes its memory with it.
 */
export function projectLocalDbPath(
  projectRoot: string,
  projectId: string,
): string {
  return join(
    projectRoot,
    ".opencode",
    MEMORY_DIR_NAME,
    `${sanitizeProjectId(projectId)}.db`,
  );
}

export function globalDbPath(dataDir: string): string {
  return join(dataDir, MEMORY_DIR_NAME, "global.db");
}

/** Project ids become file names, so keep them filesystem-safe on Windows. */
export function sanitizeProjectId(projectId: string): string {
  const cleaned = projectId
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^\.+/, "_")
    .slice(0, 120);
  return cleaned || "unknown";
}

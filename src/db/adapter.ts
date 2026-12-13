/**
 * Backend selection for the memory database.
 *
 * Preference order (docs/ARCH.md §2): `bun:sqlite` → `node:sqlite` →
 * `better-sqlite3` → JSONL. Each attempt is fully guarded: an import that is
 * missing or an open that fails is logged and the next backend is tried.
 * The JSONL fallback never throws, so `openDatabase` always returns a handle.
 *
 * `OPENCODE_MEMORY_DB_BACKEND` pins a backend for tests:
 * `"jsonl" | "node" | "better-sqlite3" | "bun" | "auto"` (default `auto`).
 * A pinned SQLite backend still degrades to JSONL if it cannot be opened.
 */

import { mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import type { DatabaseHandle, Logger } from "../types.js";
import { JsonlDatabase } from "./jsonl.js";
import { SqliteDatabase, type SqliteDriver } from "./sqlite.js";

type Backend = "bun" | "node" | "better-sqlite3" | "jsonl";

const DEFAULT_ORDER: readonly Backend[] = [
  "bun",
  "node",
  "better-sqlite3",
  "jsonl",
] as const;

/** `process.env` is read per call so tests can flip the override. */
function requestedBackend(): Backend | "auto" {
  const raw = (process.env.OPENCODE_MEMORY_DB_BACKEND ?? "").trim().toLowerCase();
  switch (raw) {
    case "bun":
    case "node":
    case "better-sqlite3":
    case "jsonl":
      return raw;
    default:
      return "auto";
  }
}

function backendOrder(): Backend[] {
  const requested = requestedBackend();
  if (requested === "auto") {
    // Do not even attempt bun:sqlite outside Bun: it is expected to fail.
    return DEFAULT_ORDER.filter(
      (backend) => backend !== "bun" || isBunRuntime(),
    );
  }
  if (requested === "jsonl") return ["jsonl"];
  // A pinned SQLite backend keeps the fail-open JSONL escape hatch.
  return [requested, "jsonl"];
}

function isBunRuntime(): boolean {
  return typeof (globalThis as { Bun?: unknown }).Bun !== "undefined";
}

async function openBunSqlite(path: string): Promise<SqliteDriver> {
  if (!isBunRuntime()) throw new Error("Bun runtime is not available");
  const specifier = "bun:sqlite";
  const module = (await import(specifier)) as {
    Database: new (path: string) => SqliteDriver;
  };
  return new module.Database(path);
}

async function openNodeSqlite(path: string): Promise<SqliteDriver> {
  const module = await import("node:sqlite");
  return new module.DatabaseSync(path) as unknown as SqliteDriver;
}

async function openBetterSqlite3(path: string): Promise<SqliteDriver> {
  const specifier = "better-sqlite3";
  const module = (await import(specifier)) as {
    default?: new (path: string) => SqliteDriver;
  };
  const Database = module.default;
  if (typeof Database !== "function") {
    throw new Error("better-sqlite3 has no default export");
  }
  return new Database(path);
}

async function openSqliteBackend(
  backend: Exclude<Backend, "jsonl">,
  path: string,
): Promise<SqliteDriver> {
  switch (backend) {
    case "bun":
      return openBunSqlite(path);
    case "node":
      return openNodeSqlite(path);
    case "better-sqlite3":
      return openBetterSqlite3(path);
  }
}

function backendName(backend: Exclude<Backend, "jsonl">): string {
  switch (backend) {
    case "bun":
      return "bun:sqlite";
    case "node":
      return "node:sqlite";
    case "better-sqlite3":
      return "better-sqlite3";
  }
}

export async function openDatabase(
  path: string,
  logger?: Logger,
): Promise<DatabaseHandle> {
  try {
    await mkdir(dirname(path), { recursive: true });
  } catch (error) {
    logger?.warn(`memory: cannot create directory for ${path}`, error);
  }

  const requested = requestedBackend();
  for (const backend of backendOrder()) {
    if (backend === "jsonl") {
      logger?.debug(`memory: using JSONL fallback at ${path}`);
      return { kind: "jsonl", db: new JsonlDatabase(path) };
    }
    try {
      const driver = await openSqliteBackend(backend, path);
      const db = new SqliteDatabase(driver, {
        path,
        name: backendName(backend),
        logger,
      });
      logger?.debug(`memory: using ${db.name} at ${path}`);
      return { kind: "sqlite", db };
    } catch (error) {
      const message = `memory: ${backend} backend unavailable, trying the next one`;
      // An explicitly pinned backend that fails is worth a warning; a missing
      // optional module during auto-detection is routine.
      if (requested === backend) logger?.warn(message, error);
      else logger?.debug(message, error);
    }
  }

  // Unreachable: the JSONL branch above never throws.
  return { kind: "jsonl", db: new JsonlDatabase(path) };
}

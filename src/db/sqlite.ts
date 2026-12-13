/**
 * Uniform SQLite wrapper.
 *
 * The plugin may run on Bun (`bun:sqlite`), Node (`node:sqlite`) or a host
 * that ships `better-sqlite3`. All three expose roughly the same API but
 * differ in the exact types they return, so this module normalizes them to
 * the `SqlDatabase` / `SqlStatement` contracts from `src/types.ts`:
 *
 * - `run()` always resolves to `{ changes, lastInsertRowid }` (numbers or a
 *   bigint for the rowid), whichever driver produced it;
 * - `Uint8Array` parameters are turned into `Buffer` views, which every
 *   driver accepts as a BLOB;
 * - `close()` is idempotent.
 *
 * Every pragma is applied best-effort: a runtime that rejects one (for
 * example a read-only database refusing WAL) must not take the session down.
 */

import type { Logger, SqlDatabase, SqlStatement, SqlValue } from "../types.js";

/** Statement shape shared by bun:sqlite, node:sqlite and better-sqlite3. */
export interface SqliteDriverStatement {
  run(...params: unknown[]): unknown;
  get(...params: unknown[]): unknown;
  all(...params: unknown[]): unknown[];
}

/** Database shape shared by bun:sqlite, node:sqlite and better-sqlite3. */
export interface SqliteDriver {
  exec(sql: string): unknown;
  prepare(sql: string): SqliteDriverStatement;
  close(): unknown;
}

export interface SqliteWrapperOptions {
  path: string;
  /** Human-readable backend name, e.g. "node:sqlite". */
  name: string;
  logger?: Logger | undefined;
}

/** Pragmas required by docs/ARCH.md, applied in this order. */
const PRAGMAS = [
  "journal_mode = WAL",
  "foreign_keys = ON",
  "busy_timeout = 5000",
  "synchronous = NORMAL",
] as const;

/** Blobs are bound as Buffer views; everything else is passed through. */
function toDriverParam(value: SqlValue): unknown {
  if (value instanceof Uint8Array && !Buffer.isBuffer(value)) {
    return Buffer.from(value.buffer, value.byteOffset, value.byteLength);
  }
  return value;
}

/** Normalize `run()` across drivers to `{ changes, lastInsertRowid }`. */
function normalizeRunResult(result: unknown): {
  changes: number;
  lastInsertRowid: number | bigint;
} {
  if (result && typeof result === "object") {
    const record = result as { changes?: unknown; lastInsertRowid?: unknown };
    const changes =
      typeof record.changes === "number"
        ? record.changes
        : Number(record.changes ?? 0);
    const lastInsertRowid =
      typeof record.lastInsertRowid === "bigint" ||
      typeof record.lastInsertRowid === "number"
        ? record.lastInsertRowid
        : Number(record.lastInsertRowid ?? 0);
    return {
      changes: Number.isFinite(changes) ? changes : 0,
      lastInsertRowid,
    };
  }
  return { changes: 0, lastInsertRowid: 0 };
}

class WrappedStatement implements SqlStatement {
  constructor(private readonly statement: SqliteDriverStatement) {}

  run(...params: SqlValue[]): { changes: number; lastInsertRowid: number | bigint } {
    return normalizeRunResult(this.statement.run(...params.map(toDriverParam)));
  }

  get<T = Record<string, unknown>>(...params: SqlValue[]): T | undefined {
    const row = this.statement.get(...params.map(toDriverParam));
    return (row ?? undefined) as T | undefined;
  }

  all<T = Record<string, unknown>>(...params: SqlValue[]): T[] {
    return this.statement.all(...params.map(toDriverParam)) as T[];
  }
}

export class SqliteDatabase implements SqlDatabase {
  readonly name: string;
  readonly path: string;
  private readonly driver: SqliteDriver;
  private readonly logger: Logger | undefined;
  private closed = false;

  constructor(driver: SqliteDriver, options: SqliteWrapperOptions) {
    this.driver = driver;
    this.name = options.name;
    this.path = options.path;
    this.logger = options.logger;
    this.applyPragmas();
  }

  private applyPragmas(): void {
    for (const pragma of PRAGMAS) {
      try {
        this.driver.exec(`PRAGMA ${pragma};`);
      } catch (error) {
        this.logger?.warn(`memory: sqlite pragma failed (${pragma})`, error);
      }
    }
  }

  exec(sql: string): void {
    this.driver.exec(sql);
  }

  prepare(sql: string): SqlStatement {
    return new WrappedStatement(this.driver.prepare(sql));
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.driver.close();
    } catch (error) {
      this.logger?.warn("memory: sqlite close failed", error);
    }
  }
}

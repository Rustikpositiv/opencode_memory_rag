/**
 * Durable JSONL fallback used when no SQLite runtime can be opened.
 *
 * The file is a sequence of JSON objects, one per line (`{ "type": ..., ... }`);
 * the in-memory `MemoryStore` decides what the records mean. Reads are cached
 * after the first load, appends are written through immediately, and a rewrite
 * replaces the file atomically (write to a sibling temp file, fsync, rename).
 *
 * Broken lines (a torn write, hand-edited garbage) are skipped instead of
 * failing the whole load, as required by docs/ARCH.md §6.
 */

import {
  appendFileSync,
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  writeSync,
} from "node:fs";
import { dirname } from "node:path";
import type { JsonlDatabase as JsonlDatabaseContract } from "../types.js";

export class JsonlDatabase implements JsonlDatabaseContract {
  readonly name = "jsonl";
  readonly path: string;
  private cache: unknown[] | null = null;
  private closed = false;

  constructor(path: string) {
    this.path = path;
  }

  readAll<T = Record<string, unknown>>(): T[] {
    if (this.cache === null) this.cache = this.load();
    // Hand out a copy of the array: callers may sort/slice/filter it.
    return [...this.cache] as T[];
  }

  private load(): unknown[] {
    if (!existsSync(this.path)) return [];
    let raw: string;
    try {
      raw = readFileSync(this.path, "utf8");
    } catch {
      return [];
    }
    const records: unknown[] = [];
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        records.push(JSON.parse(trimmed));
      } catch {
        // Skip a broken line; the rest of the file is still usable.
      }
    }
    return records;
  }

  append(record: unknown): void {
    this.assertOpen();
    this.ensureDirectory();
    appendFileSync(this.path, `${JSON.stringify(record)}\n`);
    // Keep the cache coherent without re-reading the file.
    if (this.cache !== null) this.cache.push(record);
  }

  rewrite(records: unknown[]): void {
    this.assertOpen();
    this.ensureDirectory();
    const tmpPath = `${this.path}.${process.pid}.${Date.now()}.tmp`;
    const payload =
      records.map((record) => `${JSON.stringify(record)}\n`).join("");
    const fd = openSync(tmpPath, "w");
    try {
      writeSync(fd, payload);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmpPath, this.path);
    this.cache = [...records];
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    // Every write above is synchronous (write-through), so there is nothing
    // buffered left to flush; dropping the cache releases memory.
    this.cache = null;
  }

  private assertOpen(): void {
    if (this.closed) throw new Error("JsonlDatabase is closed");
  }

  private ensureDirectory(): void {
    mkdirSync(dirname(this.path), { recursive: true });
  }
}

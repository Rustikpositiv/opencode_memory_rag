/**
 * SQLite schema for the memory database: `memories`, `vectors`, `meta`,
 * indexes, the FTS5 index and its triggers.
 *
 * Everything here is idempotent (`IF NOT EXISTS` + a `schema_version` row in
 * `meta`), so opening an existing database is a no-op and opening an old one
 * applies the pending migrations.
 *
 * FTS5 is optional: when the runtime's SQLite was built without it (or the
 * DDL fails for any other reason) the schema still initializes and
 * `initSchema` reports `{ fts: false }`; search then falls back to LIKE.
 */

import type { SqlDatabase } from "../types.js";

export const SCHEMA_VERSION = 1;

const MEMORIES_DDL = `CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  scope TEXT NOT NULL,
  project_id TEXT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  source_session TEXT,
  source_message TEXT,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  importance REAL NOT NULL DEFAULT 0.5,
  confidence REAL NOT NULL DEFAULT 0.5,
  last_used_at INTEGER,
  use_count INTEGER NOT NULL DEFAULT 0,
  archived INTEGER NOT NULL DEFAULT 0,
  deleted_at INTEGER
)`;

const VECTORS_DDL = `CREATE TABLE IF NOT EXISTS vectors (
  memory_id TEXT NOT NULL,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  embedding BLOB NOT NULL,
  PRIMARY KEY (memory_id, model),
  FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
)`;

const META_DDL = `CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT
)`;

const INDEX_DDL: readonly string[] = [
  "CREATE INDEX IF NOT EXISTS memories_project_archived_idx ON memories(project_id, archived)",
  "CREATE INDEX IF NOT EXISTS memories_kind_idx ON memories(kind)",
  "CREATE INDEX IF NOT EXISTS memories_updated_at_idx ON memories(updated_at)",
  "CREATE INDEX IF NOT EXISTS vectors_model_idx ON vectors(model)",
];

/**
 * FTS5 external-content index over `memories.text`.
 *
 * `content_rowid='rowid'` (not 'id'): `memories.id` is a TEXT primary key, but
 * FTS5 external content maps to an INTEGER rowid. SQLite still gives the table
 * an implicit integer rowid, and the triggers below keep the index in sync
 * with it, so the assignment is by rowid and the join back is
 * `memories.rowid = memories_fts.rowid`.
 */
const FTS_DDL = `CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  text,
  content='memories',
  content_rowid='rowid'
)`;

const FTS_TRIGGERS: readonly string[] = [
  `CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.rowid, new.text);
  END`,
  `CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
  END`,
  `CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.rowid, new.text);
  END`,
];

const FTS_TRIGGER_NAMES: readonly string[] = [
  "memories_ai",
  "memories_ad",
  "memories_au",
];

/** Migration hooks for future schema versions; v1 is the baseline DDL. */
const MIGRATIONS: ReadonlyArray<{
  version: number;
  apply: (db: SqlDatabase) => void;
}> = [];

function objectExists(
  db: SqlDatabase,
  type: "table" | "trigger",
  name: string,
): boolean {
  const row = db
    .prepare("SELECT name FROM sqlite_master WHERE type = ? AND name = ?")
    .get<{ name: string }>(type, name);
  return Boolean(row);
}

function readSchemaVersion(db: SqlDatabase): number {
  const row = db
    .prepare("SELECT value FROM meta WHERE key = 'schema_version'")
    .get<{ value: string }>();
  if (!row) return 0;
  const version = Number.parseInt(row.value, 10);
  return Number.isFinite(version) ? version : 0;
}

function migrate(db: SqlDatabase): void {
  const current = readSchemaVersion(db);
  for (const migration of MIGRATIONS) {
    if (current < migration.version) migration.apply(db);
  }
  if (current < SCHEMA_VERSION) {
    db.prepare(
      "INSERT INTO meta(key, value) VALUES ('schema_version', ?) " +
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
    ).run(String(SCHEMA_VERSION));
  }
}

function initFts(db: SqlDatabase): boolean {
  try {
    const existed = objectExists(db, "table", "memories_fts");
    const triggersExisted = FTS_TRIGGER_NAMES.every((name) =>
      objectExists(db, "trigger", name),
    );
    db.exec(FTS_DDL);
    for (const trigger of FTS_TRIGGERS) db.exec(trigger);
    if (!existed || !triggersExisted) {
      // Contentless-external index: rebuild from the source table.
      db.exec("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')");
    }
    return true;
  } catch {
    // FTS5 unavailable (or DDL rejected): leave no half-built objects behind.
    try {
      for (const name of FTS_TRIGGER_NAMES) {
        db.exec(`DROP TRIGGER IF EXISTS ${name}`);
      }
      db.exec("DROP TABLE IF EXISTS memories_fts");
    } catch {
      // Best effort only.
    }
    return false;
  }
}

export function initSchema(db: SqlDatabase): { fts: boolean } {
  db.exec(MEMORIES_DDL);
  db.exec(VECTORS_DDL);
  db.exec(META_DDL);
  for (const index of INDEX_DDL) db.exec(index);
  migrate(db);
  return { fts: initFts(db) };
}

/**
 * Integration tests for the durable MemoryStore (src/memory/store.ts):
 * backend override, persistence across close/reopen, archived exclusion,
 * decay on init, forget with audit, and stats.
 *
 * Each test uses a temporary directory and a temporary OPENCODE_MEMORY_DB_BACKEND
 * override which is restored afterwards.
 */
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveConfig } from "../../src/config.js";
import { FakeEmbedder } from "../../src/embed/fake.js";
import { createMemoryStore } from "../../src/memory/store.js";
import { rrfRanker } from "../../src/search/rank.js";
import type { MemoryStore, SaveMemoryInput } from "../../src/types.js";

const PROJECT = "prj_store";
const DAY = 86_400_000;
const embedder = new FakeEmbedder(64);

const savedBackend = process.env.OPENCODE_MEMORY_DB_BACKEND;
const tempDirs: string[] = [];
const openStores: MemoryStore[] = [];

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "memory-store-"));
  tempDirs.push(dir);
  return dir;
}

function dbPath(dir: string): string {
  return join(dir, "memory.db");
}

async function openStore(
  dir: string,
  configOverrides: Record<string, unknown> = {},
): Promise<MemoryStore> {
  const store = await createMemoryStore({
    dbPath: dbPath(dir),
    projectId: PROJECT,
    config: resolveConfig({ embeddingModel: "fake", ...configOverrides }),
    embedder,
    ranker: rrfRanker,
  });
  openStores.push(store);
  return store;
}

async function insert(
  store: MemoryStore,
  text: string,
  extra: Partial<SaveMemoryInput> = {},
): Promise<{ id: string; text: string }> {
  const embedding = await embedder.embedOne(text);
  const record = await store.insert(
    { text, kind: "fact", projectId: PROJECT, ...extra },
    embedding,
  );
  return { id: record.id, text: record.text };
}

async function closeStore(store: MemoryStore): Promise<void> {
  await store.close();
  const index = openStores.indexOf(store);
  if (index >= 0) openStores.splice(index, 1);
}

afterEach(async () => {
  while (openStores.length) {
    const store = openStores.pop();
    if (store) await store.close().catch(() => undefined);
  }
  while (tempDirs.length) {
    const dir = tempDirs.pop();
    if (dir) await rm(dir, { recursive: true, force: true }).catch(() => undefined);
  }
  if (savedBackend === undefined) delete process.env.OPENCODE_MEMORY_DB_BACKEND;
  else process.env.OPENCODE_MEMORY_DB_BACKEND = savedBackend;
});

describe("MemoryStore backends", () => {
  it("honours the JSONL backend override", async () => {
    process.env.OPENCODE_MEMORY_DB_BACKEND = "jsonl";
    const store = await openStore(await tempDir());

    expect(store.backend).toBe("jsonl");
    const record = await insert(store, "JSONL stores records in a plain file.");
    expect((await store.get(record.id))?.text).toBe(
      "JSONL stores records in a plain file.",
    );
  });

  it("persists memories across close and reopen (JSONL)", async () => {
    process.env.OPENCODE_MEMORY_DB_BACKEND = "jsonl";
    const dir = await tempDir();
    const first = await openStore(dir);
    const a = await insert(first, "First durable fact.");
    const b = await insert(first, "Second durable fact.");
    await closeStore(first);

    const reopened = await openStore(dir);
    expect(reopened.backend).toBe("jsonl");
    const ids = (await reopened.list({ projectId: PROJECT }))
      .map((record) => record.id)
      .sort();
    expect(ids).toEqual([a.id, b.id].sort());
    expect((await reopened.get(a.id))?.text).toBe("First durable fact.");
  });

  it("persists memories across close and reopen (default backend)", async () => {
    const dir = await tempDir();
    const first = await openStore(dir);
    const a = await insert(first, "First durable fact.");
    const b = await insert(first, "Second durable fact.");
    await closeStore(first);

    const reopened = await openStore(dir);
    const ids = (await reopened.list({ projectId: PROJECT }))
      .map((record) => record.id)
      .sort();
    expect(ids).toEqual([a.id, b.id].sort());
    expect((await reopened.get(b.id))?.text).toBe("Second durable fact.");
  });

  it("excludes archived memories from search, lists and vectors", async () => {
    const store = await openStore(await tempDir());
    const keep = await insert(
      store,
      "PostgreSQL connection pooling is configured.",
    );
    const drop = await insert(
      store,
      "PostgreSQL connection pooling is deprecated.",
    );
    await store.archive(drop.id, "test");

    const results = await store.search({
      projectId: PROJECT,
      query: "PostgreSQL connection pooling",
      limit: 10,
      now: Date.now(),
      halfLifeDays: 30,
    });
    const resultIds = results.map((result) => result.memory.id);
    expect(resultIds).not.toContain(drop.id);
    expect(resultIds).toContain(keep.id);

    const vectorIds = (await store.listVectors(embedder.model, PROJECT)).map(
      (row) => row.memoryId,
    );
    expect(vectorIds).not.toContain(drop.id);
    expect(vectorIds).toContain(keep.id);

    const active = (await store.list({ projectId: PROJECT })).map((r) => r.id);
    expect(active).not.toContain(drop.id);

    const all = await store.list({
      projectId: PROJECT,
      includeArchived: true,
    });
    expect(all.map((record) => record.id)).toContain(drop.id);
  });

  it("decays very old memories on init", async () => {
    process.env.OPENCODE_MEMORY_DB_BACKEND = "jsonl";
    const dir = await tempDir();
    const now = Date.now();
    const ancient = now - 100 * DAY;
    const records = [
      {
        type: "memory",
        id: "mem_old",
        scope: "project",
        projectId: PROJECT,
        kind: "fact",
        text: "An ancient fact.",
        createdAt: ancient,
        updatedAt: ancient,
        importance: 0.5,
        confidence: 0.5,
        lastUsedAt: null,
        useCount: 0,
        archived: 0,
        deletedAt: null,
      },
      {
        type: "memory",
        id: "mem_new",
        scope: "project",
        projectId: PROJECT,
        kind: "fact",
        text: "A fresh fact.",
        createdAt: now,
        updatedAt: now,
        importance: 0.5,
        confidence: 0.5,
        lastUsedAt: null,
        useCount: 0,
        archived: 0,
        deletedAt: null,
      },
    ];
    await writeFile(
      dbPath(dir),
      `${records.map((record) => JSON.stringify(record)).join("\n")}\n`,
      "utf8",
    );

    const store = await openStore(dir, {
      decayHalfLifeDays: 1,
      decayMinRecency: 0.5,
    });

    const all = await store.list({
      projectId: PROJECT,
      includeArchived: true,
    });
    const byId = new Map(all.map((record) => [record.id, record]));
    expect(byId.get("mem_old")?.archived).toBe(1);
    expect(byId.get("mem_new")?.archived).toBe(0);
  });

  it("forgets only with confirm and writes an audit entry", async () => {
    process.env.OPENCODE_MEMORY_DB_BACKEND = "jsonl";
    const dir = await tempDir();
    const store = await openStore(dir);
    const record = await insert(store, "Temporary secretless fact.");

    expect(await store.forget({ id: record.id })).toEqual([]);
    expect(await store.get(record.id)).not.toBeNull();

    const deleted = await store.forget({ id: record.id }, { confirm: true });
    expect(deleted.map((item) => item.id)).toEqual([record.id]);
    expect(await store.get(record.id)).toBeNull();

    const stats = await store.stats();
    expect(stats.total).toBe(0);
    expect(stats.active).toBe(0);
    expect(stats.deleted).toBe(0); // hard delete, no tombstone row

    const raw = await readFile(dbPath(dir), "utf8");
    const parsed = raw
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line): Record<string, unknown> => JSON.parse(line) as Record<string, unknown>);
    const meta = new Map(
      parsed
        .filter((recordLine) => recordLine.type === "meta")
        .map((recordLine) => [
          String(recordLine.key),
          String(recordLine.value ?? ""),
        ]),
    );

    const audit = JSON.parse(meta.get("audit_log") ?? "[]") as Array<{
      action: string;
      detail: Record<string, unknown>;
    }>;
    expect(
      audit.some(
        (entry) => entry.action === "forget" && entry.detail.id === record.id,
      ),
    ).toBe(true);
    expect(meta.has(`deleted:${record.id}`)).toBe(true);
  });

  it("reports stats for active and archived memories", async () => {
    const dir = await tempDir();
    const store = await openStore(dir);
    await insert(store, "Active fact one.", { kind: "fact" });
    await insert(store, "Active preference.", { kind: "preference" });
    const archived = await insert(store, "Archived decision.", {
      kind: "decision",
    });
    await store.archive(archived.id, "test");

    const stats = await store.stats();
    expect(stats.total).toBe(3);
    expect(stats.active).toBe(2);
    expect(stats.archived).toBe(1);
    expect(stats.deleted).toBe(0);
    expect(stats.byKind.fact).toBe(1);
    expect(stats.byKind.preference).toBe(1);
    expect(stats.byKind.decision).toBe(1);
    expect(stats.vectors).toBe(3);
    expect(stats.model).toBe(embedder.model);
    expect(stats.dim).toBe(embedder.dim);
    expect(stats.dbPath).toBe(dbPath(dir));
    expect(stats.backend).toBe(store.backend);
  });
});

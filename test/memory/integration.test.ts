/**
 * Mandatory integration scenario:
 *  - save 3 memories, close the store, reopen it and find them by search;
 *  - project B never sees project A's memories;
 *  - forget really deletes (hard delete).
 *
 * Uses the deterministic FakeEmbedder: no model download, no network.
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveConfig } from "../../src/config.js";
import { FakeEmbedder } from "../../src/embed/fake.js";
import { createMemoryStore } from "../../src/memory/store.js";
import { rankCandidates } from "../../src/search/rank.js";
import type { MemoryStore, MemoryKind } from "../../src/types.js";

const embedder = new FakeEmbedder(64);
const ranker = { rank: rankCandidates };

const tempDirs: string[] = [];
const openStores: MemoryStore[] = [];

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "opencode-memory-it-"));
  tempDirs.push(dir);
  return dir;
}

async function openStore(dir: string, projectId: string): Promise<MemoryStore> {
  const store = await createMemoryStore({
    dbPath: join(dir, `${projectId}.db`),
    projectId,
    config: resolveConfig({
      embeddingModel: "fake",
      dbDir: dir,
      autoExtract: false,
      topK: 8,
    }),
    embedder,
    ranker,
  });
  await store.init();
  openStores.push(store);
  return store;
}

async function save(
  store: MemoryStore,
  projectId: string,
  text: string,
  kind: MemoryKind,
): Promise<string> {
  const embedding = await embedder.embedOne(text);
  const record = await store.insert({ text, kind, projectId, importance: 0.8 }, embedding);
  return record.id;
}

afterEach(async () => {
  while (openStores.length) {
    const store = openStores.pop();
    await store?.close().catch(() => undefined);
  }
  while (tempDirs.length) {
    const dir = tempDirs.pop();
    if (dir) await rm(dir, { recursive: true, force: true }).catch(() => undefined);
  }
});

describe("memory store integration", () => {
  it("persists memories across restarts and finds them", async () => {
    const dir = await tempDir();
    const projectId = "prj_alpha";

    const first = await openStore(dir, projectId);
    const texts = [
      "The storage adapter uses SQLite with a JSONL fallback.",
      "Run npm test before every commit in this repository.",
      "Embeddings are computed locally with bge-m3 and normalized.",
    ];
    for (const text of texts) {
      await save(first, projectId, text, "fact");
    }
    await first.close();
    openStores.splice(openStores.indexOf(first), 1);

    const reopened = await openStore(dir, projectId);
    const results = await reopened.search({
      projectId,
      query: "sqlite storage adapter",
      limit: 8,
      now: Date.now(),
      halfLifeDays: 30,
    });

    expect(results.length).toBeGreaterThan(0);
    const joined = results.map((r) => r.memory.text).join("\n");
    expect(joined).toContain("SQLite with a JSONL fallback");
  });

  it("keeps projects isolated", async () => {
    const dir = await tempDir();
    const storeA = await openStore(dir, "prj_a");
    const storeB = await openStore(dir, "prj_b");

    await save(storeA, "prj_a", "Project A uses the PostgreSQL connection string.", "fact");
    await save(storeB, "prj_b", "Project B uses a Redis cache.", "fact");

    const resultsB = await storeB.search({
      projectId: "prj_b",
      query: "PostgreSQL connection string",
      limit: 8,
      now: Date.now(),
      halfLifeDays: 30,
    });

    expect(resultsB.map((r) => r.memory.text).join("\n")).not.toContain("PostgreSQL");
    expect(await storeB.list({ projectId: "prj_a" })).toHaveLength(0);
  });

  it("forget hard-deletes a memory", async () => {
    const dir = await tempDir();
    const projectId = "prj_forget";
    const store = await openStore(dir, projectId);

    const id = await save(store, projectId, "Temporary fact that must be forgotten.", "fact");
    expect(await store.get(id)).not.toBeNull();

    const deleted = await store.forget({ id }, { confirm: true });
    expect(deleted.map((d) => d.id)).toContain(id);
    expect(await store.get(id)).toBeNull();

    const results = await store.search({
      projectId,
      query: "Temporary fact forgotten",
      limit: 8,
      now: Date.now(),
      halfLifeDays: 30,
    });
    expect(results).toHaveLength(0);
  });
});

/**
 * Unit tests for consolidateMemory in src/memory/consolidate.ts, against a
 * real (temporary) MemoryStore and the deterministic FakeEmbedder:
 *  - a new text is inserted;
 *  - a near-duplicate updates the existing row (same id);
 *  - an explicit conflict inserts the new row and archives the old one as
 *    superseded, and the archived vector disappears from listVectors.
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveConfig } from "../../src/config.js";
import { FakeEmbedder } from "../../src/embed/fake.js";
import { consolidateMemory } from "../../src/memory/consolidate.js";
import type { ConsolidateMemoryOptions } from "../../src/memory/consolidate.js";
import { createMemoryStore } from "../../src/memory/store.js";
import { rrfRanker } from "../../src/search/rank.js";
import { cosineSimilarity } from "../../src/search/vector.js";
import type { MemoryConfig, MemoryStore } from "../../src/types.js";

const PROJECT = "prj_consolidate";
const NOW = 1_700_000_000_000;
const embedder = new FakeEmbedder(64);

const tempDirs: string[] = [];
const openStores: MemoryStore[] = [];

async function tempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), "memory-consolidate-"));
  tempDirs.push(dir);
  return dir;
}

async function openStore(): Promise<MemoryStore> {
  const dir = await tempDir();
  const store = await createMemoryStore({
    dbPath: join(dir, "memory.db"),
    projectId: PROJECT,
    config: resolveConfig({ embeddingModel: "fake" }),
    embedder,
    ranker: rrfRanker,
  });
  openStores.push(store);
  return store;
}

function options(
  store: MemoryStore,
  config: MemoryConfig = resolveConfig({ embeddingModel: "fake" }),
): ConsolidateMemoryOptions {
  return { projectId: PROJECT, config, store, embedder, now: NOW };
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
});

describe("consolidateMemory", () => {
  it("inserts a new memory", async () => {
    const store = await openStore();
    const result = await consolidateMemory(options(store), {
      kind: "fact",
      text: "The project uses NodeNext ESM.",
      importance: 0.8,
    });

    expect(result.action).toBe("inserted");
    const stored = await store.get(result.record.id);
    expect(stored?.text).toBe("The project uses NodeNext ESM.");
    expect(stored?.importance).toBe(0.8);
    expect(stored?.createdAt).toBe(NOW);
    expect(stored?.archived).toBe(0);
  });

  it("updates the existing row for a near-duplicate", async () => {
    const store = await openStore();
    const first = await consolidateMemory(options(store), {
      kind: "fact",
      text: "Tests run with vitest.",
      importance: 0.5,
    });
    const again = await consolidateMemory(options(store), {
      kind: "fact",
      text: "Tests run with vitest.",
      importance: 0.9,
    });

    expect(again.action).toBe("updated");
    expect(again.record.id).toBe(first.record.id);
    expect(again.duplicateOf).toBe(first.record.id);
    expect(await store.list({ projectId: PROJECT })).toHaveLength(1);
  });

  it("uses dedupeThreshold to choose update or insert", async () => {
    const textA = "The memory store uses SQLite in production.";
    const textB = "The memory store uses SQLite for tests.";
    const similarity = cosineSimilarity(
      await embedder.embedOne(textA),
      await embedder.embedOne(textB),
    );

    // Threshold just below the similarity: the second text is a duplicate.
    const updateStore = await openStore();
    const belowThreshold = resolveConfig({
      embeddingModel: "fake",
      dedupeThreshold: Math.max(0, similarity - 0.01),
    });
    const first = await consolidateMemory(options(updateStore, belowThreshold), {
      kind: "fact",
      text: textA,
      importance: 0.5,
    });
    const updated = await consolidateMemory(options(updateStore, belowThreshold), {
      kind: "fact",
      text: textB,
      importance: 0.5,
    });
    expect(updated.action).toBe("updated");
    expect(updated.record.id).toBe(first.record.id);

    // Threshold just above the similarity: the second text is distinct.
    const insertStore = await openStore();
    const aboveThreshold = resolveConfig({
      embeddingModel: "fake",
      dedupeThreshold: Math.min(1, similarity + 0.01),
    });
    await consolidateMemory(options(insertStore, aboveThreshold), {
      kind: "fact",
      text: textA,
      importance: 0.5,
    });
    const inserted = await consolidateMemory(options(insertStore, aboveThreshold), {
      kind: "fact",
      text: textB,
      importance: 0.5,
    });
    expect(inserted.action).toBe("inserted");
    expect(await insertStore.list({ projectId: PROJECT })).toHaveLength(2);
  });

  it("supersedes a conflicting memory", async () => {
    const store = await openStore();
    const old = await consolidateMemory(options(store), {
      kind: "decision",
      text: "The database backend is SQLite.",
      importance: 0.7,
    });
    const next = await consolidateMemory(options(store), {
      kind: "decision",
      text: "Deploy releases every Friday afternoon.",
      importance: 0.7,
      conflictWith: old.record.id,
    });

    expect(next.action).toBe("superseded");
    expect(next.supersededId).toBe(old.record.id);

    const oldAfter = await store.get(old.record.id);
    expect(oldAfter?.archived).toBe(1);

    const newAfter = await store.get(next.record.id);
    expect(newAfter?.archived).toBe(0);
    expect(newAfter?.deletedAt).toBeNull();
  });

  it("drops a superseded memory from listVectors", async () => {
    const store = await openStore();
    const old = await consolidateMemory(options(store), {
      kind: "decision",
      text: "The database backend is SQLite.",
      importance: 0.7,
    });
    const next = await consolidateMemory(options(store), {
      kind: "decision",
      text: "Deploy releases every Friday afternoon.",
      importance: 0.7,
      conflictWith: old.record.id,
    });

    const vectors = await store.listVectors(embedder.model, PROJECT);
    const ids = vectors.map((row) => row.memoryId);
    expect(ids).not.toContain(old.record.id);
    expect(ids).toContain(next.record.id);
  });

  it("inserts when conflictWith points at a missing or archived memory", async () => {
    const store = await openStore();
    const missing = await consolidateMemory(options(store), {
      kind: "fact",
      text: "A fact with a stale conflict id.",
      importance: 0.5,
      conflictWith: "does-not-exist",
    });
    expect(missing.action).toBe("inserted");

    const old = await consolidateMemory(options(store), {
      kind: "decision",
      text: "The database backend is SQLite.",
      importance: 0.7,
    });
    await consolidateMemory(options(store), {
      kind: "decision",
      text: "Deploy releases every Friday afternoon.",
      importance: 0.7,
      conflictWith: old.record.id,
    });
    const againstArchived = await consolidateMemory(options(store), {
      kind: "fact",
      text: "Something else entirely.",
      importance: 0.5,
      conflictWith: old.record.id,
    });
    expect(againstArchived.action).toBe("inserted");
  });

  it("redacts secrets before storing", async () => {
    const store = await openStore();
    const result = await consolidateMemory(options(store), {
      kind: "fact",
      text: "The API key sk-abcdefgh12345678 is configured.",
      importance: 0.5,
    });

    expect(result.record.text).toContain("[REDACTED]");
    expect(result.record.text).not.toContain("sk-abcdefgh");
  });

  it("clamps importance", async () => {
    const store = await openStore();
    const high = await consolidateMemory(options(store), {
      kind: "fact",
      text: "High importance fact.",
      importance: 5,
    });
    const low = await consolidateMemory(options(store), {
      kind: "fact",
      text: "Low importance fact.",
      importance: -1,
    });

    expect(high.record.importance).toBe(1);
    expect(low.record.importance).toBe(0);
  });

  it("rejects empty text", async () => {
    const store = await openStore();
    await expect(
      consolidateMemory(options(store), {
        kind: "fact",
        text: "   ",
        importance: 0.5,
      }),
    ).rejects.toThrow();
  });
});

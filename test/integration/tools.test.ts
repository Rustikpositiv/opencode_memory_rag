/**
 * Integration tests for the memory_* tools (src/integration/tools.ts) through
 * the real plugin setup and a fake OpenCode V2 context:
 *  - all four tools are registered;
 *  - memory_save -> memory_search -> memory_forget round-trip;
 *  - garbage arguments never throw (fail-open).
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { setupMemoryPlugin } from "../../index.js";
import { FakeEmbedder } from "../../src/embed/fake.js";

type AnyFn = (...args: any[]) => any;

interface ToolDef {
  name: string;
  description?: string;
  input?: unknown;
  execute: AnyFn;
}

interface FakeHost {
  ctx: Record<string, unknown>;
  tools: Map<string, ToolDef>;
  hooks: Map<string, AnyFn>;
  entries: Array<Record<string, unknown>>;
}

function textOf(value: unknown): string {
  if (typeof value === "string") return value;
  if (value && typeof value === "object") {
    const content = (value as { content?: unknown }).content;
    if (typeof content === "string") return content;
  }
  return JSON.stringify(value);
}

function makeFakeCtx(
  options: Record<string, unknown>,
  dataDir: string,
): FakeHost {
  const tools = new Map<string, ToolDef>();
  const hooks = new Map<string, AnyFn>();
  const entries: Array<Record<string, unknown>> = [];
  const storage = new Map<string, unknown>();

  const ctx = {
    app: { version: "test" },
    location: {
      directory: dataDir,
      project: { id: "prj_tools", directory: dataDir, canonical: dataDir },
    },
    options,
    storage: {
      get: async (key: string) => storage.get(key),
      set: async (key: string, value: unknown) => void storage.set(key, value),
      remove: async (key: string) => void storage.delete(key),
      scan: async ({ prefix = "" }: { prefix?: string } = {}) => ({
        entries: [...storage.entries()]
          .filter(([key]) => key.startsWith(prefix))
          .map(([key, value]) => ({ key, value })),
      }),
    },
    tool: {
      transform: async (callback: (editor: unknown) => void) => {
        callback({
          add: (tool: ToolDef) => {
            tools.set(tool.name, tool);
          },
          list: () => [...tools.values()],
          get: (id: string) => tools.get(id),
          namespace: () => undefined,
          update: () => undefined,
          remove: () => undefined,
        });
        return { dispose: async () => undefined };
      },
    },
    session: {
      hook: async (name: string, handler: AnyFn) => {
        hooks.set(name, handler);
        return { dispose: async () => void hooks.delete(name) };
      },
      instructions: {
        entry: {
          put: async (entry: Record<string, unknown>) => {
            entries.push(entry);
          },
          list: async () => entries,
          remove: async () => undefined,
        },
      },
      context: async () => [],
    },
    experimental: {
      generate: {
        text: async () => ({ text: "[]" }),
      },
    },
    event: {
      subscribe: () => ({
        async *[Symbol.asyncIterator]() {
          return;
        },
      }),
    },
    permission: {
      assert: async () => undefined,
    },
  };

  return { ctx, tools, hooks, entries };
}

let dataDir: string;
let host: FakeHost;
let cleanup: AnyFn | undefined;

beforeEach(async () => {
  dataDir = await mkdtemp(join(tmpdir(), "memory-tools-"));
  host = makeFakeCtx(
    {
      dbDir: dataDir,
      embeddingModel: "fake",
      autoExtract: false,
      extractModel: null,
      enableGlobal: false,
      topK: 5,
      maxInjectTokens: 400,
    },
    dataDir,
  );
  cleanup = (await (setupMemoryPlugin as AnyFn)(host.ctx, {
    embedder: new FakeEmbedder(64),
  })) as AnyFn;
});

afterEach(async () => {
  if (cleanup) await cleanup().catch(() => undefined);
  cleanup = undefined;
  await rm(dataDir, { recursive: true, force: true }).catch(() => undefined);
});

describe("memory tools", () => {
  it("registers all four tools", () => {
    expect([...host.tools.keys()].sort()).toEqual([
      "memory_forget",
      "memory_save",
      "memory_search",
      "memory_stats",
    ]);
  });

  it("round-trips save -> search -> forget", async () => {
    const save = host.tools.get("memory_save");
    const search = host.tools.get("memory_search");
    const forget = host.tools.get("memory_forget");
    expect(save && search && forget).toBeTruthy();

    const saved = await save?.execute({
      text: "Run npm test before committing.",
      kind: "command",
      importance: 0.9,
    });
    expect(textOf(saved)).toContain("Saved");

    const found = await search?.execute({ query: "npm test", limit: 5 });
    expect(textOf(found)).toContain("Run npm test before committing.");

    const preview = await forget?.execute({ query: "npm test" });
    expect(textOf(preview).toLowerCase()).toContain("confirm");

    const deleted = await forget?.execute({ query: "npm test", confirm: true });
    expect(textOf(deleted)).toContain("Deleted");

    const after = await search?.execute({ query: "npm test" });
    expect(textOf(after)).toContain("No matching memories");
  });

  it("reports stats as JSON", async () => {
    const stats = host.tools.get("memory_stats");
    const output = textOf(await stats?.execute({}));

    expect(output).toContain("dbPath");
    expect(output).toContain("backend");
    expect(output).toContain("active");
  });

  it("is fail-open for garbage arguments", async () => {
    for (const name of [
      "memory_save",
      "memory_search",
      "memory_forget",
      "memory_stats",
    ]) {
      const tool = host.tools.get(name);
      expect(tool).toBeDefined();
      await expect(tool?.execute(undefined, undefined)).resolves.toBeDefined();
    }

    const save = host.tools.get("memory_save");
    await expect(
      save?.execute({ text: 42, kind: "not-a-kind" }),
    ).resolves.toBeDefined();
    await expect(
      save?.execute({ text: "Valid text.", kind: "not-a-kind" }),
    ).resolves.toBeDefined();

    const search = host.tools.get("memory_search");
    await expect(search?.execute({})).resolves.toBeDefined();

    const forget = host.tools.get("memory_forget");
    await expect(forget?.execute({})).resolves.toBeDefined();
  });
});

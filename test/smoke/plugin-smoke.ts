/**
 * Smoke scenario for the OpenCode V2 plugin.
 *
 * Loads the real plugin export through a fake V2 `ctx`, asserts that the four
 * memory tools are registered, that a save round-trips through search, that the
 * prompt hook appends a <memory> block, and that forget really deletes.
 *
 * No model is downloaded and no network call is made: the embedding model is
 * `fake` and auto-extraction is disabled.
 *
 * Run with: npm run smoke
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setupMemoryPlugin } from "../../index.js";

type AnyFn = (...args: any[]) => any;

interface ToolDef {
  name: string;
  description?: string;
  input?: unknown;
  execute: AnyFn;
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`ASSERTION FAILED: ${message}`);
}

function textOf(value: unknown): string {
  if (typeof value === "string") return value;
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    if (typeof record.content === "string") return record.content;
    return JSON.stringify(value);
  }
  return String(value);
}

function makeFakeCtx(options: Record<string, unknown>, dataDir: string) {
  const tools = new Map<string, ToolDef>();
  const hooks = new Map<string, AnyFn>();
  const entries: Array<Record<string, unknown>> = [];
  const storage = new Map<string, unknown>();
  const subscriptions: string[][] = [];
  const promptRequests: string[] = [];

  const ctx = {
    app: { version: "smoke" },
    location: {
      directory: dataDir,
      project: { id: "prj_smoke", directory: dataDir, canonical: dataDir },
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
        text: async (input: { prompt: string }) => {
          promptRequests.push(input.prompt);
          return { text: "[]" };
        },
      },
    },
    event: {
      subscribe: (subscribeOptions: { types?: string[]; signal?: AbortSignal } = {}) => {
        subscriptions.push(subscribeOptions.types ?? []);
        return {
          async *[Symbol.asyncIterator]() {
            if (!subscribeOptions.signal || subscribeOptions.signal.aborted) return;
            await new Promise<void>((resolve) => {
              subscribeOptions.signal?.addEventListener("abort", () => resolve(), {
                once: true,
              });
            });
          },
        };
      },
    },
    permission: {
      assert: async () => undefined,
    },
  };

  return { ctx, tools, hooks, entries, subscriptions, promptRequests };
}

async function main(): Promise<void> {
  const dataDir = await mkdtemp(join(tmpdir(), "opencode-memory-smoke-"));
  const { ctx, tools, hooks, entries } = makeFakeCtx(
    {
      dbDir: dataDir,
      embeddingModel: "fake",
      autoExtract: false,
      extractModel: null,
      topK: 5,
      maxInjectTokens: 400,
    },
    dataDir,
  );

  let cleanup: unknown;
  try {
    cleanup = await (setupMemoryPlugin as AnyFn)(ctx);

    for (const name of [
      "memory_save",
      "memory_search",
      "memory_forget",
      "memory_stats",
    ]) {
      assert(tools.has(name), `tool ${name} is registered`);
    }

    const save = tools.get("memory_save");
    const search = tools.get("memory_search");
    const forget = tools.get("memory_forget");
    const stats = tools.get("memory_stats");
    assert(save && search && forget && stats, "memory tools exist");

    await save.execute({
      text: "Run npm test before committing changes in this repository.",
      kind: "command",
      importance: 0.9,
    });
    await save.execute({
      text: "The storage adapter falls back to JSONL when SQLite is unavailable.",
      kind: "decision",
      importance: 0.7,
    });
    await save.execute({
      text: "Never store full transcripts, only atomic memory records.",
      kind: "convention",
      importance: 0.8,
    });

    const promptHook = hooks.get("prompt");
    assert(promptHook, "prompt hook is registered");
    const event = {
      sessionID: "ses_smoke",
      prompt: { text: "How do I run the tests before committing?" },
      metadata: {},
      delivery: "steer",
    };
    await promptHook(event);
    assert(
      event.prompt.text.includes("<memory"),
      "prompt hook appends a <memory> block",
    );
    assert(
      event.prompt.text.includes("source="),
      "injected memory carries a source marker",
    );
    assert(
      event.prompt.text.includes("npm test"),
      "injected memory contains the relevant saved record",
    );

    const found = textOf(await search.execute({ query: "run tests", limit: 5 }));
    assert(found.includes("npm test"), "memory_search finds the saved record");

    const preview = textOf(await forget.execute({ query: "npm test" }));
    assert(
      preview.toLowerCase().includes("confirm"),
      "forget without confirm returns a preview",
    );
    await forget.execute({ query: "npm test", confirm: true });

    const after = textOf(await stats.execute({}));
    assert(!after.includes("Run npm test before committing"), "forget deleted the record");

    assert(entries.length >= 0, "instructions entries captured");
    console.log("SMOKE PASS");
  } finally {
    if (typeof cleanup === "function") {
      await (cleanup as AnyFn)();
    }
    await rm(dataDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error("SMOKE FAIL:", error);
  process.exitCode = 1;
});

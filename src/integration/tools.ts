/**
 * memory_* tools registered through `ctx.tool.transform`.
 *
 * Every tool is fail-open: bad arguments and memory errors come back as tool
 * output, never as an exception that could break the session.
 */
import type { Plugin } from "@opencode/plugin";
import type { MemoryRuntime } from "../../index.js";
import { consolidateMemory } from "../memory/consolidate.js";
import { redactSecrets } from "../memory/extract.js";
import { MEMORY_KINDS, isMemoryKind } from "../types.js";
import type {
  ForgetFilter,
  MemoryKind,
  MemoryRecord,
  SearchResult,
} from "../types.js";

interface Registration {
  dispose(): Promise<void>;
}

const KIND_ENUM: readonly MemoryKind[] = [...MEMORY_KINDS];

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object"
    ? (value as Record<string, unknown>)
    : {};
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function formatDate(timestamp: number): string {
  try {
    return new Date(timestamp).toISOString().slice(0, 10);
  } catch {
    return "unknown";
  }
}

function recordDate(record: MemoryRecord): string {
  return formatDate(record.updatedAt || record.createdAt);
}

function clamp(value: unknown, min: number, max: number, fallback: number): number {
  const parsed =
    typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function formatResults(results: readonly SearchResult[]): string {
  return results
    .map((result) => {
      const memory = result.memory;
      const score = Number.isFinite(result.score)
        ? result.score.toFixed(3)
        : "0.000";
      return `- [${memory.kind}, ${recordDate(memory)}] (id: ${memory.id}, score: ${score}) ${memory.text}`;
    })
    .join("\n");
}

function formatRecords(records: readonly MemoryRecord[]): string {
  return records
    .map(
      (memory) =>
        `- [${memory.kind}, ${recordDate(memory)}] (id: ${memory.id}) ${memory.text}`,
    )
    .join("\n");
}

export async function registerMemoryTools(
  ctx: Plugin.Context,
  runtime: MemoryRuntime,
): Promise<Registration> {
  const { logger, config } = runtime;

  return ctx.tool.transform((editor) => {
    editor.add({
      name: "memory_search",
      description:
        "Search long-term project memory (and global preferences) for relevant facts, decisions, commands and conventions. Returns matching records with id, kind, date and score.",
      input: {
        type: "object",
        properties: {
          query: {
            type: "string",
            description: "What to search for, in natural language.",
          },
          kind: {
            type: "string",
            enum: KIND_ENUM,
            description: "Optional memory kind filter.",
          },
          limit: {
            type: "integer",
            minimum: 1,
            maximum: 50,
            description: "Maximum number of results.",
          },
        },
        required: ["query"],
        additionalProperties: false,
      },
      execute: async (input) => {
        try {
          const args = asRecord(input);
          const query =
            typeof args.query === "string" ? args.query.trim() : "";
          if (!query) {
            return { content: "memory_search: query is required." };
          }
          const kind = isMemoryKind(args.kind) ? args.kind : undefined;
          const limit = Math.floor(
            clamp(args.limit, 1, 50, config.topK),
          );
          const store = await runtime.getStore();
          const results = await store.search({
            projectId: runtime.projectId,
            query,
            ...(kind ? { kind } : {}),
            limit,
            maxTokens: config.maxInjectTokens,
            includeGlobal: config.enableGlobal,
            halfLifeDays: config.decayHalfLifeDays,
            now: Date.now(),
          });
          if (results.length === 0) {
            return { content: "No matching memories." };
          }
          return {
            content: `Found ${results.length} memories:\n${formatResults(results)}`,
          };
        } catch (error) {
          logger.error("memory_search failed", error);
          return { content: `memory_search error: ${errorMessage(error)}` };
        }
      },
    });

    editor.add({
      name: "memory_save",
      description:
        "Save one durable memory (fact, decision, preference, command, bugfix or convention). Secrets are redacted; near-duplicates are merged. Preferences are also copied to global memory when enabled.",
      input: {
        type: "object",
        properties: {
          text: {
            type: "string",
            description: "One atomic, durable statement to remember.",
          },
          kind: {
            type: "string",
            enum: KIND_ENUM,
            description: "Kind of memory.",
          },
          importance: {
            type: "number",
            minimum: 0,
            maximum: 1,
            description: "Optional importance in [0, 1].",
          },
        },
        required: ["text", "kind"],
        additionalProperties: false,
      },
      execute: async (input) => {
        try {
          const args = asRecord(input);
          const rawText =
            typeof args.text === "string" ? args.text.trim() : "";
          if (!rawText) {
            return { content: "memory_save: text is required." };
          }
          if (!isMemoryKind(args.kind)) {
            return {
              content: `memory_save: kind must be one of ${KIND_ENUM.join(", ")}.`,
            };
          }
          const kind = args.kind;
          const importance = clamp(args.importance, 0, 1, 0.5);
          const text = redactSecrets(rawText).trim();
          if (!text) {
            return { content: "memory_save: text is empty after redaction." };
          }

          const store = await runtime.getStore();
          const embedder = await runtime.getEmbedder();
          const now = Date.now();
          const result = await consolidateMemory(
            {
              projectId: runtime.projectId,
              config,
              store,
              embedder,
              now,
            },
            { kind, text, importance },
          );

          let content = `Saved ${kind} memory: ${result.action} (id: ${result.record.id}).`;
          if (result.duplicateOf) {
            content += ` Merged into duplicate ${result.duplicateOf}.`;
          }
          if (result.supersededId) {
            content += ` Superseded ${result.supersededId}.`;
          }

          if (kind === "preference" && config.enableGlobal) {
            try {
              const globalStore = await runtime.getGlobalStore();
              if (globalStore) {
                const globalResult = await consolidateMemory(
                  {
                    projectId: "global",
                    config,
                    store: globalStore,
                    embedder,
                    now,
                    scope: "global",
                  },
                  { kind, text, importance },
                );
                content += ` Global copy: ${globalResult.action} (id: ${globalResult.record.id}).`;
              }
            } catch (error) {
              logger.warn("failed to copy preference to global memory", error);
            }
          }

          return { content };
        } catch (error) {
          logger.error("memory_save failed", error);
          return { content: `memory_save error: ${errorMessage(error)}` };
        }
      },
    });

    editor.add({
      name: "memory_forget",
      description:
        "Preview or delete memories by id or query. Without confirm it only previews up to 5 matches; pass confirm: true to hard-delete.",
      input: {
        type: "object",
        properties: {
          id: {
            type: "string",
            description: "Exact memory id to forget.",
          },
          query: {
            type: "string",
            description: "Search text; matches are forgotten.",
          },
          confirm: {
            type: "boolean",
            description:
              "Actually delete. Without it the tool only previews matches.",
          },
        },
        additionalProperties: false,
      },
      execute: async (input, context) => {
        try {
          const args = asRecord(input);
          const id =
            typeof args.id === "string" && args.id.trim()
              ? args.id.trim()
              : undefined;
          const query =
            typeof args.query === "string" && args.query.trim()
              ? args.query.trim()
              : undefined;
          if (!id && !query) {
            return {
              content:
                "memory_forget: provide id or query (and confirm: true to delete).",
            };
          }
          const confirm = args.confirm === true || args.confirm === "true";
          const store = await runtime.getStore();
          const filter: ForgetFilter = {
            projectId: runtime.projectId,
            ...(id ? { id } : {}),
            ...(query ? { query } : {}),
          };

          if (!confirm) {
            const preview: MemoryRecord[] = [];
            if (id) {
              const record = await store.get(id);
              if (
                record &&
                record.deletedAt === null &&
                record.projectId === runtime.projectId
              ) {
                preview.push(record);
              }
            } else if (query) {
              const results = await store.search({
                projectId: runtime.projectId,
                query,
                limit: 5,
                now: Date.now(),
                halfLifeDays: config.decayHalfLifeDays,
              });
              preview.push(...results.slice(0, 5).map((result) => result.memory));
            }
            if (preview.length === 0) {
              return { content: "No matching memories." };
            }
            return {
              content: `Preview (${preview.length}):\n${formatRecords(preview)}\nCall again with confirm: true to delete.`,
            };
          }

          const sessionID = context?.sessionID;
          if (typeof ctx.permission?.assert === "function" && sessionID) {
            try {
              await ctx.permission.assert({
                sessionID,
                action: "memory_forget",
                resources: [id ?? query ?? "memory"],
              });
            } catch (error) {
              logger.error("memory_forget was not permitted", error);
              return {
                content: `memory_forget was not executed: ${errorMessage(error)}`,
              };
            }
          }

          const removed = await store.forget(filter, {
            confirm: true,
            limit: id ? 1 : 5,
            now: Date.now(),
          });
          if (removed.length === 0) {
            return { content: "No matching memories." };
          }
          return {
            content: `Deleted ${removed.length}:\n${formatRecords(removed)}`,
          };
        } catch (error) {
          logger.error("memory_forget failed", error);
          return { content: `memory_forget error: ${errorMessage(error)}` };
        }
      },
    });

    editor.add({
      name: "memory_stats",
      description:
        "Show statistics for the project memory database (and the global preferences database when enabled).",
      input: {
        type: "object",
        properties: {},
        additionalProperties: false,
      },
      execute: async () => {
        try {
          const store = await runtime.getStore();
          const project = await store.stats();
          let global: unknown = null;
          if (config.enableGlobal) {
            try {
              const globalStore = await runtime.getGlobalStore();
              if (globalStore) global = await globalStore.stats();
            } catch (error) {
              logger.warn("global memory stats unavailable", error);
            }
          }
          return {
            content: JSON.stringify({ project, global }, null, 2),
          };
        } catch (error) {
          logger.error("memory_stats failed", error);
          return { content: `memory_stats error: ${errorMessage(error)}` };
        }
      },
    });
  });
}

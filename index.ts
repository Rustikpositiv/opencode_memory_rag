/**
 * opencode-memory-rag: persistent project-scoped memory for OpenCode V2.
 *
 * The plugin is a thin composition root: it resolves configuration, keeps the
 * per-project store, embedder and the optional global store lazy, and delegates
 * the actual work to src/integration/{tools,hooks}.ts and src/memory/*.
 *
 * Everything here is fail-open: a broken memory subsystem logs and never
 * blocks the session.
 */
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { Plugin } from "@opencode/plugin";
import {
  globalDbPath,
  projectDbPath,
  projectLocalDbPath,
  resolveConfig,
  resolveDataDir,
} from "./src/config.js";
import { registerMemoryHooks } from "./src/integration/hooks.js";
import { registerMemoryTools } from "./src/integration/tools.js";
import { getEmbedder } from "./src/embed/service.js";
import { createMemoryStore } from "./src/memory/store.js";
import { rrfRanker } from "./src/search/rank.js";
import type {
  Embedder,
  Logger,
  MemoryConfig,
  MemoryStore,
  MemoryStoreFactory,
} from "./src/types.js";

/** Generate text through the host's configured model. */
export type GenerateText = (input: {
  model: { id: string; providerID: string; variant?: string };
  prompt: string;
}) => Promise<{ text: string }>;

/**
 * Everything the integration layer needs. Deliberately free of OpenCode
 * specifics so tools/hooks can be exercised with a fake context.
 */
export interface MemoryRuntime {
  readonly config: MemoryConfig;
  readonly logger: Logger;
  readonly projectId: string;
  readonly dataDir: string;
  readonly generateText: GenerateText;
  getStore(): Promise<MemoryStore>;
  getEmbedder(): Promise<Embedder>;
  getGlobalStore(): Promise<MemoryStore | null>;
}

/** Test/harness hooks: real modules are used unless something is injected. */
export interface MemorySetupOverrides {
  embedder?: Embedder;
  createStore?: MemoryStoreFactory;
  createGlobalStore?: MemoryStoreFactory;
  generateText?: GenerateText;
}

const LOG_PREFIX = "opencode-memory-rag";

export function createLogger(prefix: string = LOG_PREFIX): Logger {
  const write = (
    level: "debug" | "info" | "warn" | "error",
    message: string,
    meta?: unknown,
  ): void => {
    const line = `[${prefix}] ${message}`;
    if (meta === undefined) console[level](line);
    else console[level](line, meta);
  };
  return {
    debug: (message, meta) => write("debug", message, meta),
    info: (message, meta) => write("info", message, meta),
    warn: (message, meta) => write("warn", message, meta),
    error: (message, meta) => write("error", message, meta),
  };
}

/**
 * Project-local databases must never be committed. A nested .gitignore keeps
 * them out even when the project tracks `.opencode/` config.
 */
function ensureProjectMemoryIgnore(dbPath: string): void {
  try {
    const dir = dirname(dbPath);
    mkdirSync(dir, { recursive: true });
    const ignorePath = join(dir, ".gitignore");
    if (!existsSync(ignorePath)) {
      writeFileSync(ignorePath, "*\n!.gitignore\n", "utf8");
    }
  } catch {
    // Best effort: a missing .gitignore must not break memory.
  }
}

/**
 * Wire the plugin into a host context. Returns a cleanup function that
 * disposes hook registrations and closes the stores.
 */
export async function setupMemoryPlugin(
  ctx: Plugin.Context,
  overrides: MemorySetupOverrides = {},
): Promise<Plugin.Cleanup> {
  const logger = createLogger();

  let config: MemoryConfig;
  try {
    config = resolveConfig(ctx.options);
  } catch (error) {
    logger.error("failed to resolve config, using defaults", error);
    config = resolveConfig(null);
  }

  let dataDir: string;
  try {
    dataDir = resolveDataDir(config.dbDir);
  } catch (error) {
    logger.error("failed to resolve the memory data directory", error);
    try {
      dataDir = resolveDataDir(null);
    } catch {
      dataDir = process.cwd();
    }
  }
  const projectId = ctx.location?.project?.id ?? "unknown";
  const projectRoot =
    ctx.location?.project?.canonical ??
    ctx.location?.directory ??
    process.cwd();
  const projectDbFile =
    config.storageMode === "project"
      ? projectLocalDbPath(projectRoot, projectId)
      : projectDbPath(dataDir, projectId);
  const generateText: GenerateText =
    overrides.generateText ??
    ((input) => ctx.experimental.generate.text(input));

  // --- lazy embedder -------------------------------------------------------
  let embedderPromise: Promise<Embedder> | null = null;
  const getEmbedderLazy = (): Promise<Embedder> => {
    if (!embedderPromise) {
      const pending = overrides.embedder
        ? Promise.resolve(overrides.embedder)
        : getEmbedder(config);
      embedderPromise = pending.catch((error: unknown) => {
        embedderPromise = null;
        throw error;
      });
    }
    return embedderPromise;
  };

  // --- lazy project store --------------------------------------------------
  const storeFactory: MemoryStoreFactory =
    overrides.createStore ?? createMemoryStore;
  let storePromise: Promise<MemoryStore> | null = null;
  const getStore = (): Promise<MemoryStore> => {
    if (!storePromise) {
      const pending = (async () => {
        if (config.storageMode === "project") {
          ensureProjectMemoryIgnore(projectDbFile);
        }
        let embedder: Embedder | null = null;
        try {
          embedder = await getEmbedderLazy();
        } catch (error) {
          logger.warn(
            "embedder unavailable, memory search degrades to keyword search",
            error,
          );
        }
        const store = await storeFactory({
          dbPath: projectDbFile,
          projectId,
          config,
          embedder,
          ranker: rrfRanker,
          logger,
        });
        await store.init();
        return store;
      })();
      storePromise = pending.catch((error: unknown) => {
        storePromise = null;
        throw error;
      });
    }
    return storePromise;
  };

  // --- lazy global store (preferences only) --------------------------------
  const globalStoreFactory: MemoryStoreFactory =
    overrides.createGlobalStore ?? createMemoryStore;
  let globalStorePromise: Promise<MemoryStore | null> | null = null;
  const getGlobalStore = (): Promise<MemoryStore | null> => {
    if (!config.enableGlobal) return Promise.resolve(null);
    if (!globalStorePromise) {
      const pending = (async (): Promise<MemoryStore | null> => {
        try {
          const store = await globalStoreFactory({
            dbPath: globalDbPath(dataDir),
            projectId: "global",
            config,
            embedder: null,
            ranker: rrfRanker,
            logger,
          });
          await store.init();
          return store;
        } catch (error) {
          logger.warn("global memory store unavailable", error);
          return null;
        }
      })();
      globalStorePromise = pending.then((store) => {
        if (store === null) globalStorePromise = null;
        return store;
      });
    }
    return globalStorePromise;
  };

  const runtime: MemoryRuntime = {
    config,
    logger,
    projectId,
    dataDir,
    generateText,
    getStore,
    getEmbedder: getEmbedderLazy,
    getGlobalStore,
  };

  const disposers: Array<() => Promise<void> | void> = [];

  try {
    const registration = await registerMemoryTools(ctx, runtime);
    disposers.push(() => registration.dispose());
  } catch (error) {
    logger.error("failed to register memory tools", error);
  }

  try {
    const registration = await registerMemoryHooks(ctx, runtime);
    disposers.push(() => registration.dispose());
  } catch (error) {
    logger.error("failed to register memory hooks", error);
  }

  return async () => {
    for (const dispose of [...disposers].reverse()) {
      try {
        await dispose();
      } catch (error) {
        logger.warn("failed to dispose memory integration", error);
      }
    }
    const closers: Array<Promise<unknown>> = [];
    if (storePromise) {
      closers.push(
        storePromise.then((store) => store.close()).catch(() => undefined),
      );
    }
    if (globalStorePromise) {
      closers.push(
        globalStorePromise
          .then((store) => store?.close())
          .catch(() => undefined),
      );
    }
    await Promise.all(closers);
  };
}

/** Plugin entry point: same wiring, cleanup returned to the host. */
export async function setup(ctx: Plugin.Context): Promise<Plugin.Cleanup> {
  return setupMemoryPlugin(ctx);
}

const plugin = Plugin.define({ id: "opencode-memory-rag", setup });

export default plugin;

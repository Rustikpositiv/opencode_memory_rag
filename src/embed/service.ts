/**
 * Process-wide embedder cache.
 *
 * One lazy Embedder per `${model}|${dtype}` is shared by every project in the
 * process, so the (large) model is loaded at most once per configuration.
 * Loading itself happens on the first embed() call inside the embedder; this
 * module only caches the instances.
 */
import type { Embedder, MemoryConfig } from "../types.js";
import { FakeEmbedder } from "./fake.js";
import { TransformersEmbedder } from "./transformers.js";

const embedders = new Map<string, Promise<Embedder>>();

function cacheKey(config: MemoryConfig): string {
  return `${config.embeddingModel}|${config.embeddingDtype}`;
}

async function createEmbedder(config: MemoryConfig): Promise<Embedder> {
  try {
    return new TransformersEmbedder(config);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(
      `Failed to create embedder for model "${config.embeddingModel}": ${detail}`,
      { cause: error },
    );
  }
}

/**
 * Return the shared embedder for this configuration. The "fake" model is not
 * cached: tests get a fresh deterministic instance every time.
 */
export async function getEmbedder(config: MemoryConfig): Promise<Embedder> {
  if (config.embeddingModel === "fake") return new FakeEmbedder();

  const key = cacheKey(config);
  const cached = embedders.get(key);
  if (cached) return cached;

  const pending = createEmbedder(config);
  embedders.set(key, pending);
  try {
    return await pending;
  } catch (error) {
    if (embedders.get(key) === pending) embedders.delete(key);
    throw error;
  }
}

/** Dispose every cached embedder and empty the cache. */
export async function resetEmbedderCache(): Promise<void> {
  const pending = [...embedders.values()];
  embedders.clear();

  const settled = await Promise.allSettled(pending);
  await Promise.all(
    settled.map(async (result) => {
      if (result.status !== "fulfilled") return;
      try {
        await result.value.dispose();
      } catch {
        // Disposal is best effort and must not break the reset.
      }
    }),
  );
}

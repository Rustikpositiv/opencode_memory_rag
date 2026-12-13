/**
 * Consolidate one extracted memory into a store.
 *
 * Order matters and matches the architecture:
 *  1. near-duplicate (cosine >= dedupeThreshold) -> update the existing row;
 *  2. explicit conflict with an active memory      -> insert + archive old;
 *  3. otherwise                                    -> insert.
 */
import { cosineSimilarity } from "../search/vector.js";
import { redactSecrets } from "./extract.js";
import type {
  ConsolidateOptions,
  ConsolidateResult,
  ExtractedMemory,
  MemoryScope,
  SaveMemoryInput,
} from "../types.js";

/** ConsolidateOptions plus the scope of the target store (global copies). */
export interface ConsolidateMemoryOptions extends ConsolidateOptions {
  scope?: MemoryScope;
}

const NEW_MEMORY_CONFIDENCE = 0.8;

export async function consolidateMemory(
  options: ConsolidateMemoryOptions,
  extracted: ExtractedMemory,
): Promise<ConsolidateResult> {
  const now = options.now ?? Date.now();
  const text = redactSecrets(extracted.text).trim();
  if (!text) throw new Error("consolidateMemory: empty memory text");

  const scope: MemoryScope = options.scope ?? "project";
  const embedding = await options.embedder.embedOne(text);
  const vectors = await options.store.listVectors(
    options.embedder.model,
    options.projectId,
  );

  let bestId: string | null = null;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (const row of vectors) {
    const score = cosineSimilarity(embedding, row.embedding);
    if (score > bestScore) {
      bestScore = score;
      bestId = row.memoryId;
    }
  }

  if (bestId !== null && bestScore >= options.config.dedupeThreshold) {
    const existing = await options.store.get(bestId);
    const updated = await options.store.update(bestId, {
      text,
      confidence: Math.max(existing?.confidence ?? 0, NEW_MEMORY_CONFIDENCE),
      updatedAt: now,
    });
    if (updated) {
      return { action: "updated", record: updated, duplicateOf: bestId };
    }
    // The row vanished between listing and update: fall through to insert.
  }

  const conflictId =
    typeof extracted.conflictWith === "string" && extracted.conflictWith
      ? extracted.conflictWith
      : null;
  if (conflictId) {
    const previous = await options.store.get(conflictId);
    if (previous && previous.archived === 0 && previous.deletedAt === null) {
      const inserted = await options.store.insert(
        buildInput(text, extracted, options, scope, now),
        embedding,
      );
      await options.store.archive(previous.id, "superseded", inserted.id);
      return {
        action: "superseded",
        record: inserted,
        supersededId: previous.id,
      };
    }
  }

  const record = await options.store.insert(
    buildInput(text, extracted, options, scope, now),
    embedding,
  );
  return { action: "inserted", record };
}

function buildInput(
  text: string,
  extracted: ExtractedMemory,
  options: ConsolidateMemoryOptions,
  scope: MemoryScope,
  now: number,
): SaveMemoryInput {
  const importance = Number.isFinite(extracted.importance)
    ? Math.min(1, Math.max(0, extracted.importance))
    : 0.5;
  return {
    text,
    kind: extracted.kind,
    importance,
    confidence: NEW_MEMORY_CONFIDENCE,
    scope,
    projectId: options.projectId,
    now,
  };
}

/**
 * Factory for {@link MemoryRecord} values used by unit tests.
 *
 * Every field has a deterministic default; tests override only what they care
 * about so a change in one field never leaks into another assertion.
 */
import type { MemoryRecord } from "../../src/types.js";

export function makeMemory(
  overrides: Partial<MemoryRecord> = {},
): MemoryRecord {
  return {
    id: "mem_default",
    scope: "project",
    projectId: "prj_test",
    kind: "fact",
    text: "The project uses TypeScript.",
    sourceSession: null,
    sourceMessage: null,
    createdAt: 1_000_000,
    updatedAt: 1_000_000,
    importance: 0.5,
    confidence: 0.5,
    lastUsedAt: null,
    useCount: 0,
    archived: 0,
    deletedAt: null,
    ...overrides,
  };
}

/**
 * Reciprocal Rank Fusion, scoring multipliers and token-budget packing.
 *
 * Pure functions: no I/O, no clock access (callers pass `now`), no throws.
 * Entries are deduplicated by `memory.id`, so a record found by both the
 * vector and the FTS branch gets both RRF contributions summed.
 */

import type {
  MemoryRecord,
  RankBreakdown,
  RankCandidate,
  RankOptions,
  Ranker,
  SearchResult,
} from "../types.js";

const DEFAULT_RRF_K = 60;
const DEFAULT_HALF_LIFE_DAYS = 30;
const MILLISECONDS_PER_DAY = 86_400_000;
/** Token estimate used for the context budget: roughly 4 chars per token. */
const CHARS_PER_TOKEN = 4;

interface FusedCandidate {
  memory: MemoryRecord;
  /** Best (lowest) 1-based rank seen for this record in the vector list. */
  vectorRank: number | null;
  /** Best (lowest) 1-based rank seen for this record in the FTS list. */
  ftsRank: number | null;
}

function safeNumber(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

/** Ranks are 1-based; anything else means "not ranked in this list". */
function validRank(rank: unknown): number | null {
  return typeof rank === "number" && Number.isFinite(rank) && rank > 0
    ? rank
    : null;
}

function mergeRank(current: number | null, next: number | null): number | null {
  if (next === null) return current;
  if (current === null) return next;
  return Math.min(current, next);
}

function rrfContribution(k: number, rank: number | null): number {
  if (rank === null) return 0;
  const denominator = k + rank;
  return denominator > 0 && Number.isFinite(denominator) ? 1 / denominator : 0;
}

/** Most recent lifecycle timestamp, in epoch milliseconds, if usable. */
function memoryTimestamp(memory: MemoryRecord): number | null {
  const candidates = [memory.lastUsedAt, memory.updatedAt, memory.createdAt];
  for (const value of candidates) {
    if (typeof value === "number" && Number.isFinite(value) && value > 0) {
      return value;
    }
  }
  return null;
}

function recencyFactor(
  memory: MemoryRecord,
  now: number,
  halfLifeDays: number,
): number {
  const timestamp = memoryTimestamp(memory);
  if (timestamp === null) return 1;
  const ageDays = Math.max(0, (now - timestamp) / MILLISECONDS_PER_DAY);
  if (!(halfLifeDays > 0) || !Number.isFinite(halfLifeDays)) return 1;
  const recency = Math.exp((-Math.LN2 * ageDays) / halfLifeDays);
  return Number.isFinite(recency) ? recency : 0;
}

function importanceFactor(memory: MemoryRecord): number {
  const importance = Math.max(0, safeNumber(memory.importance, 0));
  return 1 + 0.3 * importance;
}

function useFactor(memory: MemoryRecord): number {
  const useCount = Math.max(0, safeNumber(memory.useCount, 0));
  return 1 + 0.05 * Math.log1p(useCount);
}

function textOf(memory: MemoryRecord): string {
  return typeof memory.text === "string" ? memory.text : "";
}

function estimatedTokens(memory: MemoryRecord): number {
  return Math.ceil(textOf(memory).length / CHARS_PER_TOKEN);
}

/**
 * Fuse, score, sort and pack candidates into at most `options.limit` results
 * (and at most `options.maxTokens` estimated tokens when that is set).
 */
export function rankCandidates(
  candidates: RankCandidate[],
  options: RankOptions,
): SearchResult[] {
  try {
    if (!Array.isArray(candidates) || candidates.length === 0) return [];
    const opts: Partial<RankOptions> =
      options && typeof options === "object" ? options : {};

    const rrfK = safeNumber(opts.rrfK, DEFAULT_RRF_K);
    const now = safeNumber(opts.now, Date.now());
    const halfLifeDays = safeNumber(
      opts.halfLifeDays,
      DEFAULT_HALF_LIFE_DAYS,
    );

    // 1. Deduplicate by memory id, keeping the best rank per list.
    const fused = new Map<string, FusedCandidate>();
    candidates.forEach((candidate, index) => {
      if (!candidate || !candidate.memory) return;
      const memory = candidate.memory;
      const id =
        typeof memory.id === "string" && memory.id
          ? memory.id
          : `\u0000anonymous:${index}`;
      const entry: FusedCandidate = fused.get(id) ?? {
        memory,
        vectorRank: null,
        ftsRank: null,
      };
      entry.vectorRank = mergeRank(
        entry.vectorRank,
        validRank(candidate.vectorRank),
      );
      entry.ftsRank = mergeRank(entry.ftsRank, validRank(candidate.ftsRank));
      fused.set(id, entry);
    });

    // 2. RRF score times the memory quality multipliers.
    const results: SearchResult[] = [];
    for (const entry of fused.values()) {
      const rrf =
        rrfContribution(rrfK, entry.vectorRank) +
        rrfContribution(rrfK, entry.ftsRank);
      const importanceMultiplier = importanceFactor(entry.memory);
      const recency = recencyFactor(entry.memory, now, halfLifeDays);
      const useBonus = useFactor(entry.memory);

      const rawScore = rrf * importanceMultiplier * recency * useBonus;
      const score = Number.isFinite(rawScore) ? rawScore : 0;

      const breakdown: RankBreakdown = {
        rrf,
        importanceMultiplier,
        recency,
        useBonus,
        vectorRank: entry.vectorRank,
        ftsRank: entry.ftsRank,
      };
      results.push({
        memory: entry.memory,
        score,
        vectorRank: entry.vectorRank,
        ftsRank: entry.ftsRank,
        breakdown,
      });
    }

    // 3. Sort: score desc, importance desc, updatedAt desc.
    results.sort((left, right) => {
      if (right.score !== left.score) return right.score - left.score;
      const importanceDelta =
        safeNumber(right.memory.importance, 0) -
        safeNumber(left.memory.importance, 0);
      if (importanceDelta !== 0) return importanceDelta;
      return (
        safeNumber(right.memory.updatedAt, 0) -
        safeNumber(left.memory.updatedAt, 0)
      );
    });

    // 4. Pack into the count and token budgets.
    const rawLimit = safeNumber(opts.limit, Number.NaN);
    const limit = Number.isFinite(rawLimit)
      ? Math.max(0, Math.floor(rawLimit))
      : results.length;
    if (limit === 0) return [];

    const rawBudget = opts.maxTokens;
    const budget =
      typeof rawBudget === "number" &&
      Number.isFinite(rawBudget) &&
      rawBudget >= 0
        ? Math.floor(rawBudget)
        : null;
    if (budget === 0) return [];

    const packed: SearchResult[] = [];
    let usedTokens = 0;
    for (const result of results) {
      if (packed.length >= limit) break;
      if (budget !== null) {
        const cost = estimatedTokens(result.memory);
        if (usedTokens + cost > budget) continue; // a shorter later entry may still fit
        usedTokens += cost;
      }
      packed.push(result);
    }

    // Guarantee at least one result when the budget is positive but every
    // entry is larger than it.
    if (packed.length === 0 && budget !== null && budget > 0) {
      const first = results[0];
      if (first) packed.push(first);
    }

    return packed;
  } catch {
    return [];
  }
}

/** {@link Ranker} implementation backed by {@link rankCandidates}. */
export const rrfRanker: Ranker = {
  rank: rankCandidates,
};

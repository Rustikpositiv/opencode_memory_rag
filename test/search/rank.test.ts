/**
 * Unit tests for src/search/rank.ts: RRF fusion (including the summed
 * contribution for a record found by both branches), the importance/recency/
 * use_count multipliers, ordering, the result limit and the token budget.
 */
import { describe, expect, it } from "vitest";
import { rankCandidates } from "../../src/search/rank.js";
import type { MemoryRecord, RankOptions } from "../../src/types.js";
import { makeMemory } from "../helpers/records.js";

const NOW = 1_700_000_000_000;
const DAY = 86_400_000;

const options: RankOptions = { now: NOW, halfLifeDays: 30, limit: 10 };

/** A memory whose timestamps are "now" unless the test overrides them. */
function mem(overrides: Partial<MemoryRecord> = {}): MemoryRecord {
  return makeMemory({ createdAt: NOW, updatedAt: NOW, ...overrides });
}

describe("rankCandidates", () => {
  it("returns an empty list for no candidates", () => {
    expect(rankCandidates([], options)).toEqual([]);
  });

  it("orders by RRF score", () => {
    const first = mem({ id: "first" });
    const second = mem({ id: "second" });
    const results = rankCandidates(
      [
        { memory: second, vectorRank: 2 },
        { memory: first, vectorRank: 1 },
      ],
      options,
    );

    expect(results.map((result) => result.memory.id)).toEqual([
      "first",
      "second",
    ]);
    // importance 0.5 -> multiplier 1.15; fresh timestamps -> recency 1.
    expect(results[0]?.score).toBeCloseTo((1 / 61) * 1.15, 12);
    expect(results[1]?.score).toBeCloseTo((1 / 62) * 1.15, 12);
  });

  it("sums the vector and FTS contributions for the same record", () => {
    const memory = mem({ id: "both" });
    const results = rankCandidates(
      [
        { memory, vectorRank: 1 },
        { memory, ftsRank: 1 },
      ],
      options,
    );

    expect(results).toHaveLength(1);
    const result = results[0];
    expect(result?.breakdown?.rrf).toBeCloseTo(2 / 61, 12);
    expect(result?.vectorRank).toBe(1);
    expect(result?.ftsRank).toBe(1);
  });

  it("keeps the best rank when a record appears twice in one list", () => {
    const memory = mem({ id: "dup" });
    const results = rankCandidates(
      [
        { memory, vectorRank: 3 },
        { memory, vectorRank: 1 },
      ],
      options,
    );

    expect(results).toHaveLength(1);
    expect(results[0]?.vectorRank).toBe(1);
    expect(results[0]?.breakdown?.rrf).toBeCloseTo(1 / 61, 12);
  });

  it("multiplies the score by importance", () => {
    const high = mem({ id: "high", importance: 1 });
    const low = mem({ id: "low", importance: 0 });
    const results = rankCandidates(
      [
        { memory: low, vectorRank: 1 },
        { memory: high, vectorRank: 1 },
      ],
      options,
    );

    expect(results.map((result) => result.memory.id)).toEqual(["high", "low"]);
    expect(results[0]?.breakdown?.importanceMultiplier).toBeCloseTo(1.3, 10);
    expect(results[1]?.breakdown?.importanceMultiplier).toBeCloseTo(1, 10);
  });

  it("applies the recency half-life", () => {
    const old = mem({ id: "old", updatedAt: NOW - 30 * DAY });
    const atThirtyDays = rankCandidates([{ memory: old, vectorRank: 1 }], {
      ...options,
      halfLifeDays: 30,
    });
    expect(atThirtyDays[0]?.breakdown?.recency).toBeCloseTo(0.5, 10);

    const atSixtyDays = rankCandidates([{ memory: old, vectorRank: 1 }], {
      ...options,
      halfLifeDays: 60,
    });
    expect(atSixtyDays[0]?.breakdown?.recency).toBeCloseTo(Math.SQRT1_2, 10);
  });

  it("prefers a fresh record over an old one with the same rank", () => {
    const old = mem({ id: "old", updatedAt: NOW - 30 * DAY });
    const fresh = mem({ id: "fresh", updatedAt: NOW });
    const results = rankCandidates(
      [
        { memory: old, vectorRank: 1 },
        { memory: fresh, vectorRank: 1 },
      ],
      options,
    );

    expect(results.map((result) => result.memory.id)).toEqual([
      "fresh",
      "old",
    ]);
  });

  it("adds a use_count bonus", () => {
    const used = mem({ id: "used", useCount: 9 });
    const results = rankCandidates([{ memory: used, vectorRank: 1 }], options);

    expect(results[0]?.breakdown?.useBonus).toBeCloseTo(
      1 + 0.05 * Math.log1p(9),
      10,
    );
  });

  it("honours the result limit", () => {
    const candidates = ["a", "b", "c"].map((id, index) => ({
      memory: mem({ id }),
      vectorRank: index + 1,
    }));

    expect(rankCandidates(candidates, { ...options, limit: 2 })).toHaveLength(2);
    expect(rankCandidates(candidates, { ...options, limit: 0 })).toEqual([]);
  });

  it("skips entries that do not fit the token budget and keeps shorter ones", () => {
    const long = mem({ id: "long", text: "x".repeat(100) }); // 25 tokens
    const huge = mem({ id: "huge", text: "y".repeat(200) }); // 50 tokens
    const short = mem({ id: "short", text: "z".repeat(8) }); // 2 tokens

    const results = rankCandidates(
      [
        { memory: long, vectorRank: 1 },
        { memory: huge, vectorRank: 2 },
        { memory: short, vectorRank: 3 },
      ],
      { ...options, limit: 10, maxTokens: 30 },
    );

    expect(results.map((result) => result.memory.id)).toEqual([
      "long",
      "short",
    ]);
  });

  it("returns nothing when the token budget is zero", () => {
    const memory = mem({ id: "any" });
    expect(
      rankCandidates([{ memory, vectorRank: 1 }], { ...options, maxTokens: 0 }),
    ).toEqual([]);
  });

  it("guarantees one result when every entry exceeds a positive budget", () => {
    const memory = mem({ id: "big", text: "x".repeat(400) });
    const results = rankCandidates([{ memory, vectorRank: 1 }], {
      ...options,
      maxTokens: 5,
    });

    expect(results).toHaveLength(1);
    expect(results[0]?.memory.id).toBe("big");
  });

  it("exposes the full breakdown", () => {
    const memory = mem({ id: "one", importance: 0.5, useCount: 4 });
    const results = rankCandidates(
      [{ memory, vectorRank: 1, ftsRank: 2 }],
      options,
    );

    const breakdown = results[0]?.breakdown;
    expect(breakdown).toBeDefined();
    expect(breakdown?.rrf).toBeCloseTo(1 / 61 + 1 / 62, 12);
    expect(breakdown?.importanceMultiplier).toBeCloseTo(1.15, 10);
    expect(breakdown?.recency).toBeCloseTo(1, 10);
    expect(breakdown?.useBonus).toBeCloseTo(
      1 + 0.05 * Math.log1p(4),
      10,
    );
    expect(breakdown?.vectorRank).toBe(1);
    expect(breakdown?.ftsRank).toBe(2);
  });

  it("breaks score ties by importance and then by updatedAt", () => {
    const older = mem({ id: "older", updatedAt: NOW - 1000 });
    const newer = mem({ id: "newer", updatedAt: NOW });
    const results = rankCandidates(
      [{ memory: older }, { memory: newer }],
      options,
    );

    expect(results.map((result) => result.memory.id)).toEqual([
      "newer",
      "older",
    ]);
  });

  it("ignores invalid ranks", () => {
    const memory = mem({ id: "invalid" });
    const results = rankCandidates(
      [
        { memory, vectorRank: 0 },
        { memory, ftsRank: -3 },
      ],
      options,
    );

    expect(results).toHaveLength(1);
    expect(results[0]?.vectorRank).toBeNull();
    expect(results[0]?.ftsRank).toBeNull();
    expect(results[0]?.score).toBe(0);
  });
});

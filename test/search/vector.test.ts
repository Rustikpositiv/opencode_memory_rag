/**
 * Unit tests for src/search/vector.ts: cosine similarity corner cases,
 * Float32Array <-> BLOB round-trips (including unaligned views) and L2
 * normalization.
 */
import { describe, expect, it } from "vitest";
import {
  blobToFloat32,
  cosineSimilarity,
  float32ToBlob,
  normalizeVector,
} from "../../src/search/vector.js";

function vec(values: number[]): Float32Array {
  return Float32Array.from(values);
}

function l2(v: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const value = v[i] ?? 0;
    sum += value * value;
  }
  return Math.sqrt(sum);
}

describe("cosineSimilarity", () => {
  it("returns 1 for identical directions regardless of magnitude", () => {
    expect(cosineSimilarity(vec([1, 0, 0]), vec([1, 0, 0]))).toBeCloseTo(1, 10);
    expect(cosineSimilarity(vec([3, 4]), vec([6, 8]))).toBeCloseTo(1, 10);
  });

  it("returns 0 for orthogonal vectors", () => {
    expect(cosineSimilarity(vec([1, 0]), vec([0, 1]))).toBeCloseTo(0, 10);
  });

  it("returns -1 for opposite vectors", () => {
    expect(cosineSimilarity(vec([1, 2, 3]), vec([-1, -2, -3]))).toBeCloseTo(
      -1,
      10,
    );
  });

  it("computes the expected value for arbitrary vectors", () => {
    const expected = 32 / (Math.sqrt(14) * Math.sqrt(77));
    expect(cosineSimilarity(vec([1, 2, 3]), vec([4, 5, 6]))).toBeCloseTo(
      expected,
      10,
    );
  });

  it("returns 0 for zero vectors", () => {
    expect(cosineSimilarity(vec([0, 0, 0]), vec([1, 2, 3]))).toBe(0);
    expect(cosineSimilarity(vec([0, 0]), vec([0, 0]))).toBe(0);
  });

  it("returns 0 for empty vectors", () => {
    expect(cosineSimilarity(vec([]), vec([]))).toBe(0);
    expect(cosineSimilarity(vec([]), vec([1]))).toBe(0);
  });

  it("returns 0 for vectors of different lengths", () => {
    expect(cosineSimilarity(vec([1, 0]), vec([1, 0, 0]))).toBe(0);
  });

  it("returns 0 when a vector contains NaN", () => {
    expect(cosineSimilarity(vec([NaN, 1]), vec([1, 1]))).toBe(0);
    expect(cosineSimilarity(vec([1, 1]), vec([NaN, 1]))).toBe(0);
  });

  it("returns 0 when a vector contains Infinity", () => {
    expect(cosineSimilarity(vec([Infinity, 1]), vec([1, 1]))).toBe(0);
  });

  it("never exceeds [-1, 1]", () => {
    const a = vec([1e20, 1e20, 1e20]);
    const value = cosineSimilarity(a, a);
    expect(value).toBeLessThanOrEqual(1);
    expect(value).toBeGreaterThanOrEqual(-1);
  });
});

describe("float32ToBlob / blobToFloat32", () => {
  it("round-trips exactly representable values", () => {
    const original = vec([0.5, -1.25, 3.5, 0]);
    const blob = float32ToBlob(original);
    expect(blob).toBeInstanceOf(Uint8Array);
    expect(blob.byteLength).toBe(original.length * 4);

    const roundTripped = blobToFloat32(blob);
    expect(Array.from(roundTripped)).toEqual(Array.from(original));
  });

  it("round-trips arbitrary values within float32 precision", () => {
    const original = vec([0.1, -0.3, Math.PI, 1234.5678]);
    const roundTripped = blobToFloat32(float32ToBlob(original));
    expect(roundTripped.length).toBe(original.length);
    for (let i = 0; i < original.length; i++) {
      expect(roundTripped[i]).toBeCloseTo(original[i] ?? 0, 5);
    }
  });

  it("handles an odd byteOffset view", () => {
    const original = vec([0.25, -2.5, 7.75]);
    const blob = float32ToBlob(original);
    const buffer = new ArrayBuffer(blob.byteLength + 5);
    const view = new Uint8Array(buffer, 3, blob.byteLength); // odd offset
    view.set(blob);

    const roundTripped = blobToFloat32(view);
    expect(Array.from(roundTripped)).toEqual(Array.from(original));
  });

  it("ignores a trailing partial float", () => {
    const original = vec([1, 2]);
    const blob = float32ToBlob(original);
    const buffer = new ArrayBuffer(blob.byteLength + 2);
    const view = new Uint8Array(buffer, 0, blob.byteLength + 2);
    view.set(blob);

    expect(Array.from(blobToFloat32(view))).toEqual([1, 2]);
  });

  it("returns empty arrays for empty input", () => {
    expect(float32ToBlob(vec([])).byteLength).toBe(0);
    expect(blobToFloat32(new Uint8Array(0)).length).toBe(0);
    expect(blobToFloat32(new Uint8Array(3)).length).toBe(0); // < one float
  });
});

describe("normalizeVector", () => {
  it("returns a unit vector", () => {
    const normalized = normalizeVector(vec([3, 4]));
    expect(normalized[0]).toBeCloseTo(0.6, 6);
    expect(normalized[1]).toBeCloseTo(0.8, 6);
    expect(l2(normalized)).toBeCloseTo(1, 6);
  });

  it("does not mutate the input", () => {
    const input = vec([3, 4]);
    normalizeVector(input);
    expect(Array.from(input)).toEqual([3, 4]);
  });

  it("keeps a zero vector at zero", () => {
    const normalized = normalizeVector(vec([0, 0, 0]));
    expect(Array.from(normalized)).toEqual([0, 0, 0]);
  });

  it("treats non-finite components as zero", () => {
    const normalized = normalizeVector(vec([NaN, 3, 4]));
    expect(normalized[0]).toBe(0);
    expect(normalized[1]).toBeCloseTo(0.6, 6);
    expect(normalized[2]).toBeCloseTo(0.8, 6);
    expect(l2(normalized)).toBeCloseTo(1, 6);
  });

  it("returns an empty vector for empty input", () => {
    expect(normalizeVector(vec([])).length).toBe(0);
  });
});

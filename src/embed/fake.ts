/**
 * Deterministic embedder for tests.
 *
 * No network, no model: each token is hashed with FNV-1a, mapped to a slot of
 * the vector and summed with a sign derived from the hash. Texts that share
 * tokens therefore land near each other after L2 normalization, which is all
 * the RAG tests need from an embedding.
 */
import type { Embedder } from "../types.js";

const FNV_OFFSET_BASIS = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

/** 32-bit FNV-1a hash, returned unsigned. */
function fnv1a(input: string): number {
  let hash = FNV_OFFSET_BASIS;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, FNV_PRIME);
  }
  return hash >>> 0;
}

/** Lowercased word tokens; empty text yields no tokens. */
function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
}

export class FakeEmbedder implements Embedder {
  readonly model = "fake:deterministic";
  readonly dim: number;

  constructor(dim = 64) {
    if (!Number.isInteger(dim) || dim < 1) {
      throw new RangeError(
        `FakeEmbedder dim must be a positive integer, got ${String(dim)}`,
      );
    }
    this.dim = dim;
  }

  async embed(texts: string[]): Promise<Float32Array[]> {
    return texts.map((text) => this.vector(text));
  }

  async embedOne(text: string): Promise<Float32Array> {
    return this.vector(text);
  }

  async dispose(): Promise<void> {
    // Holds no resources.
  }

  private vector(text: string): Float32Array {
    const vector = new Float32Array(this.dim);
    for (const token of tokenize(text)) {
      const hash = fnv1a(token);
      const index = hash % this.dim;
      const sign = (hash & 0x80000000) === 0 ? 1 : -1;
      vector[index] = (vector[index] ?? 0) + sign;
    }

    let squared = 0;
    for (let i = 0; i < vector.length; i++) {
      const value = vector[i] ?? 0;
      squared += value * value;
    }
    const norm = Math.sqrt(squared);

    if (norm === 0) {
      // Empty text still gets a deterministic unit vector so callers can
      // always rely on L2-normalized output.
      vector[0] = 1;
      return vector;
    }

    for (let i = 0; i < vector.length; i++) {
      vector[i] = (vector[i] ?? 0) / norm;
    }
    return vector;
  }
}

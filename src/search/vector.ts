/**
 * Vector math and BLOB <-> Float32Array conversion used by hybrid search.
 *
 * Every function here is total: malformed input yields a safe value
 * (0 for similarity, an empty vector for conversions) instead of throwing.
 * Vectors are stored as little-endian float32 BLOBs.
 */

const BYTES_PER_FLOAT = 4;

/**
 * Cosine similarity in [-1, 1]. Returns 0 for empty inputs, mismatched
 * lengths, zero vectors or non-finite values.
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  try {
    if (!a || !b) return 0;
    if (a.length === 0 || b.length === 0) return 0;
    if (a.length !== b.length) return 0;

    let dot = 0;
    let normA = 0;
    let normB = 0;
    for (let i = 0; i < a.length; i++) {
      const x = a[i] ?? 0;
      const y = b[i] ?? 0;
      dot += x * y;
      normA += x * x;
      normB += y * y;
    }

    if (!(normA > 0) || !(normB > 0)) return 0;
    const denominator = Math.sqrt(normA) * Math.sqrt(normB);
    if (!Number.isFinite(denominator) || denominator === 0) return 0;

    const similarity = dot / denominator;
    if (!Number.isFinite(similarity)) return 0;
    return Math.max(-1, Math.min(1, similarity));
  } catch {
    return 0;
  }
}

/** Serialize a vector to a little-endian float32 byte array. */
export function float32ToBlob(v: Float32Array): Uint8Array {
  try {
    const length = v ? v.length : 0;
    const bytes = new Uint8Array(length * BYTES_PER_FLOAT);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < length; i++) {
      view.setFloat32(i * BYTES_PER_FLOAT, v[i] ?? 0, true);
    }
    return bytes;
  } catch {
    return new Uint8Array(0);
  }
}

/**
 * Deserialize a little-endian float32 byte array. Works for views with an
 * arbitrary (including odd) byteOffset and ignores a trailing partial float.
 */
export function blobToFloat32(b: Uint8Array): Float32Array {
  try {
    if (!b || b.byteLength === 0) return new Float32Array(0);
    const length = Math.floor(b.byteLength / BYTES_PER_FLOAT);
    if (length === 0) return new Float32Array(0);

    const out = new Float32Array(length);
    const view = new DataView(b.buffer, b.byteOffset, b.byteLength);
    for (let i = 0; i < length; i++) {
      out[i] = view.getFloat32(i * BYTES_PER_FLOAT, true);
    }
    return out;
  } catch {
    return new Float32Array(0);
  }
}

/**
 * Return an L2-normalized copy of the vector. A zero (or all non-finite)
 * vector yields a zero vector; the input is never mutated.
 */
export function normalizeVector(v: Float32Array): Float32Array {
  const length = v ? v.length : 0;
  const out = new Float32Array(length);
  if (length === 0) return out;

  let sumSquares = 0;
  for (let i = 0; i < length; i++) {
    const raw = v[i] ?? 0;
    const value = Number.isFinite(raw) ? raw : 0;
    out[i] = value;
    sumSquares += value * value;
  }

  const norm = Math.sqrt(sumSquares);
  if (!Number.isFinite(norm) || norm === 0) return out;

  for (let i = 0; i < length; i++) {
    out[i] = (out[i] ?? 0) / norm;
  }
  return out;
}

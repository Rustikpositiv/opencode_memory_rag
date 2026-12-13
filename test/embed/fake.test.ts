/**
 * Unit tests for src/embed/fake.ts: deterministic, L2-normalized vectors where
 * texts sharing tokens are closer than unrelated ones, and the configured
 * dimension is respected.
 */
import { describe, expect, it } from "vitest";
import { FakeEmbedder } from "../../src/embed/fake.js";
import { cosineSimilarity } from "../../src/search/vector.js";

function l2(v: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const value = v[i] ?? 0;
    sum += value * value;
  }
  return Math.sqrt(sum);
}

describe("FakeEmbedder", () => {
  const embedder = new FakeEmbedder(64);

  it("has a stable model name and default dimension", () => {
    expect(embedder.model).toBe("fake:deterministic");
    expect(embedder.dim).toBe(64);
    expect(new FakeEmbedder().dim).toBe(64);
  });

  it("respects a custom dimension", async () => {
    const small = new FakeEmbedder(8);
    expect(small.dim).toBe(8);
    expect((await small.embedOne("hello world")).length).toBe(8);
  });

  it("is deterministic", async () => {
    const a = await embedder.embedOne("run npm test before committing");
    const b = await embedder.embedOne("run npm test before committing");
    expect(Array.from(a)).toEqual(Array.from(b));
  });

  it("produces L2-normalized vectors", async () => {
    for (const text of ["hello world", "one", "", "!!! ???", "память проекта"]) {
      const vector = await embedder.embedOne(text);
      expect(l2(vector)).toBeCloseTo(1, 6);
    }
  });

  it("returns a deterministic unit vector for empty text", async () => {
    const empty = await embedder.embedOne("");
    expect(empty[0]).toBe(1);
    expect(l2(empty)).toBeCloseTo(1, 6);

    const again = await embedder.embedOne("");
    expect(Array.from(empty)).toEqual(Array.from(again));

    const punctuation = await embedder.embedOne("!!!");
    expect(Array.from(punctuation)).toEqual(Array.from(empty));
  });

  it("places similar texts closer than unrelated ones", async () => {
    const base = await embedder.embedOne("npm test");
    const similar = await embedder.embedOne("run npm test");
    const different = await embedder.embedOne("postgres migration");

    expect(cosineSimilarity(base, similar)).toBeGreaterThan(
      cosineSimilarity(base, different),
    );
  });

  it("gives different texts different vectors", async () => {
    const a = await embedder.embedOne("alpha");
    const b = await embedder.embedOne("beta");
    expect(Array.from(a)).not.toEqual(Array.from(b));
  });

  it("embeds a batch like individual calls", async () => {
    const texts = ["first text", "second text", ""];
    const batch = await embedder.embed(texts);
    expect(batch).toHaveLength(texts.length);

    for (let i = 0; i < texts.length; i++) {
      const single = await embedder.embedOne(texts[i] ?? "");
      expect(Array.from(batch[i] ?? [])).toEqual(Array.from(single));
    }
  });

  it("rejects invalid dimensions", () => {
    expect(() => new FakeEmbedder(0)).toThrow(RangeError);
    expect(() => new FakeEmbedder(-1)).toThrow(RangeError);
    expect(() => new FakeEmbedder(2.5)).toThrow(RangeError);
  });

  it("disposes without resources", async () => {
    await expect(embedder.dispose()).resolves.toBeUndefined();
  });
});

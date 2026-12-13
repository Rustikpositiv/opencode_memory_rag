/**
 * Unit tests for extractMemories in src/memory/extract.ts.
 *
 * The model is replaced by a fake `generate` function: no network, no model
 * download. The tests cover the JSON contract, defensive parsing, validation,
 * clamping, truncation, conflicts and the strict prompt.
 */
import { describe, expect, it, vi } from "vitest";
import { resolveConfig } from "../../src/config.js";
import { extractMemories } from "../../src/memory/extract.js";
import type {
  ExtractGenerate,
  ExtractMemoriesOptions,
} from "../../src/memory/extract.js";
import type { Logger, MemoryConfig, MemoryRecord } from "../../src/types.js";
import { makeMemory } from "../helpers/records.js";

function config(overrides: Record<string, unknown> = {}): MemoryConfig {
  return resolveConfig({
    embeddingModel: "fake",
    extractModel: "test/model",
    ...overrides,
  });
}

function generateReturning(text: string, prompts?: string[]): ExtractGenerate {
  return async (input) => {
    prompts?.push(input.prompt);
    return { text };
  };
}

function options(
  generate: ExtractGenerate,
  overrides: Partial<ExtractMemoriesOptions> = {},
): ExtractMemoriesOptions {
  return {
    exchange: "User: how do we run tests?\nAssistant: use npm test",
    config: config(),
    generate,
    ...overrides,
  };
}

function silentLogger(): Logger {
  return {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  };
}

describe("extractMemories", () => {
  it("parses a valid JSON array", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          '[{"kind":"fact","text":"The project uses SQLite.","importance":0.8}]',
        ),
      ),
    );

    expect(result).toEqual([
      { kind: "fact", text: "The project uses SQLite.", importance: 0.8 },
    ]);
  });

  it("parses a ```json fenced answer", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          '```json\n[{"kind":"command","text":"Run npm test.","importance":0.6}]\n```',
        ),
      ),
    );

    expect(result).toHaveLength(1);
    expect(result[0]?.kind).toBe("command");
    expect(result[0]?.text).toBe("Run npm test.");
  });

  it("parses a fenced answer without a language tag", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          '```\n[{"kind":"fact","text":"Fenced fact.","importance":0.5}]\n```',
        ),
      ),
    );

    expect(result.map((item) => item.text)).toEqual(["Fenced fact."]);
  });

  it("extracts the array from surrounding prose", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          'Here you go: [{"kind":"fact","text":"Prose wrapped fact.","importance":0.4}] hope it helps',
        ),
      ),
    );

    expect(result.map((item) => item.text)).toEqual(["Prose wrapped fact."]);
  });

  it("returns [] for garbage", async () => {
    expect(
      await extractMemories(options(generateReturning("no memories found"))),
    ).toEqual([]);
    expect(
      await extractMemories(options(generateReturning("[{broken json"))),
    ).toEqual([]);
    expect(
      await extractMemories(options(generateReturning('{"kind":"fact"}'))),
    ).toEqual([]);
    expect(await extractMemories(options(generateReturning("")))).toEqual([]);
  });

  it("drops invalid kinds and empty texts", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            { kind: "nonsense", text: "Invalid kind." },
            { kind: "fact", text: "" },
            { kind: "fact", text: "   " },
            { kind: "fact", text: 42 },
            { kind: "decision", text: "Valid decision." },
          ]),
        ),
      ),
    );

    expect(result).toEqual([
      { kind: "decision", text: "Valid decision.", importance: 0.5 },
    ]);
  });

  it("clamps importance to [0, 1] and coerces numeric strings", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            { kind: "fact", text: "Too high importance.", importance: 5 },
            { kind: "fact", text: "Too low importance.", importance: -3 },
            { kind: "fact", text: "String importance.", importance: "0.7" },
            { kind: "fact", text: "Missing importance." },
          ]),
        ),
      ),
    );

    expect(result.map((item) => item.importance)).toEqual([1, 0, 0.7, 0.5]);
  });

  it("truncates text to maxMemoryChars", async () => {
    const long = "x".repeat(300);
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([{ kind: "fact", text: long, importance: 0.5 }]),
        ),
        { config: config({ maxMemoryChars: 80 }) },
      ),
    );

    expect(result).toHaveLength(1);
    expect(result[0]?.text.length).toBe(80);
  });

  it("keeps a conflicting id", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            {
              kind: "decision",
              text: "Use WAL mode.",
              importance: 0.6,
              conflictWith: "mem_abc",
            },
          ]),
        ),
      ),
    );

    expect(result[0]?.conflictWith).toBe("mem_abc");
  });

  it("drops an empty conflictWith", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            {
              kind: "fact",
              text: "No conflict here.",
              importance: 0.5,
              conflictWith: "   ",
            },
          ]),
        ),
      ),
    );

    expect(result[0]).not.toHaveProperty("conflictWith");
  });

  it("redacts secrets in extracted text", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            {
              kind: "fact",
              text: "The API key sk-abcdefgh12345678 is configured.",
              importance: 0.5,
            },
          ]),
        ),
      ),
    );

    expect(result[0]?.text).toContain("[REDACTED]");
    expect(result[0]?.text).not.toContain("sk-abcdefgh");
  });

  it("deduplicates identical texts case-insensitively", async () => {
    const result = await extractMemories(
      options(
        generateReturning(
          JSON.stringify([
            { kind: "fact", text: "Same fact.", importance: 0.5 },
            { kind: "fact", text: "same fact.", importance: 0.9 },
          ]),
        ),
      ),
    );

    expect(result).toHaveLength(1);
    expect(result[0]?.text).toBe("Same fact.");
  });

  it("caps the result at 8 items", async () => {
    const items = Array.from({ length: 10 }, (_, index) => ({
      kind: "fact",
      text: `Distinct fact number ${index}.`,
      importance: 0.5,
    }));
    const result = await extractMemories(
      options(generateReturning(JSON.stringify(items))),
    );

    expect(result).toHaveLength(8);
  });

  it("sends a strict JSON contract and the existing memories in the prompt", async () => {
    const prompts: string[] = [];
    const existing: MemoryRecord[] = [
      makeMemory({ id: "mem_existing", kind: "preference", text: "Prefer pnpm." }),
    ];

    await extractMemories(
      options(generateReturning("[]", prompts), {
        exchange: "User: which package manager?\nAssistant: pnpm",
        existing,
        config: config({ maxMemoryChars: 80 }),
      }),
    );

    const prompt = prompts[0] ?? "";
    expect(prompt).toContain("Return ONLY a JSON array");
    expect(prompt).toContain(
      '"kind":"fact|decision|preference|command|bugfix|convention"',
    );
    expect(prompt).toContain('"importance":0.0');
    expect(prompt).toContain("conflictWith");
    expect(prompt).toContain("at most 80 characters");
    expect(prompt).toContain("mem_existing [preference] Prefer pnpm.");
    expect(prompt).toContain("User: which package manager?");
    expect(prompt).toContain("Assistant: pnpm");
  });

  it("passes the parsed provider/model to generate", async () => {
    const generate = vi.fn<ExtractGenerate>(async () => ({ text: "[]" }));
    await extractMemories(options(generate));

    expect(generate).toHaveBeenCalledWith({
      model: { providerID: "test", id: "model" },
      prompt: expect.any(String),
    });
  });

  it("returns [] without a configured extract model", async () => {
    const generate = vi.fn<ExtractGenerate>(async () => ({ text: "[]" }));
    const result = await extractMemories(
      options(generate, { config: config({ extractModel: null }) }),
    );

    expect(result).toEqual([]);
    expect(generate).not.toHaveBeenCalled();
  });

  it("returns [] for an empty exchange", async () => {
    const generate = vi.fn<ExtractGenerate>(async () => ({ text: "[]" }));
    expect(await extractMemories(options(generate, { exchange: "   " }))).toEqual(
      [],
    );
    expect(generate).not.toHaveBeenCalled();
  });

  it("is fail-open when generate throws", async () => {
    const logger = silentLogger();
    const result = await extractMemories(
      options(
        async () => {
          throw new Error("provider unavailable");
        },
        { logger },
      ),
    );

    expect(result).toEqual([]);
    expect(logger.error).toHaveBeenCalled();
  });
});

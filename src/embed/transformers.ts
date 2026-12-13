/**
 * Local embeddings through @huggingface/transformers.
 *
 * The library is imported lazily on the first embed() call: importing this
 * module (or the service on top of it) must never pull in the ONNX runtime or
 * touch the network. Loading the pipeline is the only expensive step, and it
 * is shared per instance; the service shares instances across projects.
 */
import type { Embedder, MemoryConfig } from "../types.js";

/** Dimensions known before the pipeline is loaded, for `dim` reporting. */
const KNOWN_DIMS: ReadonlyArray<readonly [RegExp, number]> = [
  [/bge-m3/i, 1024],
  [/bge-large/i, 1024],
  [/bge-base/i, 768],
  [/bge-small/i, 384],
  [/all-minilm/i, 384],
];

const DEFAULT_MODEL = "Xenova/bge-m3";
const DEFAULT_DTYPE = "q8";

const KNOWN_DTYPES = new Set([
  "auto",
  "fp32",
  "q8",
  "int8",
  "uint8",
  "q4",
  "bnb4",
  "q4f16",
  "q2",
  "q2f16",
  "q1",
  "q1f16",
]);

/** Structural view of the tensor returned by the feature-extraction pipeline. */
interface TensorLike {
  dims?: number[];
  tolist(): unknown;
}

interface ExtractorOptions {
  pooling?: "none" | "mean" | "cls" | "first_token" | "eos" | "last_token";
  normalize?: boolean;
}

interface Extractor {
  (texts: string | string[], options?: ExtractorOptions): Promise<TensorLike>;
  dispose?: () => unknown;
}

/** The small slice of the transformers module this file actually uses. */
interface TransformersModule {
  pipeline(
    task: string,
    model: string,
    options?: { dtype?: string },
  ): Promise<unknown>;
}

function resolveDtype(requested: string | undefined): string {
  const raw = requested?.trim() || DEFAULT_DTYPE;
  if (raw === "fp16") {
    console.warn(
      `[opencode-memory-rag] embedding dtype "fp16" is disabled because of a known onnxruntime-node bug; using "${DEFAULT_DTYPE}" instead`,
    );
    return DEFAULT_DTYPE;
  }
  if (!KNOWN_DTYPES.has(raw)) {
    console.warn(
      `[opencode-memory-rag] unknown embedding dtype "${raw}"; using "${DEFAULT_DTYPE}" instead`,
    );
    return DEFAULT_DTYPE;
  }
  return raw;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export class TransformersEmbedder implements Embedder {
  readonly model: string;
  /** Effective dtype after the fp16/unknown fallbacks. */
  readonly dtype: string;

  private extractor: Extractor | null = null;
  private loading: Promise<Extractor> | null = null;
  private loadedDim: number | null = null;
  private generation = 0;

  constructor(
    configOrModel:
      | string
      | Pick<MemoryConfig, "embeddingModel" | "embeddingDtype">,
    dtype?: string,
  ) {
    const model =
      typeof configOrModel === "string"
        ? configOrModel
        : configOrModel.embeddingModel;
    this.model = model.trim() || DEFAULT_MODEL;
    this.dtype = resolveDtype(
      typeof configOrModel === "string" ? dtype : configOrModel.embeddingDtype,
    );
  }

  /**
   * Actual dimension once the model has run; before that a known default for
   * the model family (1024 for bge-m3), or 0 when it is unknown.
   */
  get dim(): number {
    if (this.loadedDim !== null) return this.loadedDim;
    for (const [pattern, dimension] of KNOWN_DIMS) {
      if (pattern.test(this.model)) return dimension;
    }
    return 0;
  }

  async embed(texts: string[]): Promise<Float32Array[]> {
    if (texts.length === 0) return [];
    const extractor = await this.ensure();

    let output: TensorLike;
    try {
      output = await extractor(texts, { pooling: "cls", normalize: true });
    } catch (error) {
      throw new Error(
        `Embedding failed for model "${this.model}": ${describeError(error)}`,
        { cause: error },
      );
    }
    return this.toVectors(output, texts.length);
  }

  async embedOne(text: string): Promise<Float32Array> {
    const [vector] = await this.embed([text]);
    if (!vector) {
      throw new Error(
        `Embedding model "${this.model}" returned no vector for a single input`,
      );
    }
    return vector;
  }

  async dispose(): Promise<void> {
    const extractor = this.extractor;
    this.extractor = null;
    this.loading = null;
    this.loadedDim = null;
    this.generation += 1;
    if (extractor?.dispose) {
      try {
        await extractor.dispose();
      } catch {
        // Releasing the pipeline must never throw.
      }
    }
  }

  private ensure(): Promise<Extractor> {
    if (this.extractor) return Promise.resolve(this.extractor);
    if (this.loading) return this.loading;

    const loading = this.load();
    this.loading = loading;
    const settled = (): void => {
      if (this.loading === loading) this.loading = null;
    };
    loading.then(settled, settled);
    return loading;
  }

  private async load(): Promise<Extractor> {
    const generation = this.generation;

    let module: TransformersModule;
    try {
      module = (await import(
        "@huggingface/transformers"
      )) as unknown as TransformersModule;
    } catch (error) {
      throw this.loadError(error);
    }

    let extractor: unknown;
    try {
      extractor = await module.pipeline("feature-extraction", this.model, {
        dtype: this.dtype,
      });
    } catch (error) {
      throw this.loadError(error);
    }

    if (typeof extractor !== "function") {
      throw new Error(
        `Loading embedding model "${this.model}" did not return a feature-extraction pipeline`,
      );
    }
    const typed = extractor as Extractor;

    if (generation !== this.generation) {
      // dispose() ran while the pipeline was loading.
      try {
        await typed.dispose?.();
      } catch {
        // ignore
      }
      throw new Error(
        `Embedding model "${this.model}" was disposed while loading`,
      );
    }

    this.extractor = typed;
    return typed;
  }

  private loadError(error: unknown): Error {
    return new Error(
      `Failed to load embedding model "${this.model}" (dtype "${this.dtype}"): ${describeError(error)}`,
      { cause: error },
    );
  }

  private toVectors(output: TensorLike, batch: number): Float32Array[] {
    const dims = Array.isArray(output.dims) ? output.dims : null;
    if (dims && (dims.length !== 2 || dims[0] !== batch)) {
      throw new Error(
        `Embedding model "${this.model}" returned shape [${dims.join(", ")}], expected [${batch}, dim]`,
      );
    }

    const nested = output.tolist();
    if (!Array.isArray(nested) || nested.length !== batch) {
      throw new Error(
        `Embedding model "${this.model}" returned ${Array.isArray(nested) ? nested.length : "no"} rows, expected ${batch}`,
      );
    }

    const expectedDim = dims?.[1];
    const vectors: Float32Array[] = [];
    for (let i = 0; i < batch; i++) {
      const row: unknown = nested[i];
      if (!Array.isArray(row) || row.length === 0) {
        throw new Error(
          `Embedding model "${this.model}" returned an empty vector at row ${i}`,
        );
      }
      if (expectedDim !== undefined && row.length !== expectedDim) {
        throw new Error(
          `Embedding model "${this.model}" returned row ${i} with ${row.length} values, expected ${expectedDim}`,
        );
      }

      const vector = new Float32Array(row.length);
      for (let j = 0; j < row.length; j++) {
        const value: unknown = row[j];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new Error(
            `Embedding model "${this.model}" returned a non-numeric value at [${i}, ${j}]`,
          );
        }
        vector[j] = value;
      }

      if (this.loadedDim === null) {
        this.loadedDim = vector.length;
      } else if (this.loadedDim !== vector.length) {
        throw new Error(
          `Embedding model "${this.model}" changed dimension from ${this.loadedDim} to ${vector.length}`,
        );
      }
      vectors.push(vector);
    }
    return vectors;
  }
}

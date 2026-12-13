/**
 * LLM-assisted memory extraction + secret redaction.
 *
 * The extractor is intentionally paranoid: the model's answer is untrusted
 * text, so it is parsed defensively, capped in size, validated field by field,
 * redacted and finally dropped on any error. A failed extraction is always an
 * empty result, never an exception.
 */
import { isMemoryKind } from "../types.js";
import type {
  ExtractedMemory,
  Logger,
  MemoryConfig,
  MemoryRecord,
} from "../types.js";

const REDACTED = "[REDACTED]";
const MAX_EXTRACTED = 8;
const MAX_EXCHANGE_CHARS = 12_000;
const MAX_EXISTING_SHOWN = 12;

/** Generate text through the host model (`ctx.experimental.generate.text`). */
export type ExtractGenerate = (input: {
  model: { id: string; providerID: string };
  prompt: string;
}) => Promise<{ text: string }>;

export interface ExtractMemoriesOptions {
  /** Last user/assistant exchange, already flattened to text. */
  exchange: string;
  config: MemoryConfig;
  generate: ExtractGenerate;
  /** Relevant existing memories, shown to the model for conflictWith ids. */
  existing?: readonly MemoryRecord[] | null;
  logger?: Logger;
}

export interface ExtractModelRef {
  providerID: string;
  id: string;
}

/**
 * Replace credentials with "[REDACTED]": API keys (sk-, GitHub, AWS, Slack,
 * xox*), bearer tokens, JWTs, password/api_key/secret/token assignments and
 * PEM private key blocks.
 */
export function redactSecrets(text: string): string {
  if (!text) return text;
  let out = text;

  // PEM private keys first: the block spans many lines.
  out = out.replace(
    /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
    REDACTED,
  );
  out = out.replace(/\bsk-[A-Za-z0-9_-]{8,}/g, REDACTED);
  out = out.replace(/\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}/g, REDACTED);
  out = out.replace(/\bAKIA[0-9A-Z]{16}\b/g, REDACTED);
  out = out.replace(/\bxox[baprs]-[A-Za-z0-9-]{8,}/g, REDACTED);
  out = out.replace(/\bBearer\s+[A-Za-z0-9._~+/=-]{8,}/gi, `Bearer ${REDACTED}`);
  out = out.replace(
    /\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}/g,
    REDACTED,
  );
  out = out.replace(
    /\b(password|passwd|api[_-]?key|secret|token)(\s*[=:]\s*)("[^"]*"|'[^']*'|[^\s,;]+)/gi,
    (_match, key: string, separator: string) =>
      `${key}${separator}${REDACTED}`,
  );

  return out;
}

/** "provider/model" -> { providerID, id }; null when malformed. */
export function parseExtractModel(
  value: string | null | undefined,
): ExtractModelRef | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  const slash = trimmed.indexOf("/");
  if (slash <= 0 || slash === trimmed.length - 1) return null;
  return {
    providerID: trimmed.slice(0, slash),
    id: trimmed.slice(slash + 1),
  };
}

/**
 * Ask the extraction model for durable memories from one exchange. Returns
 * [] on any failure (no model, network error, malformed JSON, bad items).
 */
export async function extractMemories(
  options: ExtractMemoriesOptions,
): Promise<ExtractedMemory[]> {
  const { config, logger } = options;
  try {
    const model = parseExtractModel(config.extractModel);
    if (!model) return [];

    const exchange = typeof options.exchange === "string"
      ? options.exchange.trim()
      : "";
    if (!exchange) return [];

    const prompt = buildExtractPrompt(
      truncate(exchange, MAX_EXCHANGE_CHARS),
      options.existing ?? [],
      config.maxMemoryChars,
    );
    const response = await options.generate({ model, prompt });
    const raw = typeof response?.text === "string" ? response.text : "";
    if (!raw.trim()) return [];

    const items = parseJsonArray(raw);
    const results: ExtractedMemory[] = [];
    const seen = new Set<string>();
    for (const item of items) {
      if (results.length >= MAX_EXTRACTED) break;
      const parsed = validateExtracted(item, config.maxMemoryChars);
      if (!parsed) continue;
      const key = parsed.text.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      results.push(parsed);
    }
    return results;
  } catch (error) {
    logger?.error("memory extraction failed", error);
    return [];
  }
}

function buildExtractPrompt(
  exchange: string,
  existing: readonly MemoryRecord[],
  maxChars: number,
): string {
  const existingLines =
    existing
      .slice(0, MAX_EXISTING_SHOWN)
      .map(
        (memory) =>
          `- ${memory.id} [${memory.kind}] ${truncate(memory.text, 200)}`,
      )
      .join("\n") || "- (none)";

  return `You extract durable long-term memory from one exchange of a coding agent session.
Return ONLY a JSON array, no prose and no code fences. Each item:
{"kind":"fact|decision|preference|command|bugfix|convention","text":"...","importance":0.0,"conflictWith":null}
Rules:
- At most ${MAX_EXTRACTED} items.
- Keep only durable facts, decisions, preferences, commands, bugfixes and conventions that will matter in future sessions.
- Do not store transcripts, one-off details, file dumps or secrets.
- text is one atomic statement, at most ${maxChars} characters.
- conflictWith: the id of an existing memory this item contradicts or replaces, else null.
Existing memories:
${existingLines}
Exchange:
${exchange}`;
}

function parseJsonArray(raw: string): unknown[] {
  let text = raw.trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(text);
  if (fenced?.[1]) text = fenced[1].trim();

  const direct = tryParseArray(text);
  if (direct) return direct;

  const start = text.indexOf("[");
  const end = text.lastIndexOf("]");
  if (start >= 0 && end > start) {
    return tryParseArray(text.slice(start, end + 1)) ?? [];
  }
  return [];
}

function tryParseArray(text: string): unknown[] | null {
  try {
    const value: unknown = JSON.parse(text);
    return Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

function validateExtracted(
  item: unknown,
  maxChars: number,
): ExtractedMemory | null {
  if (!item || typeof item !== "object") return null;
  const record = item as Record<string, unknown>;
  if (!isMemoryKind(record.kind)) return null;

  const rawText = typeof record.text === "string" ? record.text : "";
  const text = redactSecrets(rawText).trim();
  if (text.length < 3) return null;

  const rawImportance =
    typeof record.importance === "number"
      ? record.importance
      : Number(record.importance);
  const importance = Number.isFinite(rawImportance)
    ? Math.min(1, Math.max(0, rawImportance))
    : 0.5;

  const conflictWith =
    typeof record.conflictWith === "string" && record.conflictWith.trim()
      ? record.conflictWith.trim()
      : undefined;

  const capped = text.length > maxChars ? text.slice(0, maxChars).trim() : text;
  if (capped.length < 3) return null;

  return {
    kind: record.kind,
    text: capped,
    importance,
    ...(conflictWith ? { conflictWith } : {}),
  };
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

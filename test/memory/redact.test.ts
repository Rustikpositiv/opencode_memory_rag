/**
 * Unit tests for redactSecrets in src/memory/extract.ts: every supported
 * credential shape is replaced with [REDACTED] while ordinary prose is left
 * untouched.
 */
import { describe, expect, it } from "vitest";
import { redactSecrets } from "../../src/memory/extract.js";

const REDACTED = "[REDACTED]";

describe("redactSecrets", () => {
  it("returns empty input unchanged", () => {
    expect(redactSecrets("")).toBe("");
  });

  it("redacts sk- API keys", () => {
    const out = redactSecrets("The key is sk-proj-abcdefgh12345678 here.");
    expect(out).toBe(`The key is ${REDACTED} here.`);
    expect(out).not.toContain("sk-proj");
  });

  it("redacts GitHub tokens", () => {
    const out = redactSecrets(
      "Use ghp_abcdefghijklmnopqrstuvwxyz0123456789 to push.",
    );
    expect(out).toBe(`Use ${REDACTED} to push.`);
  });

  it("redacts AWS access key ids", () => {
    const out = redactSecrets("AWS key AKIAIOSFODNN7EXAMPLE leaked.");
    expect(out).toBe(`AWS key ${REDACTED} leaked.`);
  });

  it("redacts Slack tokens", () => {
    const out = redactSecrets("Slack xoxb-1234567890-abcdefgh leaked.");
    expect(out).not.toContain("xoxb-");
    expect(out).toContain(REDACTED);
  });

  it("redacts bearer tokens but keeps the scheme", () => {
    const out = redactSecrets("Authorization: Bearer abcdefghijklmnop");
    expect(out).toBe(`Authorization: Bearer ${REDACTED}`);
  });

  it("redacts JWTs", () => {
    const jwt =
      "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
    const out = redactSecrets(`token ${jwt} done`);
    expect(out).toBe(`token ${REDACTED} done`);
  });

  it("redacts password assignments", () => {
    expect(redactSecrets("password=hunter2")).toBe(`password=${REDACTED}`);
    expect(redactSecrets('password="hunter 2"')).toBe(
      `password=${REDACTED}`,
    );
    expect(redactSecrets("passwd: s3cr3t!")).toBe(`passwd: ${REDACTED}`);
  });

  it("redacts api_key assignments", () => {
    expect(redactSecrets("api_key: my-secret-value")).toBe(
      `api_key: ${REDACTED}`,
    );
    expect(redactSecrets("API-KEY=abc123")).toBe(`API-KEY=${REDACTED}`);
  });

  it("redacts PEM private key blocks", () => {
    const pem = [
      "-----BEGIN RSA PRIVATE KEY-----",
      "MIIEpAIBAAKCAQEA1234567890abcdef",
      "-----END RSA PRIVATE KEY-----",
    ].join("\n");
    const out = redactSecrets(`before\n${pem}\nafter`);
    expect(out).toBe(`before\n${REDACTED}\nafter`);
    expect(out).not.toContain("BEGIN RSA PRIVATE KEY");
  });

  it("leaves ordinary text unchanged", () => {
    const text =
      "Run npm test before committing. The SQLite store lives in the project data directory.";
    expect(redactSecrets(text)).toBe(text);
  });

  it("redacts multiple secrets in one string", () => {
    const out = redactSecrets(
      "sk-abcdefgh12345678 and ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    );
    expect(out).not.toContain("sk-");
    expect(out).not.toContain("ghp_");
    expect(out.match(/\[REDACTED\]/g)).toHaveLength(2);
  });
});

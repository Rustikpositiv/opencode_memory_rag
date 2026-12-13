/**
 * Unit tests for src/search/fts.ts: user text is turned into a safe FTS5
 * expression (operators stripped, reserved words dropped, tokens OR-joined and
 * capped) and buildMatchExpression reports "nothing searchable" as null.
 */
import { describe, expect, it } from "vitest";
import {
  buildMatchExpression,
  sanitizeFtsQuery,
} from "../../src/search/fts.js";

describe("sanitizeFtsQuery", () => {
  it("drops quotes, operators and wildcards", () => {
    expect(sanitizeFtsQuery('foo" OR *')).toBe("foo");
  });

  it("strips NEAR() syntax and the NEAR keyword", () => {
    expect(sanitizeFtsQuery("NEAR(a b)")).toBe("a OR b");
  });

  it("drops bare boolean operators", () => {
    expect(sanitizeFtsQuery("AND OR NOT")).toBe("");
    expect(sanitizeFtsQuery("and or not near")).toBe("");
  });

  it("returns an empty string for empty and blank input", () => {
    expect(sanitizeFtsQuery("")).toBe("");
    expect(sanitizeFtsQuery("   \t\n ")).toBe("");
  });

  it("returns an empty string for punctuation-only input", () => {
    expect(sanitizeFtsQuery("!!! ??? ***")).toBe("");
    expect(sanitizeFtsQuery('"()[]{}')).toBe("");
  });

  it("keeps Cyrillic words", () => {
    expect(sanitizeFtsQuery("Память проекта")).toBe("Память OR проекта");
    expect(sanitizeFtsQuery("ошибка: память!")).toBe("ошибка OR память");
  });

  it("keeps digits and drops underscore-only tokens", () => {
    expect(sanitizeFtsQuery("node 22 _ 5")).toBe("node OR 22 OR 5");
    expect(sanitizeFtsQuery("_ __")).toBe("");
  });

  it("splits hyphenated and punctuated words", () => {
    expect(sanitizeFtsQuery("npm-run, test!")).toBe("npm OR run OR test");
  });

  it("splits tokens around quotes", () => {
    expect(sanitizeFtsQuery('foo"bar')).toBe("foo OR bar");
  });

  it("caps the query at 16 terms", () => {
    const words = Array.from({ length: 20 }, (_, index) => `w${index}`);
    const expected = words.slice(0, 16).join(" OR ");
    expect(sanitizeFtsQuery(words.join(" "))).toBe(expected);
  });

  it("counts only meaningful tokens towards the cap", () => {
    const words = Array.from({ length: 20 }, (_, index) => `w${index}`);
    const input = `_ ${words.join(" _ ")}`;
    expect(sanitizeFtsQuery(input)).toBe(words.slice(0, 16).join(" OR "));
  });
});

describe("buildMatchExpression", () => {
  it("returns null when nothing is searchable", () => {
    expect(buildMatchExpression("")).toBeNull();
    expect(buildMatchExpression("   ")).toBeNull();
    expect(buildMatchExpression("AND OR NOT")).toBeNull();
    expect(buildMatchExpression("!!!")).toBeNull();
  });

  it("returns the sanitized expression otherwise", () => {
    expect(buildMatchExpression("hello world")).toBe("hello OR world");
    expect(buildMatchExpression("foo\" OR *")).toBe("foo");
  });
});

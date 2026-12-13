import { describe, expect, it } from "vitest";
import { projectLocalDbPath, resolveConfig } from "../../src/config.js";

describe("storageMode", () => {
  it("defaults to the shared data dir", () => {
    expect(resolveConfig({}).storageMode).toBe("shared");
    expect(resolveConfig(null).storageMode).toBe("shared");
  });

  it("accepts project and per-project", () => {
    expect(resolveConfig({ storageMode: "project" }).storageMode).toBe("project");
    expect(resolveConfig({ storageMode: "per-project" }).storageMode).toBe(
      "project",
    );
  });

  it("falls back on unknown values", () => {
    expect(resolveConfig({ storageMode: "elsewhere" }).storageMode).toBe(
      "shared",
    );
    expect(resolveConfig({ storageMode: 42 }).storageMode).toBe("shared");
  });

  it("builds a sanitized project-local path", () => {
    const path = projectLocalDbPath("C:\\work\\demo", "prj/a b");
    expect(path).toContain(".opencode");
    expect(path).toContain("memory");
    expect(path).toContain("prj_a_b.db");
  });
});

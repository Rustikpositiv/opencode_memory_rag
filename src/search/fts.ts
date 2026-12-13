/**
 * Safe FTS5 query construction.
 *
 * User text is never passed to MATCH verbatim: operators and punctuation are
 * stripped, the remaining unicode word tokens are joined with OR. The result
 * is always a syntactically valid FTS5 expression (or the empty string).
 */

const MAX_TERMS = 16;

/** Words FTS5 interprets as operators even in lower case. */
const RESERVED_TERMS = new Set(["AND", "OR", "NOT", "NEAR"]);

/** Unicode letters, digits and underscore; everything else is a separator. */
const TOKEN_PATTERN = /[\p{L}\p{N}_]+/gu;

/** A token must carry at least one letter or digit (`_` alone is noise). */
const MEANINGFUL_TOKEN = /[\p{L}\p{N}]/u;

function extractTerms(q: unknown): string[] {
  try {
    if (typeof q !== "string" || q.length === 0) return [];
    const terms: string[] = [];
    for (const match of q.matchAll(TOKEN_PATTERN)) {
      const token = match[0];
      if (!token) continue;
      if (!MEANINGFUL_TOKEN.test(token)) continue;
      if (RESERVED_TERMS.has(token.toUpperCase())) continue;
      terms.push(token);
      if (terms.length >= MAX_TERMS) break;
    }
    return terms;
  } catch {
    return [];
  }
}

/** Double any quote inside a term so FTS5 sees a literal character. */
function escapeTerm(term: string): string {
  return term.replace(/"/g, '""');
}

/**
 * Turn arbitrary user text into a safe FTS5 MATCH expression.
 * Empty/blank/garbage input yields "".
 */
export function sanitizeFtsQuery(q: string): string {
  try {
    return extractTerms(q).map(escapeTerm).join(" OR ");
  } catch {
    return "";
  }
}

/**
 * Like {@link sanitizeFtsQuery}, but returns null instead of "" when there is
 * nothing searchable, so callers can skip the FTS branch entirely.
 */
export function buildMatchExpression(q: string): string | null {
  const expression = sanitizeFtsQuery(q);
  return expression ? expression : null;
}

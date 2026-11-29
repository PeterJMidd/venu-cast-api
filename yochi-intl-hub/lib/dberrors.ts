// Recording failed database calls (server only). Most of the Hub's writes don't check their result, so a failed insert
// or update would otherwise vanish. The service-role client (lib/supabase/server.ts) passes every response through
// recordIfFailed(); failures go to intl.db_errors and Health shows them. Pure helpers are exported for tests.

const SKIP_CODES = new Set([
  "PGRST116",   // .single() / .maybeSingle() found no row or several - callers handle this themselves
]);

// "/rest/v1/actions?select=..." -> { target: "actions" }; "/rest/v1/rpc/fn" -> "rpc/fn"; anything else -> null
export function restTarget(url: string): string | null {
  const m = /\/rest\/v1\/([^?#]+)/.exec(url);
  if (!m) return null;
  return decodeURIComponent(m[1]).replace(/\/+$/, "");
}

export function shouldRecord(target: string | null, status: number, code: string | null) {
  if (!target || target === "db_errors") return false;   // never record our own recording
  if (status < 400) return false;
  return !(code && SKIP_CODES.has(code));
}

// one row per (call, error) per 10 minutes per server instance: a loop that fails 500 times records once
const recent = new Map<string, number>();
export function firstInWindow(key: string, now = Date.now(), windowMs = 10 * 60_000) {
  const last = recent.get(key);
  if (last !== undefined && now - last < windowMs) return false;
  recent.set(key, now);
  if (recent.size > 500) for (const [k, t] of recent) if (now - t > windowMs) recent.delete(k);
  return true;
}

export type Source = "job" | "server" | "browser";
export type DbError = { at: string; method: string; target: string; status: number; code: string | null; message: string | null; source?: Source | null; page?: string | null };
export type Failure = { method: string; target: string; status: number; code: string | null; message: string | null };

// Health: group the last day's failures; unique-key clashes (23505) are often a harmless race, so they only warn
export function summariseErrors(rows: DbError[]) {
  type G = { method: string; target: string; code: string | null; message: string | null; source: Source; page: string | null; n: number; last: string };
  const by = new Map<string, G>();
  for (const r of rows) {
    const source = r.source ?? "job";
    const k = `${source} ${r.method} ${r.target} ${r.code} ${r.message}`;
    const g = by.get(k);
    if (g) { g.n++; if (r.at > g.last) { g.last = r.at; g.page = r.page ?? g.page; } }
    else by.set(k, { method: r.method, target: r.target, code: r.code, message: r.message, source, page: r.page ?? null, n: 1, last: r.at });
  }
  const groups = [...by.values()].sort((a, b) => b.n - a.n);
  const serious = groups.filter((g) => g.code !== "23505");
  const status: "ok" | "warn" | "fail" = !groups.length ? "ok" : serious.length >= 3 ? "fail" : "warn";
  return { status, groups };
}

const VERB: Record<string, string> = { GET: "read", POST: "write", PATCH: "update", DELETE: "delete", HEAD: "count" };
const FROM: Record<Source, string> = { job: "", server: " (a person's request)", browser: " (on a page)" };
export const describe = (g: { method: string; target: string; code: string | null; message: string | null; n: number; source?: Source; page?: string | null }) =>
  `${VERB[g.method] ?? g.method} ${g.target}${FROM[g.source ?? "job"]}${g.page ? ` ${g.page}` : ""}${g.n > 1 ? ` (x${g.n})` : ""}: ${(g.message ?? `error ${g.code ?? ""}`).slice(0, 160)}`;

// a failed REST response worth recording (or null): works in the browser and on the server; never throws
export async function failureOf(url: string, method: string, res: Response): Promise<Failure | null> {
  try {
    if (res.ok) return null;
    const target = restTarget(url);
    if (!target || target === "db_errors") return null;
    let code: string | null = null, message: string | null = null;
    try { const j = await res.clone().json(); code = j?.code ?? null; message = j?.message ?? null; } catch { /* not JSON */ }
    if (!shouldRecord(target, res.status, code)) return null;
    if (!firstInWindow(`${method} ${target} ${code} ${message}`)) return null;
    return { method, target, status: res.status, code, message: message?.slice(0, 1000) ?? null };
  } catch { return null; }
}

// what /api/db-error accepts from a page: plain fields of bounded length, nothing else
export function cleanReport(b: unknown): (Failure & { page: string | null }) | null {
  if (!b || typeof b !== "object") return null;
  const o = b as Record<string, unknown>;
  const str = (v: unknown, n: number) => (typeof v === "string" && v ? v.slice(0, n) : null);
  const method = str(o.method, 10)?.toUpperCase() ?? null, target = str(o.target, 80);
  const status = typeof o.status === "number" && Number.isInteger(o.status) && o.status >= 400 && o.status < 600 ? o.status : null;
  if (!method || !["GET", "HEAD", "POST", "PATCH", "DELETE"].includes(method) || !target || !/^[a-z0-9_/]+$/.test(target) || target === "db_errors" || !status) return null;
  const page = str(o.page, 120);
  return { method, target, status, code: str(o.code, 20), message: str(o.message, 1000), page: page && page.startsWith("/") ? page.split("?")[0] : null };
}

// the signed-in user's id from a Supabase access token (a label for the record only - never used for access)
export function jwtSub(authHeader: string | null): string | null {
  try {
    const t = authHeader?.replace(/^Bearer\s+/i, "").split(".")[1];
    if (!t) return null;
    const sub = JSON.parse(Buffer.from(t.replace(/-/g, "+").replace(/_/g, "/"), "base64").toString("utf8"))?.sub;
    return typeof sub === "string" && /^[0-9a-f-]{36}$/.test(sub) ? sub : null;
  } catch { return null; }
}

// server only: save one failure (raw fetch, so a failure here can't record itself)
export async function saveError(f: Failure & { source?: Source; user_id?: string | null; page?: string | null }, base: string, key: string) {
  try {
    await fetch(`${base}/rest/v1/db_errors`, {
      method: "POST", cache: "no-store",
      headers: { apikey: key, Authorization: `Bearer ${key}`, "Content-Type": "application/json", "Content-Profile": "intl", Prefer: "return=minimal" },
      body: JSON.stringify({ source: "job", ...f }),
    });
  } catch (e) {
    console.error("[db_errors]", e instanceof Error ? e.message : e);
  }
}

// called by the server clients' fetch for every failed response; never throws, never changes the response
export async function recordIfFailed(url: string, method: string, res: Response, base: string, key: string, extra: { source?: Source; user_id?: string | null } = {}) {
  const f = await failureOf(url, method, res);
  if (f) await saveError({ ...f, ...extra }, base, key);
}

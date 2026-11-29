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

export type DbError = { at: string; method: string; target: string; status: number; code: string | null; message: string | null };

// Health: group the last day's failures; unique-key clashes (23505) are often a harmless race, so they only warn
export function summariseErrors(rows: DbError[]) {
  const by = new Map<string, { method: string; target: string; code: string | null; message: string | null; n: number; last: string }>();
  for (const r of rows) {
    const k = `${r.method} ${r.target} ${r.code} ${r.message}`;
    const g = by.get(k);
    if (g) { g.n++; if (r.at > g.last) g.last = r.at; }
    else by.set(k, { method: r.method, target: r.target, code: r.code, message: r.message, n: 1, last: r.at });
  }
  const groups = [...by.values()].sort((a, b) => b.n - a.n);
  const serious = groups.filter((g) => g.code !== "23505");
  const status: "ok" | "warn" | "fail" = !groups.length ? "ok" : serious.length >= 3 ? "fail" : "warn";
  return { status, groups };
}

const VERB: Record<string, string> = { GET: "read", POST: "write", PATCH: "update", DELETE: "delete", HEAD: "count" };
export const describe = (g: { method: string; target: string; code: string | null; message: string | null; n: number }) =>
  `${VERB[g.method] ?? g.method} ${g.target}${g.n > 1 ? ` (x${g.n})` : ""}: ${(g.message ?? `error ${g.code ?? ""}`).slice(0, 160)}`;

// called by the service-role client's fetch for every response; never throws, never changes the response
export async function recordIfFailed(url: string, method: string, res: Response, base: string, key: string) {
  try {
    if (res.ok) return;
    const target = restTarget(url);
    if (!target || target === "db_errors") return;
    let code: string | null = null, message: string | null = null;
    try { const j = await res.clone().json(); code = j?.code ?? null; message = j?.message ?? null; } catch { /* not JSON */ }
    if (!shouldRecord(target, res.status, code)) return;
    if (!firstInWindow(`${method} ${target} ${code} ${message}`)) return;
    await fetch(`${base}/rest/v1/db_errors`, {
      method: "POST", cache: "no-store",
      headers: { apikey: key, Authorization: `Bearer ${key}`, "Content-Type": "application/json", "Content-Profile": "intl", Prefer: "return=minimal" },
      body: JSON.stringify({ method, target, status: res.status, code, message: message?.slice(0, 1000) ?? null }),
    });
  } catch (e) {
    console.error("[db_errors]", e instanceof Error ? e.message : e);
  }
}

// Asana <-> Hub two-way sync (server only).
//
// PULL  : international tasks from the mapped Asana projects -> intl.actions
//         (+ their comments). Monthly close projects ("2026/11 November" …)
//         are discovered automatically with an "international" title filter.
// PUSH  : actions people edited in the Hub (sync_dirty) -> Asana task update;
//         Hub-created actions -> new task in the project marked push_new;
//         Hub comments -> Asana comments.
// CONFLICT: if both sides changed since the last sync, the later edit wins
//         (Hub updated_at vs Asana modified_at).
import type { sbAdmin } from "./supabase/server";

type SupabaseClient = ReturnType<typeof sbAdmin>;

const API = "https://app.asana.com/api/1.0";

// ---- where a new Hub task goes in Asana: keyword in the title > market (code prefix) > stream > the push_new project
export type RouteProject = { gid: string; name: string; push_new: boolean; route_keywords: string[] | null; route_markets: string[] | null; route_streams: string[] | null; route_priority?: number | null };
export function pickProject(a: { title: string; stream: string | null; market_code: string | null }, projects: RouteProject[]) {
  const words = ` ${a.title.toLowerCase().replace(/[^a-z0-9&]+/g, " ")} `;
  const kw = [...projects].sort((x, y) => (x.route_priority ?? 100) - (y.route_priority ?? 100)).find((p) => (p.route_keywords ?? []).some((k) => words.includes(` ${k.toLowerCase()} `)));
  if (kw) return kw;
  const mk = a.market_code ? projects.find((p) => (p.route_markets ?? []).some((m) => a.market_code === m || a.market_code!.startsWith(`${m}-`))) : undefined;
  if (mk) return mk;
  const st = a.stream ? projects.find((p) => (p.route_streams ?? []).includes(a.stream!)) : undefined;
  if (st) return st;
  return projects.find((p) => p.push_new) ?? null;
}

import { pushComment, refreshAsanaUsers } from "./asanacomments";

type AsanaTask = {
  gid: string; name: string; notes: string; completed: boolean; due_on: string | null; modified_at: string;
  permalink_url: string; assignee: { gid: string; email?: string; name?: string } | null;
};

export async function asana<T>(path: string, init: RequestInit = {}, attempt = 0): Promise<T> {
  const pat = process.env.ASANA_PAT;
  if (!pat) throw new Error("ASANA_PAT is not set");
  const r = await fetch(API + path, {
    ...init,
    headers: { authorization: `Bearer ${pat}`, "content-type": "application/json", accept: "application/json", ...(init.headers ?? {}) },
    cache: "no-store",
  });
  if (r.status === 429 && attempt < 3) {
    const wait = Number(r.headers.get("retry-after") ?? "5");
    await new Promise((res) => setTimeout(res, Math.min(wait, 30) * 1000));
    return asana<T>(path, init, attempt + 1);
  }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(`Asana ${r.status} ${path}: ${JSON.stringify(j.errors ?? j).slice(0, 300)}`);
  return j as T;
}

export async function paged<T>(path: string): Promise<T[]> {
  const out: T[] = [];
  let next: string | null = path;
  while (next) {
    const j: { data: T[]; next_page?: { offset: string } | null } = await asana(next);
    out.push(...j.data);
    next = j.next_page?.offset
      ? path + (path.includes("?") ? "&" : "?") + `offset=${encodeURIComponent(j.next_page.offset)}`
      : null;
  }
  return out;
}

// market inference from task text when a project spans several markets
const MARKET_WORDS: [RegExp, string][] = [
  [/\bnew york\b|\bNY JV\b|\bNYC\b/i, "US-NY"],
  [/\btexas\b|\bdallas\b|\blovers lane\b|\bnorth park\b|\bTX\b/i, "US-TX"],
  [/\bflorida\b|\bmiami\b|\blincoln road\b|\bcoral gables\b|\bFL\b/i, "US-FL"],
  [/\bcalifornia\b|\bedelman\b/i, "US-CA"],
  [/\bdelaware\b|\byochi usa\b|\b1042\b|\bW-8BEN/i, "US"],
  [/\bU\.?K\.?\b|\bunited kingdom\b|\bHMRC\b|\bCT61\b|\bnotting hill\b|\bclapham\b|\bcompanies house\b/i, "UK"],
  [/\bsingapore\b|\bSG\b|\bIRAS\b|\bACRA\b|\bS45\b|\bstar vista\b|\bkatong\b|\byochi asia\b/i, "SG"],
  [/\bmalaysia\b|\bMyFEX\b|\bTRX\b|\bkuala lumpur\b|\bKL\b/i, "SEA-MY"],
  [/\bthailand\b|\bcentral world\b|\bbangkok\b/i, "SEA-TH"],
  [/\bvietnam\b/i, "SEA-VN"],
  [/\bphilippines\b/i, "SEA-PH"],
  [/\bindonesia\b/i, "SEA-ID"],
  [/\bSEA\b|\bsouth ?east asia\b/i, "SEA"],
  [/\bhong kong\b|\bHK\b|\bleading nation\b/i, "HK"],
  [/\bGCC\b|\bdubai\b|\bUAE\b|\bsaudi\b|\bmiddle east\b/i, "GCC"],
  [/\bspain\b|\bportugal\b|\biberia\b/i, "IB"],
  [/\btoronto\b|\bcanada\b/i, "CA-TOR"],
  [/\bsouth africa\b/i, "ZA"],
];
export function inferMarket(text: string): string | null {
  for (const [re, code] of MARKET_WORDS) if (re.test(text)) return code;
  return null;
}

// Monthly close projects look like "2026/11 November" or "11. May 2026"
const MONTH_PROJECT = /^(\d{4}\/\s?\d{2}\s+[A-Za-z]+|\d{1,2}\.\s+[A-Za-z]+\s+\d{4})\s*$/;

type Stats = Record<string, number>;

export async function runAsanaSync(db: SupabaseClient): Promise<Stats> {
  const stats: Stats = { discovered: 0, pulled: 0, created: 0, updated: 0, skipped_local_newer: 0, pushed: 0, pushed_new: 0, comments_in: 0, comments_out: 0, errors: 0 };
  const ws = process.env.ASANA_WORKSPACE ?? "1180506962903903";

  const { data: markets } = await db.from("markets").select("id,code");
  const marketId = (code: string | null) => (code ? markets?.find((m) => m.code === code)?.id ?? null : null);
  const { data: people } = await db.from("profiles").select("id,email,full_name,asana_user_gid").eq("is_active", true);
  const byEmail = new Map((people ?? []).map((p) => [p.email.toLowerCase(), p]));

  // ---- 1. discover new monthly close projects (created in the last 60 days)
  const known = new Set(((await db.from("asana_projects").select("gid")).data ?? []).map((p) => p.gid));
  const projects = await paged<{ gid: string; name: string; created_at: string }>(
    `/workspaces/${ws}/projects?archived=false&opt_fields=name,created_at&limit=100`);
  const cutoff = Date.now() - 60 * 86400_000;
  for (const p of projects) {
    if (known.has(p.gid) || !MONTH_PROJECT.test(p.name.trim()) || /P&L Review/i.test(p.name)) continue;
    if (new Date(p.created_at).getTime() < cutoff) continue;
    await db.from("asana_projects").insert({ gid: p.gid, name: p.name, stream: "commercial", title_filter: String.raw`\binternational\b` });
    stats.discovered++;
  }

  // ---- 2. PULL
  const { data: mapped } = await db.from("asana_projects").select("*").eq("sync_enabled", true);
  const touched: { id: string; gid: string }[] = [];
  for (const proj of mapped ?? []) {
    try {
      const fields = "name,notes,completed,due_on,modified_at,permalink_url,assignee.email,assignee.name";
      const since = proj.last_pulled_at ? new Date(new Date(proj.last_pulled_at).getTime() - 10 * 60_000).toISOString() : null;
      // first pull: open tasks only; afterwards: everything modified since
      const qs = since ? `modified_since=${encodeURIComponent(since)}` : "completed_since=now";
      const tasks = await paged<AsanaTask>(`/projects/${proj.gid}/tasks?opt_fields=${fields}&limit=100&${qs}`);
      const filter = proj.title_filter ? new RegExp(proj.title_filter, "i") : null;
      const startedAt = new Date().toISOString();
      for (const t of tasks) {
        if (!t.name?.trim()) continue;
        if (filter && !filter.test(t.name)) continue;
        stats.pulled++;
        const { data: existing } = await db.from("actions").select("id,status,sync_dirty,updated_at,asana_assignee").eq("asana_gid", t.gid).maybeSingle();
        const asanaWho = (t.assignee?.email ?? t.assignee?.name ?? null)?.toLowerCase() ?? null;
        const person = t.assignee?.email ? byEmail.get(t.assignee.email.toLowerCase()) : undefined;
        const base = {
          title: t.name.trim(),
          description: t.notes || null,
          due_date: t.due_on,
          assignee_id: person?.id ?? null,
          assignee_text: person ? null : t.assignee?.name ?? null,
          asana_project_gid: proj.gid,
          asana_url: t.permalink_url,
          asana_modified_at: t.modified_at,
          last_synced_at: new Date().toISOString(),
          sync_dirty: false,
        };
        if (!existing) {
          if (t.completed) continue; // don't import already-finished work
          const mk = proj.market_id ?? marketId(inferMarket(`${proj.name} ${t.name} ${t.notes ?? ""}`));
          const { data: ins, error } = await db.from("actions").insert({
            ...base, asana_gid: t.gid, asana_assignee: asanaWho, market_id: mk, stream: proj.stream, source: "asana", status: "open",
          }).select("id").single();
          if (error) { stats.errors++; continue; }
          stats.created++;
          touched.push({ id: ins.id, gid: t.gid });
        } else {
          if (existing.sync_dirty && new Date(existing.updated_at) > new Date(t.modified_at)) {
            stats.skipped_local_newer++;
            continue;
          }
          // a task cancelled in the Hub (e.g. merged as a duplicate) is completed in Asana - keep it cancelled here
          const status = t.completed ? (existing.status === "cancelled" ? "cancelled" : "done") : existing.status === "done" ? "open" : existing.status;
          // only take Asana's owner if someone changed it in Asana since the last sync
          const ownerChanged = (asanaWho ?? "") !== String(existing.asana_assignee ?? "").toLowerCase();
          const { assignee_id, assignee_text, ...rest } = base;
          await db.from("actions").update({
            ...rest, status,
            ...(ownerChanged ? { assignee_id, assignee_text, asana_assignee: asanaWho } : {}),
          }).eq("id", existing.id);
          stats.updated++;
          touched.push({ id: existing.id, gid: t.gid });
        }
      }
      await db.from("asana_projects").update({ last_pulled_at: startedAt }).eq("gid", proj.gid);
    } catch (e) {
      stats.errors++;
      console.error("asana pull", proj.gid, e);
    }
  }

  // comments on tasks that changed
  for (const t of touched.slice(0, 150)) {
    try {
      const stories = await paged<{ gid: string; type: string; text: string; created_at: string; created_by: { name: string } | null }>(
        `/tasks/${t.gid}/stories?opt_fields=type,text,created_at,created_by.name&limit=100`);
      for (const s of stories) {
        if (s.type !== "comment" || !s.text?.trim()) continue;
        if (s.text.startsWith("[Hub] ")) continue; // our own pushes
        const { error } = await db.from("comments").upsert(
          { action_id: t.id, author_text: s.created_by?.name ?? "Asana", body: s.text, asana_story_gid: s.gid, created_at: s.created_at },
          { onConflict: "asana_story_gid", ignoreDuplicates: true });
        if (!error) stats.comments_in++;
      }
    } catch {
      stats.errors++;
    }
  }

  // ---- 3. PUSH edited / new actions
  const { data: dirty } = await db.from("actions").select("*").eq("sync_dirty", true).limit(200);
  const { data: routes } = await db.from("asana_projects").select("gid,name,push_new,route_keywords,route_markets,route_streams,route_priority").eq("sync_enabled", true);
  const { data: mcodes } = await db.from("markets").select("id,code");
  const emailOf = (id: string | null) => (id ? people?.find((p) => p.id === id)?.email ?? null : null);
  for (const a of dirty ?? []) {
    try {
      const assignee = emailOf(a.assignee_id);
      const body = {
        name: a.title,
        notes: a.description ?? "",
        completed: a.status === "done" || a.status === "cancelled",
        due_on: a.due_date,
        ...(assignee ? { assignee } : {}),
      };
      let res: { data: AsanaTask };
      let target: RouteProject | null = null;
      if (a.asana_gid) {
        try {
          res = await asana(`/tasks/${a.asana_gid}?opt_fields=modified_at,permalink_url,assignee.email,assignee.name`, { method: "PUT", body: JSON.stringify({ data: body }) });
        } catch (e) {
          // owner may not be an Asana user: retry without changing the assignee
          if (!assignee) throw e;
          const { assignee: _drop, ...rest } = body as typeof body & { assignee?: string };
          void _drop;
          res = await asana(`/tasks/${a.asana_gid}?opt_fields=modified_at,permalink_url,assignee.email,assignee.name`, { method: "PUT", body: JSON.stringify({ data: rest }) });
        }
        stats.pushed++;
      } else {
        target = pickProject({ title: a.title, stream: a.stream, market_code: mcodes?.find((m) => m.id === a.market_id)?.code ?? null }, (routes ?? []) as RouteProject[]);
        if (!target) continue; // no project chosen for new Hub actions
        const create = {
          ...body,
          notes: `${a.description ?? ""}\n\n— Created in the Yo-Chi International Hub`.trim(),
          projects: [target.gid],
        };
        try {
          res = await asana(`/tasks?opt_fields=modified_at,permalink_url,assignee.email,assignee.name`, { method: "POST", body: JSON.stringify({ data: create }) });
        } catch (e) {
          if (!assignee) throw e;
          const { assignee: _drop, ...rest } = create as typeof create & { assignee?: string };
          void _drop;
          res = await asana(`/tasks?opt_fields=modified_at,permalink_url,assignee.email,assignee.name`, { method: "POST", body: JSON.stringify({ data: rest }) });
        }
        stats.pushed_new++;
      }
      // only clear the flag if nobody edited the action while we were pushing
      await db.from("actions").update({
        sync_dirty: false, last_synced_at: new Date().toISOString(), asana_modified_at: res.data.modified_at,
        asana_assignee: (res.data.assignee?.email ?? res.data.assignee?.name ?? null)?.toLowerCase() ?? null,
        ...(a.asana_gid ? {} : { asana_gid: res.data.gid, asana_url: res.data.permalink_url, asana_project_gid: target!.gid }),
      }).eq("id", a.id).eq("updated_at", a.updated_at);
    } catch (e) {
      stats.errors++;
      console.error("asana push", a.id, e);
    }
  }

  // ---- 4. PUSH Hub comments on linked actions (normally posted the moment they are written;
  //         this retries any that could not be), with their @mentions
  await refreshAsanaUsers(db).catch(() => undefined);
  const { data: outComments } = await db.from("comments")
    .select("id, actions!inner(asana_gid)")
    .is("asana_story_gid", null).not("author_id", "is", null).not("actions.asana_gid", "is", null).limit(200);
  for (const c of outComments ?? []) {
    try { if (await pushComment(db, c.id)) stats.comments_out++; } catch { stats.errors++; }
  }
  return stats;
}

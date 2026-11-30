// Hub health (server only). heartbeat(): each scheduled job records every run. checkHealth(): jobs against their
// expected cadence, plus queues that should drain (agent runs, document reviews, compliance checks, Asana pushes,
// notifications) and the morning outputs that should exist (metrics snapshot, risk ratings).
import type { sbAdmin } from "./supabase/server";
import { dayStatus, stepLabel, type StepRow } from "./stepsplan";
import { describe, summariseErrors, type DbError } from "./dberrors";
import { gateReason, summariseSpend, usd, type UsageRow } from "./ai";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const MIN = 60_000;

export const JOBS: Record<string, { label: string; cadence: number }> = {
  email: { label: "Email feed (every 5 min)", cadence: 5 },
  agents: { label: "Agents, risk, done checks, documents (every 5 min)", cadence: 5 },
  notify: { label: "Task notifications (every 10 min)", cadence: 10 },
  asana: { label: "Asana sync (every 30 min)", cadence: 30 },
  steps: { label: "Morning steps runner (every 5 min)", cadence: 5 },
  daily: { label: "Morning job (7:30am)", cadence: 1440 },
  exec: { label: "7am update to Peter", cadence: 1440 },
};

export async function heartbeat(db: Db, job: string, r: { ok: boolean; error?: string | null; stats?: unknown; started?: string }) {
  try {
    const now = new Date().toISOString();
    const { data: cur } = await db.from("job_heartbeats").select("runs,failures").eq("job", job).maybeSingle();
    await db.from("job_heartbeats").upsert({
      job, cadence_min: JOBS[job]?.cadence ?? 60, last_start: r.started ?? now, last_finish: now, last_ok: r.ok,
      last_error: r.ok ? null : String(r.error ?? "failed").slice(0, 1000), last_stats: (r.stats ?? null) as never,
      ...(r.ok ? { last_ok_at: now } : {}), runs: (cur?.runs ?? 0) + 1, failures: r.ok ? 0 : (cur?.failures ?? 0) + 1, updated_at: now,
    }, { onConflict: "job" });
  } catch (e) {
    console.error("[heartbeat]", job, e instanceof Error ? e.message : e);   // never let health tracking break a job
  }
}

// errors buried in a job's result object (sub-steps that caught their own errors)
export function nestedErrors(x: unknown, path = ""): string[] {
  if (!x || typeof x !== "object") return [];
  const o = x as Record<string, unknown>;
  const here = typeof o.error === "string" && o.error ? [`${path || "job"}: ${o.error}`] : [];
  return [...here, ...Object.entries(o).filter(([k]) => k !== "error").flatMap(([k, v]) => nestedErrors(v, path ? `${path}.${k}` : k))];
}

export type Check = { area: string; name: string; status: "ok" | "warn" | "fail"; detail: string };

// a job is late after 3 missed cycles (daily jobs: 26 hours); failing after 2 failures in a row
export function jobStatus(h: { cadence_min: number; last_finish: string | null; last_ok: boolean | null; failures: number; last_error: string | null; last_ok_at: string | null } | null, now = Date.now()): Omit<Check, "area" | "name"> {
  if (!h || !h.last_finish) return { status: "warn", detail: "No run recorded yet" };
  const late = h.cadence_min >= 1440 ? 26 * 60 : h.cadence_min * 3;
  const ago = Math.round((now - Date.parse(h.last_finish)) / MIN);
  const when = ago < 90 ? `${ago} min ago` : ago < 2880 ? `${Math.round(ago / 60)} h ago` : `${Math.round(ago / 1440)} days ago`;
  if (ago > late) return { status: "fail", detail: `Last ran ${when} - should run every ${h.cadence_min >= 1440 ? "day" : `${h.cadence_min} min`}` };
  if (h.failures >= 2) return { status: "fail", detail: `Failed ${h.failures} runs in a row: ${String(h.last_error).slice(0, 200)}` };
  if (h.last_ok === false) return { status: "warn", detail: `Last run failed (${when}): ${String(h.last_error).slice(0, 200)}` };
  return { status: "ok", detail: `Last ran ${when}` };
}

export async function checkHealth(db: Db): Promise<Check[]> {
  const now = Date.now();
  const iso = (ms: number) => new Date(now - ms).toISOString();
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  // start of today in Melbourne as an instant (UTC+10 or +11 depending on daylight saving)
  const off = /GMT([+-]\d+)/.exec(new Date().toLocaleString("en-US", { timeZone: "Australia/Melbourne", timeZoneName: "shortOffset" }))?.[1] ?? "+10";
  const dayStart = new Date(`${today}T00:00:00${off.startsWith("-") ? "-" : "+"}${String(Math.abs(Number(off))).padStart(2, "0")}:00`).toISOString();
  const melbHour = Number(new Date().toLocaleString("en-AU", { timeZone: "Australia/Melbourne", hour: "numeric", hour12: false }));
  const out: Check[] = [];
  const { data: beats } = await db.from("job_heartbeats").select("*");
  for (const [job, j] of Object.entries(JOBS)) out.push({ area: "Scheduled jobs", name: j.label, ...jobStatus((beats ?? []).find((b) => b.job === job) ?? null, now) });

  const count = async (q: PromiseLike<{ count: number | null }>) => (await q).count ?? 0;
  const head = { count: "exact" as const, head: true };
  const [agentStuck, agentFailed, kjFailed, srcFailed, srcStuck, ovFailed, asanaBacklog, notifyBacklog, metricsToday, unrated] = await Promise.all([
    count(db.from("agent_runs").select("id", head).eq("status", "queued").lt("created_at", iso(60 * MIN))),
    count(db.from("agent_runs").select("id", head).eq("status", "failed").gte("created_at", iso(24 * 60 * MIN))),
    count(db.from("knowledge_jobs").select("id", head).eq("status", "failed").gte("created_at", iso(24 * 60 * MIN))),
    count(db.from("source_files").select("item_id", head).eq("review_status", "failed")),
    count(db.from("source_files").select("item_id", head).in("review_status", ["queued", "reviewing"]).lt("changed_at", iso(24 * 60 * MIN))),
    count(db.from("obligation_verifications").select("id", head).eq("status", "failed").gte("created_at", iso(7 * 24 * 60 * MIN))),
    count(db.from("actions").select("id", head).eq("sync_dirty", true).lt("updated_at", iso(90 * MIN))),
    count(db.from("notify_outbox").select("id", head).is("sent_at", null).lt("created_at", iso(60 * MIN))),
    count(db.from("daily_metrics").select("day", head).eq("day", today).eq("market_key", "ALL")),
    melbHour >= 8 ? count(db.from("actions").select("id", head).not("status", "in", "(done,cancelled)").not("due_date", "is", null)
      .lte("due_date", new Date(now + 21 * 24 * 60 * MIN).toISOString().slice(0, 10)).or(`risk_checked_at.is.null,risk_checked_at.lt.${dayStart}`)) : Promise.resolve(0),
  ]);
  const q = (name: string, n: number, warnAt: number, failAt: number, what: string, okText = "Clear") =>
    out.push({ area: "Queues", name, status: n >= failAt ? "fail" : n >= warnAt ? "warn" : "ok", detail: n ? `${n} ${what}` : okText });
  q("Agent runs", agentStuck, 1, 10, "queued for over an hour");
  q("Agent runs that failed (24 h)", agentFailed, 3, 10, "failed");
  q("Playbook jobs that failed (24 h)", kjFailed, 1, 5, "failed");
  q("SharePoint document reviews", srcFailed, 5, 20, "could not be read (failed)");
  q("SharePoint reviews waiting", srcStuck, 10, 50, "changed over a day ago and not yet reviewed");
  q("Compliance checks that failed (7 days)", ovFailed, 1, 3, "failed");
  q("Asana pushes waiting", asanaBacklog, 1, 10, "tasks waiting over 90 min to go to Asana");
  q("Notifications waiting", notifyBacklog, 1, 20, "queued over an hour (only people who have signed in get email)", "Clear");
  out.push({ area: "Morning outputs", name: "Trends snapshot today", status: metricsToday ? "ok" : "warn", detail: metricsToday ? "Taken" : "Not taken yet today" });
  if (melbHour >= 8) out.push({ area: "Morning outputs", name: "Delivery-risk ratings", status: unrated > 10 ? "fail" : unrated ? "warn" : "ok", detail: unrated ? `${unrated} tasks due in 3 weeks not rated today` : "All rated today" });

  // the morning job's queued steps (latest day): all done, none failed, finished by 11am
  const { data: stepRows } = await db.from("daily_steps").select("*").gte("run_date", new Date(now - 3 * 24 * 60 * MIN).toISOString().slice(0, 10));
  const ds = dayStatus((stepRows ?? []) as StepRow[], today, melbHour);
  out.push({ area: "Morning outputs", name: "Morning steps", status: ds.status, detail: ds.detail });
  for (const f of ds.failed) out.push({ area: "Morning outputs", name: `Step failed: ${stepLabel(f.step)}`, status: "fail", detail: String(f.error ?? "failed").slice(0, 200) });

  // failed database calls in the last day (recorded by the service-role client - lib/dberrors.ts)
  const { data: dbe } = await db.from("db_errors").select("at,method,target,status,code,message,source,page").gte("at", iso(24 * 60 * MIN)).order("at", { ascending: false }).limit(1000);
  const de = summariseErrors((dbe ?? []) as DbError[]);
  out.push({ area: "Database", name: "Failed database calls (24 h)", status: de.status,
    detail: de.groups.length ? de.groups.slice(0, 4).map(describe).join(" | ") + (de.groups.length > 4 ? ` | and ${de.groups.length - 4} more` : "") : "None" });

  // AI spend in the last day (every Claude call is metered - lib/ai.ts); hitting the account's usage limit stops all AI work
  const aiRows = await selectAll<UsageRow>((a, b) => db.from("ai_usage").select("at,job,model,input,output,cache_read,cache_write,cost_usd,status,error").gte("at", iso(24 * 60 * MIN)).order("id").range(a, b) as never);
  const sp = summariseSpend(aiRows);
  const { data: gate } = await db.rpc("ai_gate");
  const hold = gateReason(gate ? { paused: !!gate.paused, cap: Number(gate.cap) || 0, spent_today: Number(gate.spent_today) || 0 } : null);
  if (hold) out.push({ area: "AI", name: "AI on hold", status: "warn",
    detail: `${hold} - email triage, document reviews, task agents, the morning steps and the 7am update are on hold (email waits in the drop folder). ${hold === "paused" ? "Resume: scripts/ai-pause.ts with STATE=off" : "It resumes at midnight Melbourne, or raise ai_daily_cap_usd"}` });
  else if (gate) out.push({ area: "AI", name: "Daily AI spend cap", status: "ok", detail: `US$${Number(gate.spent_today).toFixed(2)} of US$${gate.cap} used today` });
  out.push({ area: "AI", name: "API spend (24 h)", status: sp.limitAt ? "fail" : "ok",
    detail: (sp.limitAt ? `USAGE LIMIT REACHED ${new Date(sp.limitAt).toLocaleString("en-AU", { timeZone: "Australia/Melbourne", day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })} - every AI step fails until it resets; ` : "") +
      `${usd(sp.total)} over ${sp.calls} calls${sp.failed ? ` (${sp.failed} failed)` : ""}` + (sp.jobs.length ? `; most: ${sp.jobs.slice(0, 4).map((j) => `${j.job} ${usd(j.cost)}`).join(", ")}` : "") });

  // the email feed: a weekday with no new email for a day usually means the Power Automate flow has stopped
  const { data: lastMail } = await db.from("email_items").select("created_at").order("created_at", { ascending: false }).limit(1).maybeSingle();
  const mailAgo = lastMail ? (now - Date.parse(lastMail.created_at)) / (60 * MIN) : 999;
  const weekday = ![0, 6].includes(new Date().getDay());
  out.push({ area: "Feeds", name: "New email arriving", status: mailAgo > 48 ? "fail" : mailAgo > 24 && weekday ? "warn" : "ok",
    detail: lastMail ? `Last email added ${mailAgo < 2 ? `${Math.round(mailAgo * 60)} min` : `${Math.round(mailAgo)} h`} ago${mailAgo > 24 ? " - check the Power Automate flows (peterm@ and finance@)" : ""}` : "No email yet" });
  return out;
}

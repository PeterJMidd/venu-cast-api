// Outlook calendar subscriptions (server only): build an iCalendar (RFC 5545) feed for one person.
import { createHash, randomBytes } from "node:crypto";
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const DAY = 86400_000;

export const newToken = () => randomBytes(24).toString("base64url");
export const hashToken = (t: string) => createHash("sha256").update(t).digest("hex");

// RFC 5545 text escaping
export const icsText = (s: string) => s.replace(/\\/g, "\\\\").replace(/;/g, "\\;").replace(/,/g, "\\,").replace(/\r?\n/g, "\\n");
// fold content lines at 75 octets (continuation lines start with a space); never split a UTF-8 character
export function fold(line: string) {
  const out: string[] = [];
  let cur = "", bytes = 0;
  for (const ch of line) {
    const b = Buffer.byteLength(ch);
    if (bytes + b > (out.length ? 74 : 75)) { out.push(cur); cur = ""; bytes = 0; }
    cur += ch; bytes += b;
  }
  out.push(cur);
  return out.join("\r\n ");
}
const ymd = (iso: string) => iso.slice(0, 10).replace(/-/g, "");
const nextDay = (iso: string) => new Date(Date.parse(`${iso.slice(0, 10)}T00:00:00Z`) + DAY).toISOString().slice(0, 10);
const stamp = (d = new Date()) => d.toISOString().replace(/[-:]/g, "").replace(/\.\d{3}/, "");

export type FeedItem = { uid: string; date: string; summary: string; description: string; url: string; category: string };

export function buildIcs(name: string, items: FeedItem[], now = new Date()) {
  const lines = [
    "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Yo-Chi//International Hub//EN", "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
    `X-WR-CALNAME:${icsText(name)}`, "X-WR-TIMEZONE:Australia/Melbourne", "REFRESH-INTERVAL;VALUE=DURATION:PT1H", "X-PUBLISHED-TTL:PT1H",
  ];
  for (const it of items) {
    lines.push("BEGIN:VEVENT", `UID:${it.uid}@yochi-intl-hub`, `DTSTAMP:${stamp(now)}`,
      `DTSTART;VALUE=DATE:${ymd(it.date)}`, `DTEND;VALUE=DATE:${ymd(nextDay(it.date))}`,
      `SUMMARY:${icsText(it.summary)}`, `DESCRIPTION:${icsText(it.description)}`, `URL:${it.url}`,
      `CATEGORIES:${icsText(it.category)}`, "TRANSP:TRANSPARENT", "END:VEVENT");
  }
  lines.push("END:VCALENDAR");
  return lines.map(fold).join("\r\n") + "\r\n";
}

const RISK: Record<string, string> = { at_risk: "[At risk] ", late: "[Late] " };

export async function feedFor(db: Db, token: string) {
  const { data: feed } = await db.from("calendar_feeds").select("id,user_id,scope,revoked_at").eq("token_hash", hashToken(token)).maybeSingle();
  if (!feed || feed.revoked_at) return null;
  const { data: me } = await db.from("profiles").select("id,full_name,role,all_markets,is_active").eq("id", feed.user_id).single();
  if (!me?.is_active) return null;
  // markets this person may see (same rule as intl.can_see_market): all for admins / all-markets, else their access list; group-wide (null) always
  const { data: markets } = await db.from("markets").select("id,code,name");
  const seeAll = me.role === "admin" || me.all_markets;
  const allowed = new Set(seeAll ? (markets ?? []).map((m) => m.id) : ((await db.from("market_access").select("market_id").eq("user_id", me.id)).data ?? []).map((r) => r.market_id));
  const ok = (mid: string | null) => mid === null || allowed.has(mid);
  const mk = (mid: string | null) => (mid ? markets?.find((m) => m.id === mid)?.code ?? "" : "Group");
  const site = process.env.NEXT_PUBLIC_SITE_URL ?? "";
  const from = new Date(Date.now() - 60 * DAY).toISOString().slice(0, 10);
  const to = new Date(Date.now() + 400 * DAY).toISOString().slice(0, 10);

  const tasks = await selectAll((a, b) => db.from("actions").select("id,title,market_id,due_date,status,risk,risk_note,risk_next_step,assignee_id")
    .eq("assignee_id", me.id).not("status", "in", "(done,cancelled)").not("due_date", "is", null).gte("due_date", from).lte("due_date", to).order("id").range(a, b));
  const events = await selectAll((a, b) => {   // ~15 months of deadlines and meetings: can pass the 1,000-row cap
    let evq = db.from("events").select("id,title,kind,market_id,starts_on,status,action_id,obligation_id,notes,obligations(owner_id)")
      .gte("starts_on", from).lte("starts_on", to);
    if (feed.scope === "mine") evq = evq.eq("kind", "deadline");
    return evq.order("id").range(a, b);
  });
  const myTaskIds = new Set((tasks ?? []).map((t) => t.id));
  const items: FeedItem[] = [];
  for (const t of tasks ?? []) {
    if (!ok(t.market_id)) continue;
    items.push({ uid: `task-${t.id}`, date: t.due_date!, category: "Task",
      summary: `${RISK[t.risk ?? ""] ?? ""}${t.title} (${mk(t.market_id)})`,
      description: [`Task due ${t.due_date}${t.status !== "open" ? ` - ${t.status.replace("_", " ")}` : ""}.`, t.risk && t.risk !== "on_track" ? `${t.risk_note ?? ""}\nNext step: ${t.risk_next_step ?? ""}` : "", `Open in the Hub: ${site}/actions?action=${t.id}`].filter(Boolean).join("\n\n"),
      url: `${site}/actions?action=${t.id}` });
  }
  for (const e of (events ?? []) as unknown as { id: string; title: string; kind: string; market_id: string | null; starts_on: string; status: string | null; action_id: string | null; notes: string | null; obligations: { owner_id: string | null } | null }[]) {
    if (!ok(e.market_id)) continue;
    if (e.status === "filed" || e.status === "not_required") continue;
    if (e.action_id && myTaskIds.has(e.action_id)) continue;   // the task entry already covers it
    if (feed.scope === "mine" && e.obligations?.owner_id !== me.id) continue;
    const label = { deadline: "Deadline", meeting: "Meeting", pnl_meeting: "P&L meeting", milestone: "Milestone", reminder: "Reminder" }[e.kind] ?? "Event";
    items.push({ uid: `event-${e.id}`, date: e.starts_on, category: label,
      summary: `${label}: ${e.title} (${mk(e.market_id)})`,
      description: [e.notes ?? "", `Open in the Hub: ${site}${e.action_id ? `/actions?action=${e.action_id}` : "/calendar"}`].filter(Boolean).join("\n\n"),
      url: `${site}${e.action_id ? `/actions?action=${e.action_id}` : "/calendar"}` });
  }
  await db.from("calendar_feeds").update({ last_used_at: new Date().toISOString() }).eq("id", feed.id);
  const name = feed.scope === "mine" ? "Yo-Chi International - my tasks" : "Yo-Chi International - compliance calendar";
  return buildIcs(name, items.sort((a, b) => a.date.localeCompare(b.date)));
}

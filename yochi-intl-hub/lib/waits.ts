// Waiting on others (server only).
//  recordWait:   called by done detection with what the evidence says the task is blocked on
//  chaseWaits:   each morning, external parties past their chase date get a chase DRAFT (never sent);
//                after 3 chases the wait is flagged to escalate (call them / go through the partner lead)
import { claude, fallbackFor, modelFor } from "./ai";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";

type Db = ReturnType<typeof sbAdmin>;
export const MAX_CHASES = 3;

// add n business days (Mon-Fri) to an ISO date
export function addBusinessDays(iso: string, n: number) {
  const d = new Date(`${iso}T00:00:00Z`);
  let left = n;
  while (left > 0) { d.setUTCDate(d.getUTCDate() + 1); const w = d.getUTCDay(); if (w !== 0 && w !== 6) left--; }
  return d.toISOString().slice(0, 10);
}
// how long to give them before the next chase: tighter when the task is due soon or late
export function chaseGap(today: string, due: string | null) {
  if (!due) return 5;
  const days = (Date.parse(due) - Date.parse(today)) / 86400_000;
  return days < 0 ? 2 : days <= 10 ? 3 : 5;
}

export type WaitSignal = { type: "external" | "internal"; name: string; email: string; waiting_for: string; since: string };

// theyOweByDue: the task is a partner-owed obligation (royalty, report) - not chased until the day after it falls due
export function firstChase(base: string, today: string, due: string | null, theyOweByDue: boolean) {
  const next = addBusinessDays(base, chaseGap(today, due));
  return theyOweByDue && due && due > today && next <= due ? addBusinessDays(due, 1) : next;
}

export async function recordWait(db: Db, a: { id: string; due_date: string | null }, w: WaitSignal | null) {
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const { data: cur } = await db.from("waits").select("*").eq("action_id", a.id).neq("status", "resolved").maybeSingle();
  if (!w) {
    if (cur) await db.from("waits").update({ status: "resolved", resolved_at: new Date().toISOString(), updated_at: new Date().toISOString() }).eq("id", cur.id);
    return;
  }
  const since = /^\d{4}-\d{2}-\d{2}$/.test(w.since) && w.since <= today ? w.since : today;
  const email = /^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(w.email.trim()) ? w.email.trim().toLowerCase() : null;
  // link to the firm (external) or the person (internal)
  let firm_id: string | null = null, profile_id: string | null = null;
  if (w.type === "external" && email) {
    const { data: firms } = await db.from("firms").select("id,email_domains");
    firm_id = (firms ?? []).find((f) => (f.email_domains ?? []).some((d: string) => email.endsWith(`@${d.toLowerCase()}`) || email.endsWith(`.${d.toLowerCase()}`)))?.id ?? null;
  }
  if (w.type === "internal") {
    const { data: people } = await db.from("profiles").select("id,full_name,email").eq("is_active", true);
    profile_id = (people ?? []).find((p) => (email && p.email?.toLowerCase() === email) || (p.full_name && w.name.toLowerCase().includes(p.full_name.toLowerCase().split(" ")[0])))?.id ?? null;
  }
  // last time we heard from them on this task
  let last_heard: string | null = null;
  if (email) {
    const dom = email.split("@")[1];
    const { data: em } = await db.from("email_items").select("received_at,from_address").eq("action_id", a.id).ilike("from_address", `%${dom}%`).order("received_at", { ascending: false }).limit(1);
    last_heard = em?.[0]?.received_at ? String(em[0].received_at).slice(0, 10) : null;
  }
  const base = last_heard && last_heard > since ? last_heard : since;
  const { data: ob } = await db.from("events").select("obligations(owed_by)").eq("action_id", a.id).limit(1).maybeSingle();
  const partnerOwes = w.type === "external" && (ob?.obligations as unknown as { owed_by: string } | null)?.owed_by === "partner";
  // something the other side owes by a date (a royalty, a report, a deadline they own) is not chased before it falls due
  const row = { party_type: w.type, party_name: w.name.trim().slice(0, 200), party_email: email, firm_id, profile_id, waiting_for: w.waiting_for.trim().slice(0, 600), since, last_heard,
    updated_at: new Date().toISOString() };
  if (cur && cur.party_name.toLowerCase() === row.party_name.toLowerCase()) {
    // same party: keep the chase count; a fresh reply from them restarts the clock
    const heardAgain = last_heard && (!cur.last_heard || last_heard > cur.last_heard);
    await db.from("waits").update({ ...row, ...(heardAgain ? { chases: 0, status: "waiting", chase_after: firstChase(base, today, a.due_date, partnerOwes) } : {}) }).eq("id", cur.id);
  } else {
    if (cur) await db.from("waits").update({ status: "resolved", resolved_at: new Date().toISOString() }).eq("id", cur.id);
    await db.from("waits").insert({ action_id: a.id, ...row, chase_after: firstChase(base, today, a.due_date, partnerOwes) });
  }
}

export async function chaseWaits(db: Db, opts: { limit?: number; id?: string } = {}) {
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "Australia/Melbourne" });
  const stats = { drafts: 0, escalated: 0 };
  const { data: due } = await db.from("waits").select("*, actions(id,title,description,due_date,status,market_id,assignee_id,markets(name))")
    .eq("party_type", "external").in("status", opts.id ? ["waiting", "escalate"] : ["waiting"]).lte("chase_after", opts.id ? "9999-12-31" : today)
    .eq(opts.id ? "id" : "party_type", opts.id ?? "external").order("chase_after").limit(opts.limit ?? 12);
  if (!due?.length) return stats;
  const { data: people } = await db.from("profiles").select("id,full_name,email");
  const rules = await rulesFor(db, ["drafts", "general"], { allMarkets: true });
  const client = claude("waits");
  for (const w of due) {
    const a = w.actions as unknown as { id: string; title: string; description: string | null; due_date: string | null; status: string; assignee_id: string | null; markets: { name: string } | null } | null;
    if (!a || ["done", "cancelled"].includes(a.status)) { await db.from("waits").update({ status: "resolved", resolved_at: new Date().toISOString() }).eq("id", w.id); continue; }
    if (!opts.id && w.chases >= MAX_CHASES) { await db.from("waits").update({ status: "escalate", updated_at: new Date().toISOString() }).eq("id", w.id); stats.escalated++; continue; }
    // the last chase draft hasn't been used yet: don't pile up another one, just look again later
    if (!opts.id && w.last_draft_id) {
      const { data: last } = await db.from("email_drafts").select("status").eq("id", w.last_draft_id).maybeSingle();
      if (last?.status === "draft") { await db.from("waits").update({ chase_after: addBusinessDays(today, 1) }).eq("id", w.id); continue; }
    }
    const owner = people?.find((p) => p.id === a.assignee_id);
    const { data: em } = await db.from("email_items").select("subject,from_address,received_at,summary").eq("action_id", a.id).order("received_at", { ascending: false }).limit(5);
    try {
      const res = await client.messages.create({
        model: modelFor("waits"), max_tokens: 1200,
        messages: [{ role: "user", content: `${rules}Write a short, courteous chase email from Yo-Chi to ${w.party_name}${w.party_email ? ` <${w.party_email}>` : ""} about: ${w.waiting_for}.
Context: task "${a.title}" (${a.markets?.name ?? "group"})${a.due_date ? `, due ${a.due_date}` : ""}. We have been waiting since ${w.since}${w.last_heard ? `; last heard from them ${w.last_heard}` : ""}. This is chase number ${w.chases + 1}${w.chases ? " - be a little firmer and ask for a date" : ""}.
Recent emails on this task: ${JSON.stringify(em ?? [])}
Sign off as ${owner?.full_name ?? "the Yo-Chi finance team"}. Australian English. No placeholders in square brackets. Return the subject on the first line as "Subject: ..." then a blank line, then the body.` }],
      });
      const text = res.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("").trim();
      const m = /^Subject:\s*(.+)\n+([\s\S]+)$/i.exec(text);
      const { data: d } = await db.from("email_drafts").insert({ action_id: a.id, kind: "chase", to_addresses: w.party_email, cc_addresses: owner?.email ?? null,
        subject: (m?.[1] ?? `Following up: ${w.waiting_for}`).trim().slice(0, 300), body: (m?.[2] ?? text).trim() }).select("id").single();
      await db.from("waits").update({ chases: w.chases + 1, last_draft_id: d?.id ?? null, chase_after: addBusinessDays(today, chaseGap(today, a.due_date)), updated_at: new Date().toISOString() }).eq("id", w.id);
      stats.drafts++;
    } catch (e) {
      console.error("[waits] chase", w.id, e instanceof Error ? e.message : e);
    }
  }
  return stats;
}

// Contact tidy-up (server only, no AI).
//  linkContacts:   a person with no firm is linked to the firm whose email domain they use, and a person still typed
//                  'other' takes the firm's type (legal -> adviser_legal, tax -> adviser_tax, ...)
//  findDuplicates: likely duplicates (same person entered twice) are proposed as merges in Decisions
//  mergeContacts:  keep one, fill its blank details from the other, keep every market link, delete the other
import type { sbAdmin } from "./supabase/server";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
type C = { id: string; full_name: string; organisation: string | null; email: string | null; phone: string | null; role_title: string | null; country: string | null;
  handles: string | null; notes: string | null; firm_id: string | null; contact_type: string; approved: boolean; created_at: string; emails_90d?: number | null };

export const TYPE_OF: Record<string, string> = { legal: "adviser_legal", tax: "adviser_tax", accounting: "accountant", audit: "auditor", bank: "bank",
  partner: "partner", government: "government", consultant: "consultant", internal: "internal", supplier: "other" };

// shared mail providers never identify a firm
const PUBLIC = new Set(["gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "icloud.com", "live.com", "me.com", "bigpond.com", "protonmail.com"]);
export const domainOf = (email: string | null) => { const d = email?.toLowerCase().split("@")[1]?.trim(); return d && !PUBLIC.has(d) ? d : null; };

// the firm whose registered domain matches the email (sub-domains count: th.ey.com -> ey.com)
export function firmFor(email: string | null, firms: { id: string; email_domains: string[] | null }[]) {
  const d = domainOf(email);
  if (!d) return null;
  return firms.find((f) => (f.email_domains ?? []).some((x) => d === x.toLowerCase() || d.endsWith(`.${x.toLowerCase()}`)))?.id ?? null;
}

const norm = (s: string) => s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").replace(/\(.*?\)/g, " ").replace(/[^a-z ]/g, " ").replace(/\s+/g, " ").trim();
const first = (s: string) => norm(s).split(" ")[0] ?? "";
const last = (s: string) => { const p = norm(s).split(" "); return p.length > 1 ? p[p.length - 1] : ""; };
const orgKey = (c: C) => c.firm_id ?? (c.organisation ? norm(c.organisation).split(" ").slice(0, 2).join(" ") : domainOf(c.email) ?? "");

// Is b likely the same person as a? Returns the reason, or null.
export function sameperson(a: C, b: C): string | null {
  if (a.id === b.id) return null;
  if (a.email && b.email && a.email.toLowerCase() === b.email.toLowerCase()) return "same email address";
  const sameOrg = !!orgKey(a) && orgKey(a) === orgKey(b);
  if (norm(a.full_name) && norm(a.full_name) === norm(b.full_name) && (sameOrg || !a.email || !b.email)) return "same name" + (sameOrg ? " at the same organisation" : "");
  // "Adam" at Aprio and "Adam Tucker" at Aprio: same first name, one has no surname, same organisation
  if (sameOrg && first(a.full_name) && first(a.full_name) === first(b.full_name) && (!last(a.full_name) || !last(b.full_name))) return "same first name at the same organisation, one entry has no surname";
  return null;
}

// which of a pair to keep: the one with an email, then more detail, then the older
export function keeperOf(a: C, b: C) {
  const score = (c: C) => (c.email ? 4 : 0) + (last(c.full_name) ? 2 : 0) + [c.phone, c.role_title, c.firm_id, c.handles].filter(Boolean).length * 0.5;
  if (score(a) !== score(b)) return score(a) > score(b) ? a : b;
  return a.created_at <= b.created_at ? a : b;
}

export async function linkContacts(db: Db) {
  const [{ data: firms }, { data: people }] = await Promise.all([
    db.from("firms").select("id,category,email_domains,name"),
    selectAll((a, b) => db.from("contacts").select("id,email,firm_id,contact_type,organisation").order("id").range(a, b)).then((data) => ({ data })),
  ]);
  let linked = 0, typed = 0;
  for (const p of people ?? []) {
    const fid = p.firm_id ?? firmFor(p.email, firms ?? []);
    const f = (firms ?? []).find((x) => x.id === fid);
    const patch: Record<string, unknown> = {};
    if (!p.firm_id && fid) { patch.firm_id = fid; if (!p.organisation && f) patch.organisation = f.name; linked++; }
    if (f && p.contact_type === "other" && TYPE_OF[f.category] && TYPE_OF[f.category] !== "other") { patch.contact_type = TYPE_OF[f.category]; typed++; }
    if (Object.keys(patch).length) await db.from("contacts").update({ ...patch, updated_at: new Date().toISOString() }).eq("id", p.id);
  }
  return { linked, typed };
}

export async function findDuplicates(db: Db) {
  const [{ data: people }, { data: seen }] = await Promise.all([
    selectAll((a, b) => db.from("contacts").select("*").eq("approved", true).order("id").range(a, b)).then((data) => ({ data })),
    db.from("contact_merges").select("keep_id,drop_id"),
  ]);
  const ps = (people ?? []) as C[];
  const done = new Set((seen ?? []).flatMap((m) => [`${m.keep_id}:${m.drop_id}`, `${m.drop_id}:${m.keep_id}`]));
  let proposed = 0;
  for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++) {
    const why = sameperson(ps[i], ps[j]);
    if (!why || done.has(`${ps[i].id}:${ps[j].id}`)) continue;
    const keep = keeperOf(ps[i], ps[j]); const drop = keep.id === ps[i].id ? ps[j] : ps[i];
    const { error } = await db.from("contact_merges").insert({ keep_id: keep.id, drop_id: drop.id, drop_name: drop.full_name, reason: why });
    if (!error) { proposed++; done.add(`${keep.id}:${drop.id}`); done.add(`${drop.id}:${keep.id}`); }
  }
  return proposed;
}

export async function decideMerge(db: Db, id: string, decision: "accept" | "keep", who: string) {
  const { data: m } = await db.from("contact_merges").select("*").eq("id", id).single();
  if (!m) throw new Error("Not found");
  if (m.status !== "pending") throw new Error("Already decided");
  const now = new Date().toISOString();
  if (decision === "keep") {
    await db.from("contact_merges").update({ status: "dismissed", decided_by: who, decided_at: now }).eq("id", id);
    return "Kept both";
  }
  const [{ data: keep }, { data: drop }] = await Promise.all([db.from("contacts").select("*").eq("id", m.keep_id).single(), db.from("contacts").select("*").eq("id", m.drop_id).single()]);
  if (!keep || !drop) throw new Error("Contact gone");
  const patch: Record<string, unknown> = {};
  for (const k of ["email", "phone", "role_title", "country", "handles", "organisation", "firm_id", "last_contacted"] as const) if (!keep[k] && drop[k]) patch[k] = drop[k];
  if (last(drop.full_name) && !last(keep.full_name)) patch.full_name = drop.full_name;
  if (keep.contact_type === "other" && drop.contact_type !== "other") patch.contact_type = drop.contact_type;
  if (drop.notes && drop.notes !== keep.notes) patch.notes = [keep.notes, drop.notes].filter(Boolean).join("\n\n");
  await db.from("contacts").update({ ...patch, updated_at: now }).eq("id", keep.id);
  const { data: links } = await db.from("contact_markets").select("market_id").eq("contact_id", drop.id);
  for (const l of links ?? []) await db.from("contact_markets").upsert({ contact_id: keep.id, market_id: l.market_id }, { onConflict: "contact_id,market_id", ignoreDuplicates: true });
  await db.from("contact_merges").update({ status: "merged", decided_by: who, decided_at: now }).eq("id", id);
  await db.from("contacts").delete().eq("id", drop.id);
  return "Merged";
}

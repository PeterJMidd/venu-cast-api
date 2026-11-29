// Suggested firms (server only). Contacts whose email domain matches no firm: one read proposes, per domain, either
// adding it to an existing firm or a new firm entry. Accepting (decideFirm) applies it and links the people.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { domainOf, linkContacts } from "./contacttidy";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };
const CATS = ["legal", "tax", "accounting", "audit", "partner", "bank", "government", "consultant", "supplier", "internal"] as const;

const Out = z.object({
  suggestions: z.array(z.object({
    domain: z.string(),
    kind: z.enum(["add_domain", "new_firm"]),
    existing_firm: z.string().describe("add_domain: the existing firm's exact name, else \"\""),
    name: z.string().describe("new_firm: the organisation's proper name, else \"\""),
    category: z.enum(CATS),
    country: z.string().describe("country the firm sits in (grouping on the Contacts page)"),
    handles: z.string().describe("one sentence: what they do for Yo-Chi's international business, from the evidence"),
    markets: z.array(z.string()).describe("market codes they work on, from the list"),
    reason: z.string().describe("one short sentence a person can check"),
  })),
});

// unlinked people grouped by their (non-public) email domain
export function unlinkedDomains(people: { email: string | null; firm_id: string | null; full_name: string; organisation: string | null; role_title: string | null }[]) {
  const by = new Map<string, typeof people>();
  for (const p of people) { if (p.firm_id) continue; const d = domainOf(p.email); if (d) by.set(d, [...(by.get(d) ?? []), p]); }
  return by;
}

export async function suggestFirms(db: Db) {
  const [{ data: people }, { data: firms }, { data: markets }, { data: seen }] = await Promise.all([
    selectAll((a, b) => db.from("contacts").select("email,firm_id,full_name,organisation,role_title,notes").eq("approved", true).order("id").range(a, b)).then((data) => ({ data })),
    db.from("firms").select("id,name,category,country,email_domains"),
    db.from("markets").select("code,name"),
    db.from("firm_suggestions").select("domain"),
  ]);
  const done = new Set((seen ?? []).map((s) => s.domain));
  const by = unlinkedDomains((people ?? []) as never);
  const todo = [...by.entries()].filter(([d]) => !done.has(d));
  if (!todo.length) return { proposed: 0 };
  // a few subjects per domain, for what they do for us
  const ev = new Map<string, string[]>();
  for (const [d] of todo) {
    const { data } = await db.from("email_items").select("subject").ilike("from_address", `%@${d}`).order("received_at", { ascending: false }).limit(4);
    ev.set(d, (data ?? []).map((x) => cut(x.subject, 90)));
  }
  const msg = await new Anthropic().beta.messages.stream({
    model: "claude-opus-5-5", max_tokens: 8000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "low", format: betaZodOutputFormat(Out) },
    messages: [{ role: "user", content: `The Yo-Chi International Hub keeps a register of the firms the international finance team deals with (advisers, banks, partners, landlords ...). These email domains belong to approved contacts but match no firm. For each domain: if it is plainly an existing firm (a second domain, a regional office, a typo variant), use add_domain with that firm's exact name; otherwise new_firm with the organisation's proper name. yochi.com.au is Yo-Chi itself (internal). Landlords and property agents are "supplier" unless a JV partner.

EXISTING FIRMS: ${(firms ?? []).map((f) => `${f.name} [${f.category}, ${f.country}; ${(f.email_domains ?? []).join(",") || "no domain"}]`).join("; ")}
MARKET CODES: ${(markets ?? []).map((m) => `${m.code}=${m.name}`).join("; ")}

DOMAINS (domain: people | recent email subjects):
${todo.map(([d, ps]) => `${d}: ${ps.map((p) => `${p.full_name}${p.role_title ? ` (${p.role_title})` : ""}${p.organisation ? `, ${p.organisation}` : ""}`).join("; ")} | ${(ev.get(d) ?? []).join(" / ") || "no emails"}`).join("\n")}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
  const codes = new Set((markets ?? []).map((m) => m.code));
  let proposed = 0;
  for (const s of x.suggestions) {
    const d = s.domain.trim().toLowerCase();
    if (!by.has(d) || done.has(d)) continue;
    const firm = s.kind === "add_domain" ? (firms ?? []).find((f) => f.name.toLowerCase() === s.existing_firm.trim().toLowerCase()) : null;
    if (s.kind === "add_domain" && !firm) continue;
    if (s.kind === "new_firm" && (!s.name.trim() || (firms ?? []).some((f) => f.name.toLowerCase() === s.name.trim().toLowerCase()))) continue;
    const { error } = await db.from("firm_suggestions").insert({ domain: d, kind: s.kind, firm_id: firm?.id ?? null, name: firm ? firm.name : s.name.trim(), category: firm ? firm.category : s.category,
      country: firm ? firm.country : s.country.trim() || null, handles: cut(s.handles, 400), markets: s.markets.filter((c) => codes.has(c)), people: by.get(d)!.length, reason: cut(s.reason, 300) });
    if (!error) { proposed++; done.add(d); }
  }
  return { proposed };
}

export async function decideFirm(db: Db, id: string, decision: "accept" | "keep", who: string) {
  const { data: s } = await db.from("firm_suggestions").select("*").eq("id", id).single();
  if (!s) throw new Error("Not found");
  if (s.status !== "pending") throw new Error("Already decided");
  const now = new Date().toISOString();
  if (decision === "keep") {
    await db.from("firm_suggestions").update({ status: "dismissed", decided_by: who, decided_at: now }).eq("id", id);
    return "Left out";
  }
  if (s.kind === "add_domain") {
    const { data: f } = await db.from("firms").select("email_domains").eq("id", s.firm_id).single();
    await db.from("firms").update({ email_domains: [...new Set([...(f?.email_domains ?? []), s.domain])] }).eq("id", s.firm_id);
  } else {
    // a firm of that name may have been added by hand meanwhile: add the domain to it instead
    const { data: same } = await db.from("firms").select("id,email_domains").ilike("name", s.name).maybeSingle();
    if (same) await db.from("firms").update({ email_domains: [...new Set([...(same.email_domains ?? []), s.domain])] }).eq("id", same.id);
    else {
      const { error } = await db.from("firms").insert({ name: s.name, category: s.category, country: s.country ?? "Other", markets: s.markets ?? [], handles: s.handles, email_domains: [s.domain] });
      if (error) throw new Error(error.message);
    }
  }
  await linkContacts(db);
  await db.from("firm_suggestions").update({ status: "accepted", decided_by: who, decided_at: now }).eq("id", id);
  return s.kind === "add_domain" ? `Domain added to ${s.name}` : "Firm added";
}

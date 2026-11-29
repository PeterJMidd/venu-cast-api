// Xero supplier names for firms (server only). Candidates come from the lake (every Xero supplier billed since
// 1 Jan 2025, same filters as the firm fee refresh), narrowed per firm by name / domain tokens; one read decides
// which are the same organisation AND the same service line. Proposals go to Decisions; accepting adds the name.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { lakeQuery } from "./lake";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };
const ENTITY: Record<number, string> = { 2: "Embrace the Chi", 14: "Embrace the Chi", 5: "Marroarchi", 16: "Marroarchi", 15: "Yochi IP", 3: "Yo-Chi Pty", 4: "Yochi Pty", 8: "UK", 11: "SG" };

const GENERIC = new Set("the and pty ltd limited llc inc group holdings international services service company co corp corporation partners partner legal law lawyers accounting accountants advisory consulting consultants bank team australia usa asia thailand singapore opco design rendering logistics distributors trust".split(" "));
// the distinctive words of a firm's name and the root of its email domains
export function tokensFor(name: string, domains: string[] = []) {
  const words = name.toLowerCase().replace(/\(.*?\)/g, " ").replace(/[^a-z0-9& ]/g, " ").split(/\s+/).filter((w) => w.length >= 3 && !GENERIC.has(w));
  const roots = domains.map((d) => d.toLowerCase().split(".")[0].replace(/-/g, "")).filter((r) => r.length >= 3 && !GENERIC.has(r));
  return [...new Set([...words, ...roots])];
}
export function candidateFor(tokens: string[], supplier: string) {
  const s = ` ${supplier.toLowerCase().replace(/[^a-z0-9& ]/g, " ").replace(/\s+/g, " ")} `;
  return tokens.some((t) => (t.length <= 3 ? s.includes(` ${t} `) : s.includes(t)));
}

const Out = z.object({
  matches: z.array(z.object({
    firm: z.string().describe("the firm's exact name"),
    xero_name: z.string().describe("the exact Xero supplier name"),
    reason: z.string().describe("one short sentence a person can check"),
  })),
});

export async function suggestXeroNames(db: Db) {
  const [{ data: firms }, { data: seen }] = await Promise.all([
    db.from("firms").select("id,name,category,country,handles,email_domains,xero_names"),
    db.from("xero_name_suggestions").select("firm_id,xero_name"),
  ]);
  const taken = new Set((firms ?? []).flatMap((f) => (f.xero_names ?? []).map((n: string) => n.toLowerCase())));
  const done = new Set((seen ?? []).map((s) => `${s.firm_id}|${s.xero_name.toLowerCase()}`));
  const sup = await lakeQuery<{ c: string; n: number; aud: number; orgs: string; descr: string }>(`
    select "Contact" c, count(distinct "Invoice Number") n,
           round(sum(case when XeroOrganisationId not in (8, 11) then try_cast("Net Amount" as double) else 0 end), 2) aud,
           string_agg(distinct cast(XeroOrganisationId as varchar), ',') orgs,
           string_agg(distinct left(coalesce("Description", ''), 60), ' | ') descr
    from XeroAccountTransactionsMasterView
    where "Source" in ('Payable Invoice','Spend Money','Payable Credit Note') and cast("Date" as date) >= date '2025-01-01'
      and lower(coalesce("Account Type",'')) not in ('bank','current liability','liability','non-current liability') and coalesce("Account Code",'') not in ('800','820','830','610')
      and "Contact" is not null
    group by 1`);
  const blocks: string[] = [];
  const allowed = new Map<string, Set<string>>();   // firm name -> candidate supplier names
  for (const f of firms ?? []) {
    const toks = tokensFor(f.name, f.email_domains ?? []);
    if (!toks.length) continue;
    const cands = sup.filter((s) => !taken.has(s.c.toLowerCase()) && !done.has(`${f.id}|${s.c.toLowerCase()}`) && candidateFor(toks, s.c)).slice(0, 15);
    if (!cands.length) continue;
    allowed.set(f.name, new Set(cands.map((c) => c.c)));
    blocks.push(`FIRM: ${f.name} [${f.category}, ${f.country}] - ${cut(f.handles, 160)}; has Xero names: ${(f.xero_names ?? []).join(", ") || "none"}
${cands.map((c) => `  - "${c.c}": ${c.n} invoices, AUD ${Math.round(Number(c.aud)).toLocaleString()}, entities ${String(c.orgs).split(",").map((o) => ENTITY[Number(o)] ?? o).join("/")}; e.g. ${cut(c.descr, 160)}`).join("\n")}`);
  }
  if (!blocks.length) return { proposed: 0 };
  const msg = await new Anthropic().beta.messages.stream({
    model: "claude-opus-5-5", max_tokens: 8000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
    output_config: { effort: "medium", format: betaZodOutputFormat(Out) },
    messages: [{ role: "user", content: `The Yo-Chi International Hub tracks what each firm in its register bills, from Xero suppliers listed against the firm. For each firm below, pick the candidate Xero suppliers that are the SAME organisation AND the same relationship described for the firm. Be strict:
- Different businesses sharing a word are not matches (Axis Property is not Axis Consultants; Gallagher Bassett workers compensation is not the Gallagher insurance brokerage; Infinity Fire Protection is not The Infinity Saga).
- A big firm's unrelated arm is not a match when the firm entry describes a specific relationship (CBRE Australian shopping-centre property management is not CBRE as the New York leasing agent) - unless the firm entry is clearly the whole firm.
- Bank fees under a bank's name (NAB, HSBC) are a match only for a bank firm entry.
Return only clear matches; none is fine.

${blocks.join("\n\n")}` }],
  }).finalMessage();
  if (msg.stop_reason === "refusal") throw new Error("model declined");
  const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
  let proposed = 0;
  for (const m of x.matches) {
    const f = (firms ?? []).find((y) => y.name === m.firm);
    if (!f || !allowed.get(f.name)?.has(m.xero_name)) continue;
    const s = sup.find((y) => y.c === m.xero_name)!;
    const { error } = await db.from("xero_name_suggestions").insert({ firm_id: f.id, xero_name: m.xero_name, spend: Math.round(Number(s.aud) * 100) / 100, invoices: Number(s.n),
      entities: String(s.orgs).split(",").map((o) => ENTITY[Number(o)] ?? o).join(", "), reason: cut(m.reason, 300) });
    if (!error) proposed++;
  }
  return { proposed };
}

export async function decideXeroName(db: Db, id: string, decision: "accept" | "keep", who: string) {
  const { data: s } = await db.from("xero_name_suggestions").select("*").eq("id", id).single();
  if (!s) throw new Error("Not found");
  if (s.status !== "pending") throw new Error("Already decided");
  const now = new Date().toISOString();
  if (decision === "accept") {
    const { data: f } = await db.from("firms").select("xero_names").eq("id", s.firm_id).single();
    await db.from("firms").update({ xero_names: [...new Set([...(f?.xero_names ?? []), s.xero_name])] }).eq("id", s.firm_id);
  }
  await db.from("xero_name_suggestions").update({ status: decision === "accept" ? "accepted" : "dismissed", decided_by: who, decided_at: now }).eq("id", id);
  return decision === "accept" ? "Added - fees update at the next firm refresh" : "Not the same";
}

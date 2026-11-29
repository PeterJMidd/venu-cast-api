// Recommendations on waiting decisions (server only). The Hub reads each open document finding against what it
// already holds for that market (market details, knowledge notes, tasks, deadlines, issues) and each suggested
// contact against the email it came from, and says accept or set aside, how sure it is, and why. Nothing is
// applied: a person selects the clear-cut ones on the Decisions page and confirms.
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };
export type Rec = { action: "accept" | "keep"; confidence: "high" | "medium" | "low"; reason: string; at: string };

const Out = z.object({
  recs: z.array(z.object({
    id: z.string(),
    action: z.enum(["accept", "keep"]).describe("accept = apply the change; keep = set it aside / leave the Hub as it is"),
    confidence: z.enum(["high", "medium", "low"]),
    reason: z.string().describe("one short sentence a person can check"),
  })),
});

// Only clear-cut recommendations are offered for one-click selection
export const bulkReady = (r: { confidence?: string } | null | undefined) => r?.confidence === "high";

type F = { id: string; kind: string; title: string; detail: string; evidence?: string; severity: string; due?: string; field?: string; value?: string; decision: string | null; rec?: Rec | null };

export async function recommendFindings(db: Db, opts: { limit?: number; force?: boolean } = {}) {
  const { data: rvs } = await db.from("source_reviews").select("id,market_id,file_name,findings").limit(2000);
  const todo: { rid: string; market_id: string | null; file: string; f: F }[] = [];
  for (const r of rvs ?? []) for (const f of (r.findings ?? []) as F[]) if (!f.decision && (opts.force || !f.rec)) todo.push({ rid: r.id, market_id: r.market_id, file: r.file_name, f });
  const stats = { checked: 0, accept: 0, keep: 0, high: 0 };
  const list = todo.slice(0, opts.limit ?? 400);
  if (!list.length) return stats;
  const { data: markets } = await db.from("markets").select("id,code,name,stage,partner_name,structure,yochi_share,entities,summary,next_milestone,next_milestone_date");
  const rules = await rulesFor(db, ["documents", "general"], { allMarkets: true });
  const client = new Anthropic();
  const byMarket = new Map<string, typeof list>();
  for (const t of list) byMarket.set(t.market_id ?? "GRP", [...(byMarket.get(t.market_id ?? "GRP") ?? []), t]);
  const recs = new Map<string, Rec>();   // `${rid}:${fid}` -> rec

  for (const [mk, items] of byMarket) {
    const mid = mk === "GRP" ? null : mk;
    const m = markets?.find((x) => x.id === mid);
    const [{ data: kn }, { data: tasks }, { data: obs }, { data: iss }] = await Promise.all([
      (mid ? db.from("knowledge").select("title,body").eq("market_id", mid) : db.from("knowledge").select("title,body").is("market_id", null)).limit(60),
      (mid ? db.from("actions").select("title,status").eq("market_id", mid) : db.from("actions").select("title,status").is("market_id", null)).neq("status", "cancelled").limit(400),
      (mid ? db.from("obligations").select("title,first_due,frequency").eq("market_id", mid) : db.from("obligations").select("title,first_due,frequency").is("market_id", null)).eq("is_active", true).limit(300),
      (mid ? db.from("issues").select("title,status").eq("market_id", mid) : db.from("issues").select("title,status").is("market_id", null)).limit(200),
    ]);
    const hubNow = `${m ? `MARKET ${m.name}: stage ${m.stage ?? "-"}; partner ${m.partner_name ?? "-"}; structure ${m.structure ?? "-"}; Yo-Chi share ${m.yochi_share ?? "-"}%; entities ${m.entities ?? "-"}; next milestone ${m.next_milestone ?? "-"} ${m.next_milestone_date ?? ""}\nSummary: ${cut(m.summary, 600)}` : "GROUP-WIDE (no market)"}
KNOWLEDGE NOTES: ${(kn ?? []).map((k) => `${k.title} (${cut(k.body, 200).replace(/\s+/g, " ")})`).join(" | ") || "none"}
TASKS: ${(tasks ?? []).map((t) => `${t.title} [${t.status}]`).join(" | ") || "none"}
DEADLINES: ${(obs ?? []).map((o) => `${o.title} (${o.frequency}, from ${o.first_due})`).join(" | ") || "none"}
ISSUES: ${(iss ?? []).map((i) => `${i.title} [${i.status}]`).join(" | ") || "none"}`;
    for (let i = 0; i < items.length; i += 40) {
      const chunk = items.slice(i, i + 40);
      const ids = new Map(chunk.map((t, j) => [`F${j + 1}`, t]));
      try {
        const msg = await client.beta.messages.stream({
          model: "claude-opus-5-5", max_tokens: 8000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
          output_config: { effort: "low", format: betaZodOutputFormat(Out) },
          messages: [{ role: "user", content: `${rules}You advise the admin of the Yo-Chi International Hub on proposed changes read out of SharePoint documents. For each finding say accept or keep (set aside), how sure you are, and why in one short sentence.
Accept when it adds something the Hub lacks and the document is authoritative (executed / final / current), or corrects a Hub value that is plainly wrong or out of date.
Keep (set aside) when the Hub already has it, it is trivia with no use to the team, it comes from a draft or superseded version contradicted by a later one, it is speculative, or it would overwrite a better Hub value.
"high" only when a careful person would agree without opening the document.

WHAT THE HUB HAS NOW:
${hubNow}

FINDINGS (id [kind, severity] title - detail; for market updates: field = value):
${chunk.map((t, j) => `F${j + 1} [${t.f.kind}, ${t.f.severity}] ${t.f.title} - ${cut(t.f.detail, 260).replace(/\s+/g, " ")}${t.f.kind === "market" ? ` | ${t.f.field} = ${cut(t.f.value, 120)}` : ""}${t.f.due ? ` | due ${t.f.due}` : ""} (from ${cut(t.file, 70)})`).join("\n")}` }],
        }).finalMessage();
        if (msg.stop_reason === "refusal") continue;
        const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
        const now = new Date().toISOString();
        for (const r of x.recs) {
          const t = ids.get(r.id);
          if (!t) continue;
          recs.set(`${t.rid}:${t.f.id}`, { action: r.action, confidence: r.confidence, reason: cut(r.reason, 300), at: now });
          stats.checked++; stats[r.action]++; if (r.confidence === "high") stats.high++;
        }
      } catch (e) {
        console.error("[recommend]", mk, e instanceof Error ? e.message : e);
      }
    }
  }
  // write back per review, re-reading first so a decision made meanwhile is kept
  const touched = new Set([...recs.keys()].map((k) => k.split(":")[0]));
  for (const rid of touched) {
    const { data: cur } = await db.from("source_reviews").select("findings").eq("id", rid).single();
    const findings = ((cur?.findings ?? []) as F[]).map((f) => { const r = recs.get(`${rid}:${f.id}`); return r && !f.decision ? { ...f, rec: r } : f; });
    await db.from("source_reviews").update({ findings }).eq("id", rid);
  }
  return stats;
}

export async function recommendContacts(db: Db, opts: { force?: boolean } = {}) {
  let q = db.from("contacts").select("id,full_name,organisation,role_title,email,notes,country,contact_markets(markets(name))").eq("approved", false);
  if (!opts.force) q = q.is("rec", null);
  const { data: cs } = await q.limit(300);
  const stats = { checked: 0, accept: 0, keep: 0, high: 0 };
  if (!cs?.length) return stats;
  const { data: known } = await db.from("contacts").select("full_name,organisation,email").eq("approved", true).limit(2000);
  const { data: firms } = await db.from("firms").select("name,category,email_domains").limit(500);
  const rules = await rulesFor(db, ["email_triage", "general"], { allMarkets: true });
  const client = new Anthropic();
  for (let i = 0; i < cs.length; i += 50) {
    const chunk = cs.slice(i, i + 50);
    const ids = new Map(chunk.map((c, j) => [`C${j + 1}`, c]));
    try {
      const msg = await client.beta.messages.stream({
        model: "claude-opus-5-5", max_tokens: 6000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
        output_config: { effort: "low", format: betaZodOutputFormat(Out) },
        messages: [{ role: "user", content: `${rules}The Yo-Chi International Hub suggested these people as contacts from email signatures. Accept the ones the international finance team will deal with again (advisers, partners, landlords, banks, auditors, government contacts on our files); keep (set aside) duplicates of known contacts, internal Yo-Chi staff, generic mailboxes, newsletter/marketing senders and one-off people with no ongoing role. "high" only when it is clear-cut.

KNOWN CONTACTS: ${(known ?? []).map((k) => `${k.full_name} (${k.organisation ?? ""}${k.email ? `, ${k.email}` : ""})`).join("; ")}
KNOWN FIRMS: ${(firms ?? []).map((f) => `${f.name} [${f.category}] ${(f.email_domains ?? []).join(",")}`).join("; ")}

SUGGESTED (id: name, organisation, role, email, markets - notes):
${chunk.map((c, j) => `C${j + 1}: ${c.full_name}, ${c.organisation ?? "-"}, ${c.role_title ?? "-"}, ${c.email ?? "-"}, ${((c.contact_markets ?? []) as unknown as { markets: { name: string } | null }[]).map((x) => x.markets?.name).filter(Boolean).join("/") || "-"} - ${cut(c.notes, 200).replace(/\s+/g, " ")}`).join("\n")}` }],
      }).finalMessage();
      if (msg.stop_reason === "refusal") continue;
      const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
      for (const r of x.recs) {
        const c = ids.get(r.id);
        if (!c) continue;
        await db.from("contacts").update({ rec: { action: r.action, confidence: r.confidence, reason: cut(r.reason, 300), at: new Date().toISOString() } }).eq("id", c.id);
        stats.checked++; stats[r.action]++; if (r.confidence === "high") stats.high++;
      }
    } catch (e) {
      console.error("[recommend contacts]", e instanceof Error ? e.message : e);
    }
  }
  return stats;
}

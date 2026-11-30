// Verify a market's fee terms against its executed agreement (server only).
// 1. The research agent finds the executed agreement in SharePoint and reads it.
// 2. A structured extraction turns its notes into fee terms with clauses/quotes.
// 3. Each term is compared with intl.fee_terms -> findings awaiting a decision.
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import { recordOutcome } from "./recoutcome";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { agentLoop } from "./agent";
import { refreshSchedule } from "./feeschedule";

type Db = ReturnType<typeof sbAdmin>;

const Extract = z.object({
  document_title: z.string().nullable(),
  document_url: z.string().nullable(),
  executed: z.boolean(),
  terms: z.array(z.object({
    fee_type: z.enum(["royalty", "franchise_fee", "initial_fee", "marketing_fee", "design_fee", "territory_fee", "minimum", "recharge", "other"]),
    basis: z.string().nullable(),
    rate_pct: z.number().nullable(),
    amount: z.number().nullable(),
    currency: z.string().nullable(),
    frequency: z.string().nullable(),
    due_rule: z.string().nullable(),
    clause_ref: z.string().nullable(),
    quote: z.string().nullable(),
  })),
  notes: z.string().nullable(),
});

const close = (a: number | null | undefined, b: number | null | undefined) =>
  a == null || b == null ? a == null && b == null : Math.abs(Number(a) - Number(b)) <= Math.max(0.001, 0.005 * Math.abs(Number(b)));

export async function verifyFees(db: Db, runId: string) {
  const { data: run } = await db.from("fee_verifications").select("*").eq("id", runId).single();
  if (!run) return;
  try {
    const { data: m } = await db.from("markets").select("id,code,name,partner_name,entities,structure,sharepoint_folder").eq("id", run.market_id).single();
    const { data: hub } = await db.from("fee_terms").select("*").eq("market_id", run.market_id);
    const steps: { tool: string; input: unknown }[] = [];
    const sources: { kind: string; title: string; url?: string }[] = [];

    const notes = await agentLoop(`Find and read the EXECUTED (signed) commercial agreement(s) that set the fees Yo-Chi / Yochi IP charges for this market, then report every fee term.
Market: ${m?.name} (${m?.code}); partner: ${m?.partner_name ?? "unknown"}; entities: ${m?.entities ?? "unknown"}; structure: ${m?.structure ?? "unknown"}; SharePoint folder: 1.International Confidential/${m?.sharepoint_folder ?? ""} (signed agreements live in "1 Signed agreements").
Relevant agreement types: IP licence, master franchise agreement (MFA), franchise agreement, development agreement, JV/shareholders agreement schedules.
Steps: search_sharepoint (try the market name with "licence", "master franchise", "signed", "executed"), prefer files in "1 Signed agreements" or marked executed/signed over drafts or redlines, then read_document on the best one(s) asking for every fee: royalty (rate and the sales basis), minimum royalties, initial / territory / development / design / franchise / marketing fees, recharges, currency, payment timing, withholding-tax gross-up.
The Hub currently holds: ${JSON.stringify(hub ?? [])}
Report in plain text: the document title and link, whether it is executed or only a draft, and each fee term with clause number and the exact wording.`,
      "ask", { run: null, action: null, visibleMarkets: [run.market_id], isAdmin: true, marketCode: m?.code ?? null, sources }, steps, db, { model: modelFor("research"), job: "research" });

    const client = claude("feeverify");
    const res = await client.beta.messages.parse({
      model: modelFor("feeverify"),
      max_tokens: 8000,
      ...fallbackFor(modelFor("feeverify")),
      output_config: { effort: "low", format: betaZodOutputFormat(Extract) },
      messages: [{ role: "user", content: `Turn these research notes into structured fee terms. Use only what the notes state; null where not stated. rate_pct as a number (4 for 4%). amount as a number in the stated currency. Quote the agreement wording where given.\n\nNOTES:\n${notes}\n\nSOURCES: ${JSON.stringify(sources.slice(0, 20))}` }],
    });
    const x = res.parsed_output;
    if (!x) throw new Error("Could not extract fee terms");

    // compare
    const findings: Record<string, unknown>[] = [];
    const used = new Set<string>();
    for (const t of x.terms) {
      const h = (hub ?? []).find((r) => r.fee_type === t.fee_type && !used.has(r.id));
      if (h) used.add(h.id);
      const same = h && close(h.rate_pct, t.rate_pct) && close(h.amount, t.amount) &&
        (!t.currency || !h.currency || t.currency.toUpperCase() === String(h.currency).toUpperCase());
      findings.push({
        id: crypto.randomUUID(), fee_type: t.fee_type, kind: !h ? "new" : same ? "match" : "difference",
        hub: h ? { id: h.id, rate_pct: h.rate_pct, amount: h.amount, currency: h.currency, basis: h.basis, frequency: h.frequency, due_rule: h.due_rule } : null,
        agreement: { rate_pct: t.rate_pct, amount: t.amount, currency: t.currency, basis: t.basis, frequency: t.frequency, due_rule: t.due_rule },
        clause: t.clause_ref, quote: t.quote, decision: null,
      });
    }
    for (const h of (hub ?? []).filter((r) => !used.has(r.id))) {
      findings.push({ id: crypto.randomUUID(), fee_type: h.fee_type, kind: "missing",
        hub: { id: h.id, rate_pct: h.rate_pct, amount: h.amount, currency: h.currency, basis: h.basis, frequency: h.frequency, due_rule: h.due_rule },
        agreement: null, clause: null, quote: null, decision: null });
    }
    await db.from("fee_verifications").update({
      status: "done", document_title: x.document_title, document_url: x.document_url, executed: x.executed, findings,
      notes: x.notes, finished_at: new Date().toISOString(),
    }).eq("id", runId);
    await refreshSchedule(db).catch(() => undefined);
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}` : e instanceof Error ? e.message : String(e);
    await db.from("fee_verifications").update({ status: "failed", error: msg.slice(0, 500), finished_at: new Date().toISOString() }).eq("id", runId);
  }
}

// Apply a decision on one finding: accept the agreement's terms (update or
// create the Hub fee term, mark verified with the clause/quote) or keep the Hub's.
export async function decideFinding(db: Db, runId: string, findingId: string, decision: "accept" | "keep", userId: string) {
  const { data: run } = await db.from("fee_verifications").select("*").eq("id", runId).single();
  if (!run) throw new Error("Verification not found");
  const findings = run.findings as { id: string; fee_type: string; kind: string; hub: { id: string } | null;
    agreement: Record<string, unknown> | null; clause: string | null; quote: string | null; decision: string | null; rec?: { action?: string } }[];
  const f = findings.find((x) => x.id === findingId);
  if (!f) throw new Error("Finding not found");
  const now = new Date().toISOString();
  const evidence = { verified: true, verified_at: now, clause_ref: f.clause, source_quote: f.quote?.slice(0, 2000) ?? null, source_url: run.document_url };
  if (decision === "accept" && f.agreement) {
    const a = f.agreement;
    const row = { rate_pct: a.rate_pct ?? null, amount: a.amount ?? null, currency: a.currency ?? null, basis: a.basis ?? null,
      frequency: a.frequency ?? null, due_rule: a.due_rule ?? null, ...evidence };
    if (f.hub?.id) await db.from("fee_terms").update(row).eq("id", f.hub.id);
    else await db.from("fee_terms").insert({ market_id: run.market_id, fee_type: f.fee_type, ...row });
  } else if (decision === "keep" && f.hub?.id) {
    // keeping the Hub's value: only mark verified when the agreement agreed with it
    if (f.kind === "match") await db.from("fee_terms").update(evidence).eq("id", f.hub.id);
  }
  await recordOutcome(db, { source: "fee", item_ref: `${runId}:${findingId}`, market_id: run.market_id, title: `${f.kind}: ${f.fee_type}`, rec: f.rec, decision, who: userId });
  f.decision = `${decision} by ${userId} at ${now}`;
  await db.from("fee_verifications").update({ findings }).eq("id", runId);
}

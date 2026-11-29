// Document-findings triage (server only). The SharePoint reviews raise the same change from several documents -
// versions of one agreement (draft, markup, executed), dated "BACK UP" copies of a tracker, and the same fact noted in
// many files - and some findings are already covered by a task, issue or deadline in the Hub. One read per market:
//  - repeats fold into the clearest finding (taken from the most authoritative version: executed > final > latest)
//  - findings already covered by an existing task / issue / deadline fold into it
// A folded finding is recorded as "folded: ..." with no decision time, so the learning loop never reads it as a
// person setting it aside. Every fold can be undone (unfoldFinding).
import { selectIn } from "./pages";
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { rulesFor } from "./learning";
import { planMerges } from "./proposalmerge";
import { selectAll } from "./pages";

type Db = ReturnType<typeof sbAdmin>;
const cut = (s: unknown, n: number) => { const t = String(s ?? ""); return t.length > n ? `${t.slice(0, n)}…` : t; };

export type Fold = { into?: string; target?: string; target_title?: string; reason: string; at: string };
type Finding = { id: string; kind: string; title: string; detail: string; evidence?: string; severity: string; due?: string; decision: string | null; fold?: Fold | null; keep_open?: boolean };
type Review = { id: string; item_id: string; market_id: string | null; file_name: string; created_at: string; findings: Finding[] };

export const isFolded = (f: { decision: string | null }) => !!f.decision && f.decision.startsWith("folded");

const Out = z.object({
  groups: z.array(z.object({
    keep_id: z.string().describe("the finding to keep: from the most authoritative document (executed > final > latest version), clearest wording"),
    duplicate_ids: z.array(z.string()).describe("other findings asking for the same change"),
    reason: z.string().describe("one short sentence: the shared change, and why the kept one wins (e.g. from the executed version)"),
  })),
  covered: z.array(z.object({
    proposal_id: z.string().describe("the finding id"),
    task_id: z.string().describe("the existing Hub item id (T…, I… or O…) that already covers it"),
    reason: z.string().describe("one short sentence a person can check"),
  })),
});

export async function foldFindings(db: Db, opts: { dry?: boolean; market?: string } = {}) {
  const { data: rvs } = await selectAll((a, b) => db.from("source_reviews").select("id,item_id,market_id,file_name,created_at,findings").order("id").range(a, b)).then((data) => ({ data }));
  const reviews = (rvs ?? []) as Review[];
  const files = await selectIn<{ item_id: string; path: string; modified_at: string }>([...new Set(reviews.map((r) => r.item_id))], (ids) =>
    db.from("source_files").select("item_id,path,modified_at").in("item_id", ids));
  const fileOf = new Map(files.map((f) => [f.item_id, f]));
  const { data: markets } = await db.from("markets").select("id,code,name");
  const stats = { open_before: 0, into_finding: 0, into_hub: 0, by_market: {} as Record<string, number>, ops: [] as { file: string; title: string; to: string; reason: string }[] };
  const keyOf = new Map<string, { r: Review; f: Finding }>();
  for (const r of reviews) for (const f of r.findings ?? []) if (!f.decision) { stats.open_before++; if (!f.keep_open) keyOf.set(`${r.id}:${f.id}`, { r, f }); }   // a finding a person put back is never folded again

  const marketKeys = [...new Set(reviews.map((r) => r.market_id ?? "GRP"))].filter((m) => !opts.market || m === opts.market);
  const rules = await rulesFor(db, ["documents", "general"], { allMarkets: true });
  const client = new Anthropic();
  const now = new Date().toISOString();
  const changed = new Set<string>();

  for (const mk of marketKeys) {
    const mid = mk === "GRP" ? null : mk;
    const open = [...keyOf.entries()].filter(([, v]) => (v.r.market_id ?? "GRP") === mk);
    if (open.length < 2) continue;
    // short ids keep the prompt small: F1, F2 ... for findings; T/I/O + n for Hub items
    const fid = new Map<string, string>(); const back = new Map<string, string>();
    open.forEach(([k], i) => { fid.set(k, `F${i + 1}`); back.set(`F${i + 1}`, k); });
    const [{ data: tasks }, { data: issues }, { data: obs }] = await Promise.all([
      (mid ? db.from("actions").select("id,title,status").or(`market_id.eq.${mid},market_id.is.null`) : db.from("actions").select("id,title,status")).neq("status", "cancelled").limit(1000),   // one request returns at most 1,000 rows
      (mid ? db.from("issues").select("id,title,status").or(`market_id.eq.${mid},market_id.is.null`) : db.from("issues").select("id,title,status")).limit(800),
      (mid ? db.from("obligations").select("id,title").or(`market_id.eq.${mid},market_id.is.null`) : db.from("obligations").select("id,title")).eq("is_active", true).limit(800),
    ]);
    const hub = new Map<string, { type: string; id: string; title: string }>();
    (tasks ?? []).forEach((t, i) => hub.set(`T${i + 1}`, { type: "task", id: t.id, title: t.title }));
    (issues ?? []).forEach((t, i) => hub.set(`I${i + 1}`, { type: "issue", id: t.id, title: t.title }));
    (obs ?? []).forEach((t, i) => hub.set(`O${i + 1}`, { type: "deadline", id: t.id, title: t.title }));
    const byFile = new Map<string, typeof open>();
    for (const e of open) byFile.set(e[1].r.item_id, [...(byFile.get(e[1].r.item_id) ?? []), e]);
    const docBlocks = [...byFile.values()].map((list) => {
      const r = list[0][1].r; const sf = fileOf.get(r.item_id);
      return `## ${r.file_name} (${sf?.path ?? ""}; modified ${String(sf?.modified_at ?? r.created_at).slice(0, 10)})\n` +
        list.map(([k, { f }]) => `${fid.get(k)} [${f.kind}, ${f.severity}] ${f.title} - ${cut(f.detail, 220).replace(/\s+/g, " ")}`).join("\n");
    }).join("\n\n");
    const hubList = [...hub.entries()].map(([k, h]) => `${k} ${h.type}: ${h.title}`).join("\n");
    const name = mid ? markets?.find((m) => m.id === mid)?.name ?? mk : "Group-wide";
    try {
      const msg = await client.beta.messages.stream({
        model: "claude-opus-5-5", max_tokens: 32000, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default",
        output_config: { effort: "medium", format: betaZodOutputFormat(Out) },
        messages: [{ role: "user", content: `${rules}The Yo-Chi International Hub reviewed SharePoint documents for ${name} and proposed changes ("findings"). Many repeat each other: versions of the same document (draft, markup, clean, executed, "BACK UP <date>" copies) and the same fact noted in several files. Tidy the queue:
1. groups: findings asking for the SAME change. Keep the one from the most authoritative document - executed/signed beats final beats drafts and markups; the latest dated version beats older copies and backups - with the clearest wording. Different entities, periods or clauses are NOT the same change.
2. covered: findings whose change an existing Hub item (task T…, issue I…, deadline O…) already covers - same entity and the same requirement, not merely the same topic. Use the Hub item's id as task_id.
Be conservative: when unsure, leave it. A person still decides on everything kept.

DOCUMENTS AND THEIR OPEN FINDINGS:
${docBlocks}

EXISTING HUB ITEMS:
${hubList}` }],
      }).finalMessage();
      if (msg.stop_reason === "refusal") continue;
      const x = Out.parse(JSON.parse(msg.content.filter((b) => b.type === "text").map((b) => (b as { text: string }).text).join("")));
      const ops = planMerges(x, new Set(back.keys()), new Set(hub.keys()));
      stats.by_market[mk === "GRP" ? "Group" : markets?.find((m) => m.id === mk)?.code ?? mk] = ops.length;
      for (const o of ops) {
        const k = back.get(o.id)!; const { r, f } = keyOf.get(k)!;
        if (o.into_proposal) {
          const keep = keyOf.get(back.get(o.into_proposal)!)!;
          f.fold = { into: `${keep.r.id}:${keep.f.id}`, reason: cut(o.reason, 300), at: now };
          f.decision = `folded: same as "${cut(keep.f.title, 80)}" (${cut(keep.r.file_name, 60)})`;
          stats.into_finding++;
          stats.ops.push({ file: r.file_name, title: f.title, to: `${keep.f.title} [${keep.r.file_name}]`, reason: o.reason });
        } else if (o.into_task) {
          const h = hub.get(o.into_task)!;
          f.fold = { target: `${h.type}:${h.id}`, target_title: cut(h.title, 200), reason: cut(o.reason, 300), at: now };
          f.decision = `folded: already covered by ${h.type} "${cut(h.title, 80)}"`;
          stats.into_hub++;
          stats.ops.push({ file: r.file_name, title: f.title, to: `${h.type.toUpperCase()} ${h.title}`, reason: o.reason });
        }
        changed.add(r.id);
      }
    } catch (e) {
      console.error("[docfold]", mk, e instanceof Error ? e.message : e);
    }
  }
  if (!opts.dry) for (const id of changed) {
    const r = reviews.find((x) => x.id === id)!;
    // re-read just before writing so a decision made meanwhile is not lost
    const { data: cur } = await db.from("source_reviews").select("findings").eq("id", id).single();
    const merged = ((cur?.findings ?? []) as Finding[]).map((f) => { const mine = r.findings.find((x) => x.id === f.id); return !f.decision && mine?.fold ? { ...f, decision: mine.decision, fold: mine.fold } : f; });
    await db.from("source_reviews").update({ findings: merged }).eq("id", id);
  }
  return stats;
}

// Put a folded finding back in the queue
export async function unfoldFinding(db: Db, reviewId: string, findingId: string) {
  const { data: rv } = await db.from("source_reviews").select("findings").eq("id", reviewId).single();
  const findings = (rv?.findings ?? []) as Finding[];
  const f = findings.find((x) => x.id === findingId);
  if (!f || !isFolded(f)) throw new Error("Not a folded finding");
  f.decision = null; f.fold = null; f.keep_open = true;
  await db.from("source_reviews").update({ findings }).eq("id", reviewId);
}

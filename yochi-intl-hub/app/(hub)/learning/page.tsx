"use client";

// What the Hub has learned from how the team corrects its work, and whether that is paying off.
// Rules are written by the morning learning loop (lib/learning.ts) and followed by every later plan,
// draft, email triage, document review and compliance check. Admins can edit, retire or add rules.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";
import { RecAgreement } from "@/components/RecAgreement";

type Rule = { id: string; scope: string; market_id: string | null; stream: string | null; rule: string; evidence: string | null; signals: number;
  status: string; source: string; last_seen_at: string; created_at: string };
type Run = { id: string; started_at: string; signals: Record<string, number> | null; new_rules: number; reinforced: number; retired: number; task_notes: number; summary: string | null; error: string | null };
type Week = { week: string; proposals: [number, number]; drafts: [number, number]; plans: [number, number]; findings: [number, number] };

const SCOPE_LABEL: Record<string, string> = { plans: "Task plans and \"Do it\"", drafts: "Email drafts", email_triage: "Email triage", documents: "Document reviews", compliance: "Compliance and fee checks", general: "Everything" };
const pct = ([a, b]: [number, number]) => (b ? `${Math.round((100 * a) / b)}%` : "–");

export default function LearningPage() {
  const { data: me } = useMe();
  const admin = me?.role === "admin";
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const rules = useQuery({ queryKey: ["learned_rules"], enabled: admin, queryFn: () => must(sb().from("learned_rules").select("*").order("signals", { ascending: false }).order("created_at", { ascending: false })) as Promise<Rule[]> });
  const runs = useQuery({ queryKey: ["learning_runs"], enabled: admin, queryFn: () => must(sb().from("learning_runs").select("*").order("started_at", { ascending: false }).limit(10)) as Promise<Run[]> });
  const trend = useQuery({ queryKey: ["learning_trend"], enabled: admin, queryFn: async () => ((await (await fetch("/api/admin/learning")).json()).trend ?? []) as Week[] });
  const [showRetired, setShowRetired] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [adding, setAdding] = useState<{ scope: string; market_id: string; rule: string } | null>(null);
  const [running, setRunning] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  if (me && !admin) return <Empty>Learning is for Hub admins.</Empty>;

  const mk = (id: string | null) => (id ? markets.find((m) => m.id === id)?.code ?? "?" : "All markets");
  const shown = (rules.data ?? []).filter((r) => showRetired || r.status === "active");
  const refresh = () => invalidate("learned_rules", "learning_runs", "learning_trend");

  async function save(id: string, patch: Partial<Rule>) {
    await must(sb().from("learned_rules").update({ ...patch, changed_by: me!.id, updated_at: new Date().toISOString() }).eq("id", id).select("id"));
    setEditing(null); refresh();
  }
  async function add() {
    if (!adding?.rule.trim()) return;
    await must(sb().from("learned_rules").insert({ scope: adding.scope, market_id: adding.market_id || null, rule: adding.rule.trim(), source: "person",
      evidence: `Added by ${me!.full_name ?? me!.email}`, changed_by: me!.id }).select("id"));
    setAdding(null); refresh();
  }
  async function runNow() {
    setRunning(true); setMsg(null);
    const r = await fetch("/api/admin/learning", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setRunning(false);
    setMsg(r.ok ? `Done: ${j.new_rules} new rule(s), ${j.reinforced} confirmed, ${j.retired} retired, ${j.task_notes} task note(s).` : `Failed: ${j.error ?? r.status}`);
    refresh();
  }

  const weeks = trend.data ?? [];
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-0 flex-1">
          <h1 className="text-xl font-semibold">Learning</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">
            Every morning, before plans are refreshed, the Hub reads what people did with its work the day before: plans rewritten, drafts discarded,
            email proposals dismissed or adjusted, document and compliance findings set aside. It keeps what that teaches as house rules, and every
            later plan, draft, email triage, document review and compliance check follows them. A person&apos;s guidance on a specific task always wins.
          </p>
        </div>
        <button onClick={runNow} disabled={running} className="rounded bg-brand-700 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">
          {running ? "Learning… (about a minute)" : "Learn now"}
        </button>
      </div>
      {msg && <p className="rounded bg-gray-50 px-3 py-2 text-sm">{msg}</p>}

      <Section title="How good are the Hub's recommendations?">
        <p className="mb-2 text-xs text-gray-500">How often the decision matched what the Hub recommended in Decisions. Trust the one-click selections for a kind of decision once its high-confidence agreement stays high; every disagreement is fed into the morning learning run.</p>
        <RecAgreement />
      </Section>
      <Section title="Is it getting smarter?">
        <p className="mb-2 text-xs text-gray-500">Share of the Hub&apos;s output the team kept, by week (Monday). Rising numbers mean fewer corrections.</p>
        {weeks.length === 0 ? <Empty>No decisions recorded yet.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead><tr className="border-b text-left text-xs text-gray-500">
                <th className="py-1 pr-3 font-medium">Week of</th>
                <th className="py-1 pr-3 font-medium">Email proposals approved</th>
                <th className="py-1 pr-3 font-medium">Drafts used</th>
                <th className="py-1 pr-3 font-medium">Plans kept as written</th>
                <th className="py-1 pr-3 font-medium">Findings accepted</th>
              </tr></thead>
              <tbody>{weeks.map((w) => (
                <tr key={w.week} className="border-b last:border-0">
                  <td className="py-1 pr-3">{format(parseISO(w.week), "d MMM")}</td>
                  {([w.proposals, w.drafts, w.plans, w.findings] as [number, number][]).map((v, k) => (
                    <td key={k} className="py-1 pr-3 tabular-nums">{pct(v)} <span className="text-xs text-gray-400">({v[0]}/{v[1]})</span></td>
                  ))}
                </tr>))}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <Section title={`House rules (${(rules.data ?? []).filter((r) => r.status === "active").length} active)`}
        action={<div className="flex items-center gap-3 text-sm">
          <label className="flex items-center gap-1 text-gray-600"><input type="checkbox" checked={showRetired} onChange={(e) => setShowRetired(e.target.checked)} /> Show retired</label>
          <button onClick={() => setAdding({ scope: "general", market_id: "", rule: "" })} className="text-brand-700 underline">Add a rule</button>
        </div>}>
        {adding && (
          <div className="mb-3 space-y-2 rounded border bg-gray-50 p-3 text-sm">
            <div className="flex flex-wrap gap-2">
              <select value={adding.scope} onChange={(e) => setAdding({ ...adding, scope: e.target.value })} className="rounded border px-2 py-1">
                {Object.entries(SCOPE_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <select value={adding.market_id} onChange={(e) => setAdding({ ...adding, market_id: e.target.value })} className="rounded border px-2 py-1">
                <option value="">All markets</option>
                {markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </div>
            <textarea value={adding.rule} onChange={(e) => setAdding({ ...adding, rule: e.target.value })} rows={2} placeholder="e.g. Never propose a task for Aprio monthly newsletters."
              className="w-full rounded border px-2 py-1" />
            <div className="flex gap-2"><button onClick={add} className="rounded bg-brand-700 px-3 py-1 text-white">Save</button>
              <button onClick={() => setAdding(null)} className="text-gray-500 underline">Cancel</button></div>
          </div>
        )}
        {rules.isLoading ? <p className="text-sm text-gray-500">Loading…</p> : shown.length === 0 ? (
          <Empty>No rules yet. The first run reads the last two weeks of decisions; rules appear as soon as the team&apos;s corrections show a pattern.</Empty>
        ) : (
          <div className="space-y-4">
            {Object.keys(SCOPE_LABEL).filter((s) => shown.some((r) => r.scope === s)).map((s) => (
              <div key={s}>
                <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{SCOPE_LABEL[s]}</h3>
                <ul className="divide-y rounded border">
                  {shown.filter((r) => r.scope === s).map((r) => (
                    <li key={r.id} className={`p-2 text-sm ${r.status === "retired" ? "bg-gray-50 text-gray-400" : ""}`}>
                      {editing === r.id ? (
                        <div className="space-y-1">
                          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={2} className="w-full rounded border px-2 py-1" />
                          <div className="flex gap-2"><button onClick={() => save(r.id, { rule: text.trim(), source: "person" })} className="rounded bg-brand-700 px-2 py-0.5 text-white">Save</button>
                            <button onClick={() => setEditing(null)} className="text-gray-500 underline">Cancel</button></div>
                        </div>
                      ) : (
                        <div className="flex flex-wrap items-start gap-2">
                          <div className="min-w-0 flex-1">
                            <p>{r.rule}</p>
                            <p className="mt-0.5 text-xs text-gray-500">
                              {mk(r.market_id)}{r.stream ? ` · ${r.stream}` : ""} · {r.source === "person" ? "set by a person" : `learned, seen ${r.signals}×`} · last {format(parseISO(r.last_seen_at), "d MMM")}
                              {r.status === "retired" ? " · retired" : ""}
                            </p>
                            {r.evidence && <p className="mt-0.5 text-xs text-gray-400">Why: {r.evidence}</p>}
                          </div>
                          <div className="flex gap-2 text-xs">
                            <button onClick={() => { setEditing(r.id); setText(r.rule); }} className="text-brand-700 underline">Edit</button>
                            {r.status === "active"
                              ? <button onClick={() => save(r.id, { status: "retired" })} className="text-gray-500 underline">Retire</button>
                              : <button onClick={() => save(r.id, { status: "active" })} className="text-brand-700 underline">Bring back</button>}
                          </div>
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        )}
      </Section>

      <Section title="Recent learning runs">
        {(runs.data ?? []).length === 0 ? <Empty>Not run yet. It runs every morning at 07:30, or press Learn now.</Empty> : (
          <ul className="space-y-2 text-sm">
            {(runs.data ?? []).map((r) => (
              <li key={r.id} className="rounded border p-2">
                <p className="text-xs text-gray-500">
                  {format(parseISO(r.started_at), "d MMM HH:mm")} · read {r.signals ? Object.entries(r.signals).map(([k, v]) => `${v} ${k.replace("_", " ")}`).join(", ") : "–"}
                  {" "}· {r.new_rules} new, {r.reinforced} confirmed, {r.retired} retired, {r.task_notes} task notes
                </p>
                {r.error ? <p className="text-red-700">Failed: {r.error}</p> : r.summary && <p className="mt-1">{r.summary}</p>}
              </li>
            ))}
          </ul>
        )}
      </Section>
    </div>
  );
}

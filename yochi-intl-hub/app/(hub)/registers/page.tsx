"use client";

// One place for every register in the Hub, and the compliance filings register:
// each statutory / tax deadline tracked to filed, with a copy of what was filed.
import Link from "next/link";
import { Fragment, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { addDays, format, parseISO, subMonths } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { sharepointTarget } from "@/lib/sharepoint";
import { Empty, Modal, Section } from "@/components/ui";
import DocLink from "@/components/DocLink";
import PrintButton from "@/components/PrintButton";
import ComplianceVerification from "@/components/ComplianceVerification";
import type { Market } from "@/lib/types";

type Doc = { id: string; kind: string; url: string | null; storage_path: string | null; title: string; sharepoint_status: string };
type Ev = { id: string; market_id: string | null; title: string; starts_on: string; status: "open" | "in_progress" | "filed" | "not_required"; filed_on: string | null;
  filed_by: string | null; reference: string | null; document_id: string | null; action_id: string | null; notes: string | null;
  obligations: { stream: string; entity: string | null; authority: string | null; evidence: string | null; needs_copy: boolean; owner_text: string | null; needs_verification: boolean; frequency: string; owed_by: string; verified_at: string | null } | null;
  documents: Doc | null;
  suggestion: { url: string; title: string | null; reference: string | null; filed_on: string | null; confidence: string; reason: string } | null };
type Search = { id: string; status: string; checked: number; found: number; notes: string | null; error: string | null; created_at: string };

const STATUS: Record<string, { label: string; cls: string }> = {
  open: { label: "Not started", cls: "text-gray-600" }, in_progress: { label: "In progress", cls: "text-brand-700" },
  filed: { label: "Filed", cls: "text-emerald-700" }, not_required: { label: "Not required", cls: "text-gray-400" },
};
const n0 = (v: number) => Math.round(v).toLocaleString("en-AU");

function useRegisterCounts() {
  return useQuery({
    queryKey: ["register_counts"],
    queryFn: async () => {
      const s = sb();
      const head = { count: "exact" as const, head: true };
      const [cl, clDone, clBlocked, iss, docs, contacts, sched, feeProb, wht, rc, minis] = await Promise.all([
        s.from("checklist_items").select("id", head).neq("status", "na"),
        s.from("checklist_items").select("id", head).eq("status", "done"),
        s.from("checklist_items").select("id", head).eq("status", "blocked"),
        s.from("issues").select("id", head).neq("status", "resolved"),
        s.from("documents").select("id", head),
        s.from("contacts").select("id", head),
        s.from("fee_schedule").select("state,status,pattern").eq("is_current", true),
        s.from("fee_checks").select("id", head).in("status", ["missing", "variance", "overdue"]),
        s.from("wht_items").select("certificate_status,claimed,amount_aud"),
        s.from("recharge_summary").select("unrecovered,aged_60"),
        s.from("minimum_checks").select("status"),
      ]);
      const sc = (sched.data ?? []) as { state: string | null; status: string; pattern: string }[];
      const w = (wht.data ?? []) as { certificate_status: string; claimed: boolean; amount_aud: number }[];
      const r = (rc.data ?? []) as { unrecovered: number; aged_60: number }[];
      return {
        checklist: { total: cl.count ?? 0, done: clDone.count ?? 0, blocked: clBlocked.count ?? 0 },
        issues: iss.count ?? 0, documents: docs.count ?? 0, contacts: contacts.count ?? 0,
        feesToBill: sc.filter((x) => !x.state && x.pattern === "one_off" && ["not_found", "part"].includes(x.status)).length, feeLines: sc.length,
        royaltyProblems: feeProb.count ?? 0,
        whtMissing: w.filter((x) => x.certificate_status !== "received").length, whtTotal: w.length, whtUnclaimed: w.filter((x) => !x.claimed).reduce((a, x) => a + Number(x.amount_aud), 0),
        rechargeOpen: r.reduce((a, x) => a + Number(x.unrecovered), 0), rechargeAged: r.reduce((a, x) => a + Number(x.aged_60), 0),
        minimumsAtRisk: ((minis.data ?? []) as { status: string }[]).filter((x) => ["shortfall", "at_risk"].includes(x.status)).length,
      };
    },
  });
}

export default function RegistersPage() {
  const { data: me } = useMe();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const canWrite = me?.role === "admin" || me?.role === "member";
  const today = format(new Date(), "yyyy-MM-dd");
  const [market, setMarket] = useState("");
  const [stream, setStream] = useState("");
  const [view, setView] = useState<"due" | "past" | "all">("due");
  const [nocopy, setNocopy] = useState(false);
  const [attach, setAttach] = useState<Ev | null>(null);
  const counts = useRegisterCounts();

  const { data: events = [], isLoading } = useQuery({
    queryKey: ["compliance_events"],
    queryFn: async () => (await must(sb().from("events")
      .select("id,market_id,title,starts_on,status,filed_on,filed_by,reference,document_id,action_id,notes,suggestion,obligations!inner(stream,entity,authority,evidence,needs_copy,owner_text,needs_verification,frequency,owed_by,verified_at),documents(id,kind,url,storage_path,title,sharepoint_status)")
      .eq("kind", "deadline").eq("obligations.needs_copy", true)
      .gte("starts_on", format(subMonths(new Date(), 24), "yyyy-MM-dd")).lte("starts_on", format(addDays(new Date(), 400), "yyyy-MM-dd"))
      .order("starts_on"))) as Ev[],
  });

  const rows = useMemo(() => events.filter((e) => {
    if (market && e.market_id !== market && markets.find((m) => m.id === e.market_id)?.parent_id !== market) return false;
    if (stream && e.obligations?.stream !== stream) return false;
    if (nocopy && !(e.status === "filed" && !e.document_id)) return false;
    const done = e.status === "filed" || e.status === "not_required";
    if (view === "due") return (!done && e.starts_on <= format(addDays(new Date(), 90), "yyyy-MM-dd")) || (done && e.filed_on != null && e.filed_on >= format(addDays(new Date(), -14), "yyyy-MM-dd"));
    if (view === "past") return e.starts_on < today;
    return true;
  }), [events, market, stream, view, nocopy, markets, today]);

  const overdue = events.filter((e) => e.starts_on < today && !["filed", "not_required"].includes(e.status));
  const due30 = events.filter((e) => e.starts_on >= today && e.starts_on <= format(addDays(new Date(), 30), "yyyy-MM-dd") && !["filed", "not_required"].includes(e.status));
  const filed = events.filter((e) => e.status === "filed");
  const filedNoCopy = filed.filter((e) => !e.document_id);

  const admin = me?.role === "admin";
  const { data: search } = useQuery({
    queryKey: ["compliance_searches"],
    queryFn: async () => ((await must(sb().from("compliance_searches").select("*").order("created_at", { ascending: false }).limit(1))) as Search[])[0] ?? null,
    refetchInterval: (q) => ((q.state.data as Search | null | undefined)?.status === "running" ? 6000 : false),
  });
  const [wasRunning, setWasRunning] = useState(false);
  if (search?.status === "running" && !wasRunning) setWasRunning(true);
  if (search && search.status !== "running" && wasRunning) { setWasRunning(false); invalidate("compliance_events"); }
  const [findErr, setFindErr] = useState<string | null>(null);
  async function findCopies() {
    setFindErr(null);
    const r = await fetch("/api/compliance/find", { method: "POST" });
    if (!r.ok) setFindErr((await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("compliance_searches");
  }
  async function acceptSuggestion(e: Ev) {
    const sg = e.suggestion!;
    const doc = await must(sb().from("documents").insert({ market_id: e.market_id, title: `${e.title} — due ${format(parseISO(e.starts_on), "d MMM yyyy")}`,
      doc_type: /withholding|S45|1042|CT61/i.test(e.title) ? "declaration" : "filing", version_status: "final", kind: "link", url: sg.url,
      doc_date: sg.filed_on, counterparty: e.obligations?.authority ?? null, notes: sg.title ? `Found by the Hub: ${sg.title}` : null }).select("id").single()) as { id: string };
    await patch(e, { document_id: doc.id, status: "filed", filed_on: e.filed_on ?? sg.filed_on ?? e.starts_on, filed_by: e.filed_by ?? me?.full_name ?? me?.email ?? null,
      reference: e.reference ?? sg.reference, suggestion: null });
    if (e.action_id) await sb().from("document_links").insert({ document_id: doc.id, action_id: e.action_id });
  }

  async function patch(e: Ev, change: Partial<Ev>) {
    await must(sb().from("events").update(change).eq("id", e.id));
    invalidate("compliance_events", "events", "actions", "register_counts");
  }

  const c = counts.data;
  const cards: { title: string; href: string; main: string; sub: string; tone?: string }[] = c ? [
    { title: "Compliance filings", href: "#filings", main: `${overdue.length} overdue`, sub: `${due30.length} due in 30 days · ${filedNoCopy.length} filed without a copy`, tone: overdue.length ? "text-red-600" : "" },
    { title: "Market checklists", href: "/", main: `${c.checklist.total ? Math.round((c.checklist.done / c.checklist.total) * 100) : 0}% done`, sub: `${c.checklist.done} of ${c.checklist.total} items · ${c.checklist.blocked} blocked`, tone: c.checklist.blocked ? "text-amber-700" : "" },
    { title: "Agreement fee register", href: "/fees", main: `${c.feesToBill} to bill`, sub: `${c.feeLines} fees from the signed agreements`, tone: c.feesToBill ? "text-amber-700" : "" },
    { title: "Royalty checks", href: "/fees", main: `${c.royaltyProblems} problem${c.royaltyProblems === 1 ? "" : "s"}`, sub: `monthly, vs partner sales · ${c.minimumsAtRisk} minimums at risk`, tone: c.royaltyProblems ? "text-red-600" : "" },
    { title: "Withholding tax certificates", href: "/fees", main: `${c.whtMissing} of ${c.whtTotal} missing`, sub: `AUD ${n0(c.whtUnclaimed)} not yet claimed (FITO)`, tone: c.whtMissing ? "text-amber-700" : "" },
    { title: "Recharges", href: "/recharges", main: `AUD ${n0(c.rechargeOpen)}`, sub: `not recharged · ${n0(c.rechargeAged)} over 60 days`, tone: c.rechargeAged ? "text-red-600" : "" },
    { title: "Issues log", href: "/issues", main: `${c.issues} open`, sub: "raised by people and the daily checks" },
    { title: "Documents", href: "/documents", main: `${c.documents}`, sub: "agreements, filings, certificates, copies" },
    { title: "Contacts", href: "/contacts", main: `${c.contacts}`, sub: "partners, advisers, banks, authorities" },
  ] : [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Registers</h1>
          <p className="max-w-3xl text-sm text-gray-500">Every tracker in the Hub in one place, and the compliance register: each tax and statutory filing, its status, and a copy of what was filed.</p>
        </div>
        <div className="flex gap-2"><a href="/api/registers/export" className="btn-ghost no-print">Download for advisers (Excel)</a><PrintButton /></div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {cards.map((k) => (
          <Link key={k.title} href={k.href} className="card block p-4 hover:border-brand-300">
            <div className="text-xs font-semibold uppercase text-gray-500">{k.title}</div>
            <div className={`mt-1 text-xl font-bold ${k.tone ?? ""}`}>{k.main}</div>
            <div className="text-[11px] text-gray-500">{k.sub}</div>
          </Link>
        ))}
      </div>

      <div id="verify" className="no-print">
        <Section title="Are the deadlines right? Checked against the official rules">
          <ComplianceVerification />
        </Section>
      </div>

      <div id="filings">
        <Section title="Compliance filings register">
          <div className="no-print mb-3 flex flex-wrap items-center gap-2 text-xs">
            <select value={market} onChange={(e) => setMarket(e.target.value)} className="input py-1 text-xs">
              <option value="">All markets</option>{markets.filter((m) => m.confirmed).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
            <select value={stream} onChange={(e) => setStream(e.target.value)} className="input py-1 text-xs">
              <option value="">Tax, statutory and accounting</option><option value="tax">Tax</option><option value="statutory">Statutory &amp; controls</option><option value="accounting">Accounting &amp; audit</option>
            </select>
            {([["due", "Overdue and next 90 days"], ["past", "Past deadlines"], ["all", "Everything"]] as const).map(([v, l]) => (
              <button key={v} onClick={() => setView(v)} className={view === v ? "btn-primary py-0.5 text-[11px]" : "btn-ghost py-0.5 text-[11px]"}>{l}</button>))}
            <label className="ml-2 flex items-center gap-1"><input type="checkbox" checked={nocopy} onChange={(e) => setNocopy(e.target.checked)} /> Filed without a copy only</label>
            <span className="ml-auto text-gray-500">{filed.length} filed, {filed.length - filedNoCopy.length} with a copy on file</span>
            {admin && <button onClick={findCopies} disabled={search?.status === "running"} className="btn-primary py-1 text-[11px]">{search?.status === "running" ? "Searching SharePoint… (2–5 min)" : "Find copies in SharePoint"}</button>}
          </div>
          <div className="no-print -mt-2 mb-2 text-right text-[11px] text-gray-500">
            {findErr && <span className="text-red-600">{findErr}</span>}
            {search && search.status !== "running" && !findErr && <>Last search {new Date(search.created_at).toLocaleDateString("en-AU")}: {search.status === "failed" ? `failed (${search.error})` : `checked ${search.checked}, ${search.found} cop${search.found === 1 ? "y" : "ies"} suggested`}</>}
          </div>
          {isLoading ? <p className="text-sm text-gray-400">Loading…</p> : rows.length === 0 ? <Empty>Nothing in this view.</Empty> : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead><tr className="text-left text-gray-500"><th className="py-1">Due</th><th>Market / entity</th><th>Filing</th><th>Owner</th><th>Status</th><th>Filed</th><th>Reference</th><th>Copy</th></tr></thead>
                <tbody className="divide-y divide-gray-100">{rows.map((e) => {
                  const m = markets.find((x) => x.id === e.market_id);
                  const late = e.starts_on < today && !["filed", "not_required"].includes(e.status);
                  const o = e.obligations;
                  return (
                    <Fragment key={e.id}>
                    <tr className="align-top">
                      <td className={`whitespace-nowrap py-1.5 ${late ? "font-semibold text-red-600" : ""}`}>{format(parseISO(e.starts_on), "d MMM yyyy")}{late && <div className="text-[10px]">overdue</div>}</td>
                      <td>{m?.name ?? "Group"}{o?.entity && <div className="text-[10px] text-gray-500">{o.entity}</div>}</td>
                      <td className="max-w-xs">{e.title}<div className="text-[10px] text-gray-500">{[o?.authority, o?.evidence && `keep: ${o.evidence}`].filter(Boolean).join(" · ")}{o?.owed_by === "partner" && <span className="ml-1 text-brand-700">owed to us by the partner</span>}{o?.needs_verification ? <span className="ml-1 text-amber-700">date to confirm</span> : o?.verified_at ? <span className="ml-1 text-emerald-700">✓ date verified</span> : null}</div></td>
                      <td className="whitespace-nowrap">{o?.owner_text ?? "—"}</td>
                      <td>{canWrite ? (
                        <select value={e.status} onChange={(x) => patch(e, { status: x.target.value as Ev["status"], ...(x.target.value === "filed" && !e.filed_on ? { filed_on: today, filed_by: me?.full_name ?? me?.email ?? null } : {}) })}
                          className={`input py-0.5 text-[11px] ${STATUS[e.status].cls}`}>
                          {Object.entries(STATUS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
                        </select>) : <span className={STATUS[e.status].cls}>{STATUS[e.status].label}</span>}</td>
                      <td className="whitespace-nowrap">{e.filed_on ? format(parseISO(e.filed_on), "d MMM yy") : "—"}{e.filed_by && <div className="text-[10px] text-gray-500">{e.filed_by}</div>}</td>
                      <td>{canWrite ? <input defaultValue={e.reference ?? ""} onBlur={(x) => x.target.value !== (e.reference ?? "") && patch(e, { reference: x.target.value || null })} placeholder="ack / receipt no." className="input w-28 py-0.5 text-[11px]" /> : e.reference ?? "—"}</td>
                      <td className="max-w-[12rem]">{e.documents ? <div className="flex items-center gap-1"><span>📎</span><DocLink doc={e.documents} /></div>
                        : e.status === "filed" ? <span className="text-amber-700">No copy{canWrite && <> · <button onClick={() => setAttach(e)} className="underline">attach</button></>}</span>
                        : canWrite && e.status !== "not_required" ? <button onClick={() => setAttach(e)} className="text-brand-700 underline">Attach copy</button> : "—"}</td>
                    </tr>
                    {e.suggestion && !e.document_id && (
                      <tr className="bg-brand-50/40"><td colSpan={8} className="px-2 py-1.5">
                        <span className="mr-2 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-brand-700">Found ({e.suggestion.confidence})</span>
                        <a href={e.suggestion.url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{e.suggestion.title ?? "Open"}</a>
                        <span className="ml-2 text-gray-600">{e.suggestion.reason}</span>
                        {canWrite && <span className="ml-3 inline-flex gap-1">
                          <button onClick={() => acceptSuggestion(e)} className="btn-primary py-0 text-[11px]">Use as the copy</button>
                          <button onClick={() => patch(e, { suggestion: null })} className="btn-ghost py-0 text-[11px]">Not it</button>
                        </span>}
                      </td></tr>
                    )}
                    </Fragment>
                  );
                })}</tbody>
              </table>
            </div>
          )}
          <p className="mt-2 text-[11px] text-gray-400">Deadlines come from each market&rsquo;s obligations and roll forward automatically. Marking one filed also completes its action (and the other way round). Attached copies are stored in the Hub and filed into the market&rsquo;s SharePoint folder (3 Corporate and company docs/Filings/&lt;year&gt;) within 15 minutes. Dates marked &ldquo;to confirm&rdquo; came from the tax plan and have not yet been checked against the official rules (see above).</p>
        </Section>
      </div>
      {attach && <AttachCopy ev={attach} market={markets.find((m) => m.id === attach.market_id)} onClose={() => setAttach(null)} onDone={() => { setAttach(null); invalidate("compliance_events", "docs", "register_counts"); }} />}
    </div>
  );
}

function AttachCopy({ ev, market, onClose, onDone }: { ev: Ev; market: Market | undefined; onClose: () => void; onDone: () => void }) {
  const { data: me } = useMe();
  const [mode, setMode] = useState<"file" | "link">("file");
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [docType, setDocType] = useState(/withholding|S45|1042|CT61/i.test(ev.title) ? "declaration" : "filing");
  const [filedOn, setFiledOn] = useState(ev.filed_on ?? format(new Date(), "yyyy-MM-dd"));
  const [reference, setReference] = useState(ev.reference ?? "");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setErr(null);
    try {
      const title = `${ev.title} — due ${format(parseISO(ev.starts_on), "d MMM yyyy")}`;
      const base = { title, market_id: ev.market_id, doc_type: docType, version_status: "final", doc_date: filedOn, counterparty: ev.obligations?.authority ?? null,
        notes: reference ? `Reference ${reference}` : null };
      let docId: string;
      if (mode === "link") {
        if (!/^https:\/\//i.test(url)) throw new Error("Links must start with https://");
        const d = await must(sb().from("documents").insert({ ...base, kind: "link", url }).select("id").single()) as { id: string };
        docId = d.id;
      } else {
        if (!file) throw new Error("Choose a file");
        if (file.size > 50 * 1024 * 1024) throw new Error("Files over 50 MB: put them in SharePoint and add a link instead.");
        const safe = file.name.replace(/[^\w.\- ()]/g, "_");
        const path = `${market?.code ?? "GROUP"}/${crypto.randomUUID()}/${safe}`;
        const up = await sb().storage.from("intl-docs").upload(path, file, { contentType: file.type || undefined });
        if (up.error) throw new Error(up.error.message);
        const folder = market?.sharepoint_folder ? `${sharepointTarget(market, "filing", "final")}/Filings/${ev.starts_on.slice(0, 4)}` : sharepointTarget(market, "filing", "final");
        const d = await must(sb().from("documents").insert({ ...base, kind: "file", storage_path: path, sharepoint_path: `${folder}/${safe}`, sharepoint_status: "pending" }).select("id").single()) as { id: string };
        docId = d.id;
      }
      await must(sb().from("events").update({ document_id: docId, status: "filed", filed_on: filedOn, filed_by: ev.filed_by ?? me?.full_name ?? me?.email ?? null, reference: reference || null }).eq("id", ev.id));
      if (ev.action_id) await sb().from("document_links").insert({ document_id: docId, action_id: ev.action_id });
      onDone();
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
      setBusy(false);
    }
  }

  return (
    <Modal title="Attach a copy of the filing" onClose={onClose}>
      <form onSubmit={save} className="space-y-3 text-sm">
        <p className="text-xs text-gray-600"><b>{ev.title}</b> · due {format(parseISO(ev.starts_on), "d MMM yyyy")}{ev.obligations?.evidence ? ` · keep: ${ev.obligations.evidence}` : ""}</p>
        <div className="flex gap-2">
          <button type="button" onClick={() => setMode("file")} className={mode === "file" ? "btn-primary" : "btn-ghost"}>Upload the file</button>
          <button type="button" onClick={() => setMode("link")} className={mode === "link" ? "btn-primary" : "btn-ghost"}>Link to SharePoint</button>
        </div>
        {mode === "file" ? <input type="file" onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="block w-full text-sm" />
          : <input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://embraceyochi.sharepoint.com/…" className="input" />}
        <div className="grid grid-cols-3 gap-2">
          <select value={docType} onChange={(e) => setDocType(e.target.value)} className="input">
            <option value="filing">Filing / return</option><option value="declaration">Declaration (e.g. WHT)</option><option value="certificate">Certificate / receipt</option>
          </select>
          <input type="date" value={filedOn} onChange={(e) => setFiledOn(e.target.value)} className="input" />
          <input value={reference} onChange={(e) => setReference(e.target.value)} placeholder="Reference" className="input" />
        </div>
        {err && <p className="text-red-600">{err}</p>}
        <div className="flex justify-end gap-2"><button type="button" onClick={onClose} className="btn-ghost">Cancel</button><button disabled={busy} className="btn-primary">{busy ? "Saving…" : "Save and mark filed"}</button></div>
      </form>
    </Modal>
  );
}

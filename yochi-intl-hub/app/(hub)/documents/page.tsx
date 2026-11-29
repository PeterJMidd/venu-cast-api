"use client";

import { useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { sb } from "@/lib/supabase/client";
import { must, useDocs, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import { sharepointTarget } from "@/lib/sharepoint";
import DocLink from "@/components/DocLink";
import SourceSync from "@/components/SourceSync";
import { Empty, Modal, Section } from "@/components/ui";

const TYPES = ["agreement", "invoice", "approval", "filing", "certificate", "declaration", "due_diligence", "bank", "board", "corporate", "plan", "correspondence", "other"];
const label = (t: string) => t.replace("_", " ").replace(/^./, (c) => c.toUpperCase());

export default function DocumentsPage() {
  const params = useSearchParams();
  const { data: me } = useMe();
  const { data: docs = [] } = useDocs();
  const { data: markets = [] } = useMarkets();
  const [q, setQ] = useState("");
  const [market, setMarket] = useState(params.get("market") ?? "");
  const [type, setType] = useState("");
  const [adding, setAdding] = useState(false);
  const canEdit = me?.role === "admin" || me?.role === "member";

  const list = useMemo(() => {
    const term = q.trim().toLowerCase();
    const mid = markets.find((m) => m.code === market)?.id;
    return docs.filter((d) =>
      (!market || (market === "group" ? !d.market_id : d.market_id === mid)) &&
      (!type || d.doc_type === type) &&
      (!term || `${d.title} ${d.counterparty ?? ""} ${d.notes ?? ""}`.toLowerCase().includes(term)));
  }, [docs, q, market, type, markets]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Documents</h1>
          <p className="text-sm text-gray-500">Agreements, invoices, approvals and filings for every market — links to SharePoint, plus copies uploaded here (filed into the matching SharePoint folder automatically).</p>
        </div>
        {canEdit && <button onClick={() => setAdding(true)} className="btn-primary">+ Add document</button>}
      </div>
      <div className="card grid gap-2 p-3 md:grid-cols-4">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search titles, counterparties, notes…" className="input md:col-span-2" />
        <select value={market} onChange={(e) => setMarket(e.target.value)} className="input">
          <option value="">All markets</option><option value="group">Group-wide</option>
          {markets.map((m) => <option key={m.id} value={m.code}>{m.name}</option>)}
        </select>
        <select value={type} onChange={(e) => setType(e.target.value)} className="input">
          <option value="">All types</option>{TYPES.map((t) => <option key={t} value={t}>{label(t)}</option>)}
        </select>
      </div>
      <Section title="SharePoint: 1.International Confidential, kept in step">
        <SourceSync />
      </Section>

      <Section title={`${list.length} document${list.length === 1 ? "" : "s"}`}>
        {list.length === 0 ? <Empty>No documents match.</Empty> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-[11px] uppercase text-gray-500">
                <th className="py-1">Document</th><th>Market</th><th>Type</th><th>Version</th><th>Date</th><th>SharePoint</th></tr></thead>
              <tbody className="divide-y divide-gray-100">
                {list.map((d) => (
                  <tr key={d.id}>
                    <td className="max-w-md py-2"><div className="flex"><DocLink doc={d} /></div>
                      {d.counterparty && <div className="text-[11px] text-gray-500">{d.counterparty}</div>}</td>
                    <td className="text-xs">{markets.find((m) => m.id === d.market_id)?.name ?? "Group-wide"}</td>
                    <td className="text-xs">{label(d.doc_type)}</td>
                    <td className="text-xs capitalize">{d.version_status}</td>
                    <td className="text-xs">{fmtDate(d.doc_date ?? d.created_at.slice(0, 10))}</td>
                    <td className="text-[11px]">
                      {d.kind === "link" ? <span className="text-gray-400">link</span>
                        : d.sharepoint_status === "filed" ? <span className="text-emerald-600">filed</span>
                        : d.sharepoint_status === "pending" ? <span className="text-amber-600">filing…</span>
                        : <span className="text-gray-400">{d.sharepoint_status}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
      {adding && <AddDoc onClose={() => setAdding(false)} />}
    </div>
  );
}

function AddDoc({ onClose }: { onClose: () => void }) {
  const { data: markets = [] } = useMarkets();
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const [mode, setMode] = useState<"link" | "file">("file");
  const [f, setF] = useState({ title: "", url: "", market_id: "", doc_type: "agreement", version_status: "final", doc_date: "", counterparty: "", notes: "", restricted: false });
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const market = markets.find((m) => m.id === f.market_id);
  const target = sharepointTarget(market, f.doc_type, f.version_status);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    try {
      const base = {
        title: f.title || file?.name || "Untitled", market_id: f.market_id || null, doc_type: f.doc_type,
        version_status: f.version_status, doc_date: f.doc_date || null, counterparty: f.counterparty || null,
        notes: f.notes || null, restricted: me?.role === "admin" ? f.restricted : false,
      };
      if (mode === "link") {
        if (!/^https?:\/\//i.test(f.url)) throw new Error("Links must start with https://");
        await must(sb().from("documents").insert({ ...base, kind: "link", url: f.url }));
      } else {
        if (!file) throw new Error("Choose a file");
        if (file.size > 50 * 1024 * 1024) throw new Error("Files over 50 MB: put them in SharePoint and add a link instead.");
        const safe = file.name.replace(/[^\w.\- ()]/g, "_");
        const path = `${market?.code ?? "GROUP"}/${crypto.randomUUID()}/${safe}`;
        const up = await sb().storage.from("intl-docs").upload(path, file, { contentType: file.type || undefined });
        if (up.error) throw new Error(up.error.message);
        await must(sb().from("documents").insert({
          ...base, kind: "file", storage_path: path, sharepoint_path: `${target}/${safe}`, sharepoint_status: "pending",
        }));
      }
      await invalidate("docs");
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <Modal title="Add a document" onClose={onClose}>
      <form onSubmit={save} className="space-y-3">
        <div className="flex gap-2 text-sm">
          <button type="button" onClick={() => setMode("file")} className={mode === "file" ? "btn-primary" : "btn-ghost"}>Upload a file</button>
          <button type="button" onClick={() => setMode("link")} className={mode === "link" ? "btn-primary" : "btn-ghost"}>Link to SharePoint</button>
        </div>
        {mode === "file"
          ? <input type="file" onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="block w-full text-sm" />
          : <input value={f.url} onChange={(e) => setF({ ...f, url: e.target.value })} placeholder="https://embraceyochi.sharepoint.com/…" className="input" />}
        <input value={f.title} onChange={(e) => setF({ ...f, title: e.target.value })} placeholder="Title (defaults to the file name)" className="input" />
        <div className="grid grid-cols-2 gap-3">
          <select value={f.market_id} onChange={(e) => setF({ ...f, market_id: e.target.value })} className="input">
            <option value="">Group-wide</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
          <select value={f.doc_type} onChange={(e) => setF({ ...f, doc_type: e.target.value })} className="input">
            {TYPES.map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
          <select value={f.version_status} onChange={(e) => setF({ ...f, version_status: e.target.value })} className="input">
            <option value="draft">Draft</option><option value="executed">Executed / signed</option><option value="final">Final</option><option value="superseded">Superseded</option>
          </select>
          <input type="date" value={f.doc_date} onChange={(e) => setF({ ...f, doc_date: e.target.value })} className="input" />
          <input value={f.counterparty} onChange={(e) => setF({ ...f, counterparty: e.target.value })} placeholder="Counterparty" className="input col-span-2" />
        </div>
        <textarea rows={2} value={f.notes} onChange={(e) => setF({ ...f, notes: e.target.value })} placeholder="Notes" className="input" />
        {me?.role === "admin" && (
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.restricted} onChange={(e) => setF({ ...f, restricted: e.target.checked })} /> Restricted (admins only)</label>
        )}
        {mode === "file" && <p className="text-[11px] text-gray-500">Will be filed to SharePoint: <code>1.International Confidential/{target}</code></p>}
        {err && <p className="text-sm text-red-600">{err}</p>}
        <div className="flex justify-end gap-2"><button type="button" onClick={onClose} className="btn-ghost">Cancel</button>
          <button disabled={busy} className="btn-primary">{busy ? "Saving…" : "Save"}</button></div>
      </form>
    </Modal>
  );
}

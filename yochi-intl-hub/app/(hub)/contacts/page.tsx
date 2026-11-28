"use client";

// Contacts by country, then by type of firm (legal and counsel, tax, accounting,
// audit, partners, banks, consultants, suppliers), each firm with what it does,
// fees billed (from Xero), how often we hear from it, and its people.
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useContacts, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import type { Contact } from "@/lib/types";
import { Empty, Modal } from "@/components/ui";

const TYPES: Record<string, string> = {
  adviser_tax: "Tax adviser", adviser_legal: "Lawyer", accountant: "Accountant", auditor: "Auditor", bank: "Bank",
  partner: "Partner", landlord: "Landlord", government: "Government", consultant: "Consultant", internal: "Yo-Chi team", other: "Other",
};
const CATS: [string, string][] = [
  ["legal", "Legal and counsel"], ["tax", "Tax advisers"], ["accounting", "Accountants and company secretaries"], ["audit", "Auditors"],
  ["partner", "Partners"], ["bank", "Banks"], ["government", "Registered agents and government"], ["consultant", "Consultants and design"],
  ["supplier", "Suppliers and logistics"], ["internal", "Yo-Chi and ETC"],
];
const COUNTRY_ORDER = ["USA", "United Kingdom", "Singapore", "Malaysia", "Thailand", "Hong Kong", "GCC / Middle East", "Australia"];

type Firm = { id: string; name: string; category: string; country: string; markets: string[]; handles: string | null; website: string | null;
  email_domains: string[]; xero_names: string[]; fee_terms: string | null; notes: string | null; fees_intl: number; fees_fy26: number; fees_fy27: number;
  fees_total: number; invoices: number; last_invoice: string | null; fees_by_entity: Record<string, number>; emails_30d: number; emails_90d: number;
  emails_total: number; last_email: string | null; refreshed_at: string | null };
type Row = Contact & { contact_markets: { market_id: string }[]; firm_id?: string | null; emails_90d?: number };

const aud = (v: number) => (v ? `A$${Math.round(v).toLocaleString("en-AU")}` : "—");

export default function ContactsPage() {
  const { data: me } = useMe();
  const { data: contacts = [] } = useContacts();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const { data: firms = [] } = useQuery({
    queryKey: ["firms"],
    queryFn: async () => (await must(sb().from("firms").select("*").order("fees_intl", { ascending: false }))) as Firm[],
  });
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");
  const [country, setCountry] = useState("");
  const [showSuppliers, setShowSuppliers] = useState(false);
  const [edit, setEdit] = useState<Partial<Row> | null>(null);
  const [editFirm, setEditFirm] = useState<Partial<Firm> | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const people = contacts as Row[];
  const t = q.trim().toLowerCase();
  const peopleOf = (f: Firm) => people.filter((c) => c.firm_id === f.id);
  const match = (f: Firm) => (!cat || f.category === cat) && (!country || f.country === country) && (showSuppliers || cat === "supplier" || f.category !== "supplier") &&
    (!t || `${f.name} ${f.handles ?? ""} ${f.markets.join(" ")} ${peopleOf(f).map((c) => `${c.full_name} ${c.email ?? ""} ${c.role_title ?? ""}`).join(" ")}`.toLowerCase().includes(t));
  const shown = firms.filter(match);
  const countries = useMemo(() => [...new Set(firms.map((f) => f.country))].sort((a, b) =>
    (COUNTRY_ORDER.indexOf(a) + 1 || 99) - (COUNTRY_ORDER.indexOf(b) + 1 || 99) || a.localeCompare(b)), [firms]);
  const loose = people.filter((c) => !c.firm_id && (!t || `${c.full_name} ${c.organisation ?? ""} ${c.email ?? ""}`.toLowerCase().includes(t)) && !cat && !country);
  const totalIntl = firms.filter((f) => f.category !== "internal").reduce((a, f) => a + Number(f.fees_intl), 0);
  const lastRefresh = firms.reduce((a, f) => (f.refreshed_at && f.refreshed_at > a ? f.refreshed_at : a), "");

  async function refresh() {
    setBusy(true); setMsg(null);
    const r = await fetch("/api/admin/firms", { method: "POST" });
    setBusy(false);
    setMsg(r.ok ? "Fees and email counts refreshed." : (await r.json().catch(() => ({}))).error ?? `Error ${r.status}`);
    invalidate("firms", "contacts");
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Contacts</h1>
          <p className="max-w-3xl text-sm text-gray-500">Every firm and person we work with internationally, grouped by country and type: what they do for us, fees billed (Xero, AUD ex GST, since Jan 2025), how often we hear from them, and how to reach them.</p>
        </div>
        <div className="flex flex-wrap items-start gap-2">
          {canEdit && <button onClick={refresh} disabled={busy} className="btn-ghost">{busy ? "Refreshing…" : "Refresh fees and emails"}</button>}
          {canEdit && <button onClick={() => setEditFirm({ category: "legal", country: "USA", markets: [], email_domains: [], xero_names: [] })} className="btn-ghost">+ Add firm</button>}
          {canEdit && <button onClick={() => setEdit({ contact_type: "adviser_legal", contact_markets: [] })} className="btn-primary">+ Add person</button>}
        </div>
      </div>

      <div className="grid gap-3 md:grid-cols-4">
        {[["Firms", String(firms.filter((f) => f.category !== "supplier").length), "excluding suppliers"],
          ["People", String(people.filter((c) => c.approved).length), `${people.filter((c) => !c.approved).length} suggested from email`],
          ["International fees since Jan 2025", aud(totalIntl), "advisers, consultants and suppliers, AUD ex GST"],
          ["Emails from them, last 90 days", String(firms.reduce((a, f) => a + f.emails_90d, 0)), lastRefresh ? `refreshed ${new Date(lastRefresh).toLocaleDateString("en-AU")}` : "not refreshed yet"]].map(([l, v, s]) => (
          <div key={l} className="card p-4"><div className="text-xs font-semibold uppercase text-gray-500">{l}</div><div className="mt-1 text-2xl font-bold">{v}</div><div className="text-[11px] text-gray-500">{s}</div></div>
        ))}
      </div>
      {msg && <p className="text-sm text-gray-600">{msg}</p>}

      <div className="card flex flex-wrap items-center gap-2 p-3 text-sm">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search firm, person, email, what they handle…" className="input min-w-[16rem] flex-1" />
        <select value={country} onChange={(e) => setCountry(e.target.value)} className="input w-auto"><option value="">All countries</option>{countries.map((c) => <option key={c}>{c}</option>)}</select>
        <select value={cat} onChange={(e) => setCat(e.target.value)} className="input w-auto"><option value="">All types</option>{CATS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={showSuppliers} onChange={(e) => setShowSuppliers(e.target.checked)} /> Include suppliers</label>
      </div>

      {countries.filter((c) => shown.some((f) => f.country === c)).map((c) => {
        const inC = shown.filter((f) => f.country === c);
        return (
          <section key={c} className="card p-4">
            <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-lg font-bold">{c}</h2>
              <span className="text-xs text-gray-500">{inC.length} firms · {inC.reduce((a, f) => a + peopleOf(f).length, 0)} people · international fees {aud(inC.reduce((a, f) => a + f.fees_intl, 0))}</span>
            </div>
            {CATS.filter(([k]) => inC.some((f) => f.category === k)).map(([k, label]) => (
              <div key={k} className="mb-3">
                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{label}</div>
                <div className="grid gap-3 lg:grid-cols-2">
                  {inC.filter((f) => f.category === k).map((f) => <FirmCard key={f.id} f={f} people={peopleOf(f)} canEdit={canEdit} onEdit={() => setEditFirm(f)} onPerson={(p) => setEdit(p)} />)}
                </div>
              </div>
            ))}
          </section>
        );
      })}
      {shown.length === 0 && <Empty>No firms match.</Empty>}

      {loose.length > 0 && (
        <section className="card p-4">
          <h2 className="mb-2 text-lg font-bold">Other people (not linked to a firm)</h2>
          <ul className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">{loose.map((c) => (
            <li key={c.id} onClick={() => canEdit && setEdit(c)} className={`rounded border border-gray-200 p-2 text-xs ${canEdit ? "cursor-pointer hover:border-brand-500" : ""}`}>
              <div className="font-semibold">{c.full_name}</div><div className="text-gray-500">{[c.role_title, c.organisation].filter(Boolean).join(" · ")}</div>
              {c.email && <div className="text-brand-700">{c.email}</div>}
              {!c.approved && <div className="font-semibold text-amber-600">Suggested from email, awaiting approval</div>}
            </li>
          ))}</ul>
        </section>
      )}
      {edit && <ContactModal contact={edit} firms={firms} onClose={() => setEdit(null)} />}
      {editFirm && <FirmModal firm={editFirm} onClose={() => setEditFirm(null)} />}
    </div>
  );
}

function FirmCard({ f, people, canEdit, onEdit, onPerson }: { f: Firm; people: Row[]; canEdit: boolean; onEdit: () => void; onPerson: (p: Row) => void }) {
  const foreign = Object.entries(f.fees_by_entity ?? {}).filter(([k]) => !k.endsWith("(AUD)"));
  return (
    <div className="rounded-lg border border-gray-200 p-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="font-semibold">{f.website ? <a href={f.website} target="_blank" rel="noreferrer" className="hover:underline">{f.name}</a> : f.name}</div>
          {f.markets.length > 0 && <div className="mt-0.5 flex flex-wrap gap-1">{f.markets.map((m) => <span key={m} className="rounded-full bg-brand-50 px-1.5 text-[10px] text-brand-700">{m}</span>)}</div>}
        </div>
        {canEdit && <button onClick={onEdit} className="text-[11px] text-brand-700 underline">Edit</button>}
      </div>
      {f.handles && <p className="mt-1 text-xs text-gray-700">{f.handles}</p>}
      <div className="mt-2 grid grid-cols-3 gap-2 rounded bg-gray-50 p-2 text-[11px]">
        <div><div className="text-gray-500">International fees</div><div className="font-semibold">{aud(f.fees_intl)}</div></div>
        <div><div className="text-gray-500">All work FY27 / FY26</div><div>{aud(f.fees_fy27)} / {aud(f.fees_fy26)}</div></div>
        <div><div className="text-gray-500">Invoices · last</div><div>{f.invoices || "—"}{f.last_invoice ? ` · ${fmtDate(f.last_invoice)}` : ""}</div></div>
        <div className="col-span-3 text-gray-500">
          Emails from them: <b className="text-gray-800">{f.emails_30d}</b> in 30 days, <b className="text-gray-800">{f.emails_90d}</b> in 90 days{f.last_email ? `, last ${fmtDate(f.last_email)}` : ""}
          {foreign.length > 0 && <> · Also billed to {foreign.map(([k, v]) => `${k} ${Math.round(v).toLocaleString("en-AU")}`).join(", ")}</>}
        </div>
      </div>
      {f.fee_terms && <p className="mt-1 text-[11px] text-gray-600"><b>Fees quoted:</b> {f.fee_terms}</p>}
      {f.notes && <p className="mt-1 text-[11px] text-gray-500">{f.notes}</p>}
      {people.length > 0 && (
        <ul className="mt-2 divide-y divide-gray-100 text-xs">{people.map((c) => (
          <li key={c.id} onClick={() => canEdit && onPerson(c)} className={`flex flex-wrap items-baseline gap-x-2 py-1 ${canEdit ? "cursor-pointer hover:bg-gray-50" : ""}`}>
            <span className="font-medium">{c.full_name}</span>
            {c.role_title && <span className="text-gray-500">{c.role_title}</span>}
            {c.email && <a onClick={(e) => e.stopPropagation()} href={`mailto:${c.email}`} className="text-brand-700">{c.email}</a>}
            {c.phone && <span>{c.phone}</span>}
            <span className="ml-auto text-[10px] text-gray-400">{c.emails_90d ? `${c.emails_90d} emails / 90d · ` : ""}{c.last_contacted ? `last ${fmtDate(c.last_contacted)}` : ""}{!c.approved ? " · suggested" : ""}</span>
          </li>
        ))}</ul>
      )}
    </div>
  );
}

function FirmModal({ firm, onClose }: { firm: Partial<Firm>; onClose: () => void }) {
  const invalidate = useInvalidate();
  const [f, setF] = useState<Partial<Firm>>(firm);
  const [err, setErr] = useState<string | null>(null);
  const list = (v: string) => v.split(",").map((x) => x.trim()).filter(Boolean);
  async function save(e: React.FormEvent) {
    e.preventDefault();
    try {
      const row = { name: f.name, category: f.category, country: f.country, markets: f.markets ?? [], handles: f.handles || null, website: f.website || null,
        email_domains: f.email_domains ?? [], xero_names: f.xero_names ?? [], fee_terms: f.fee_terms || null, notes: f.notes || null };
      if (f.id) await must(sb().from("firms").update(row).eq("id", f.id));
      else await must(sb().from("firms").insert(row));
      await invalidate("firms");
      onClose();
    } catch (x) { setErr(x instanceof Error ? x.message : String(x)); }
  }
  return (
    <Modal title={f.id ? f.name ?? "Firm" : "Add a firm"} onClose={onClose}>
      <form onSubmit={save} className="space-y-2 text-sm">
        <div className="grid grid-cols-2 gap-2">
          <input required value={f.name ?? ""} onChange={(e) => setF({ ...f, name: e.target.value })} placeholder="Firm name" className="input" />
          <select value={f.category} onChange={(e) => setF({ ...f, category: e.target.value })} className="input">{CATS.map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
          <input required value={f.country ?? ""} onChange={(e) => setF({ ...f, country: e.target.value })} placeholder="Country (e.g. USA)" className="input" />
          <input value={(f.markets ?? []).join(", ")} onChange={(e) => setF({ ...f, markets: list(e.target.value) })} placeholder="Markets (e.g. US-TX, US-FL)" className="input" />
          <input value={f.website ?? ""} onChange={(e) => setF({ ...f, website: e.target.value })} placeholder="Website" className="input" />
          <input value={(f.email_domains ?? []).join(", ")} onChange={(e) => setF({ ...f, email_domains: list(e.target.value) })} placeholder="Email domains (for counts)" className="input" />
          <input value={(f.xero_names ?? []).join(", ")} onChange={(e) => setF({ ...f, xero_names: list(e.target.value) })} placeholder="Supplier name(s) in Xero (for fees)" className="input col-span-2" />
        </div>
        <textarea rows={2} value={f.handles ?? ""} onChange={(e) => setF({ ...f, handles: e.target.value })} placeholder="What they do for us" className="input" />
        <textarea rows={2} value={f.fee_terms ?? ""} onChange={(e) => setF({ ...f, fee_terms: e.target.value })} placeholder="Fees quoted / engagement terms" className="input" />
        <textarea rows={2} value={f.notes ?? ""} onChange={(e) => setF({ ...f, notes: e.target.value })} placeholder="Notes" className="input" />
        {err && <p className="text-red-600">{err}</p>}
        <div className="flex justify-end gap-2"><button type="button" onClick={onClose} className="btn-ghost">Cancel</button><button className="btn-primary">Save</button></div>
      </form>
    </Modal>
  );
}

function ContactModal({ contact, firms, onClose }: { contact: Partial<Row>; firms: Firm[]; onClose: () => void }) {
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [f, setF] = useState<Partial<Row>>(contact);
  const [mk, setMk] = useState<string[]>(contact.contact_markets?.map((x) => x.market_id) ?? []);
  const [err, setErr] = useState<string | null>(null);
  const set = (k: keyof Row, v: unknown) => setF({ ...f, [k]: v });

  async function save(e: React.FormEvent) {
    e.preventDefault();
    try {
      const firm = firms.find((x) => x.id === f.firm_id);
      const row = {
        full_name: f.full_name, organisation: firm?.name ?? f.organisation ?? null, role_title: f.role_title ?? null, firm_id: f.firm_id || null,
        contact_type: f.contact_type, email: f.email ?? null, phone: f.phone ?? null, country: f.country ?? firm?.country ?? null,
        handles: f.handles ?? null, notes: f.notes ?? null, last_contacted: f.last_contacted || null, approved: true,
      };
      const id = f.id ?? (await must(sb().from("contacts").insert(row).select("id").single()) as { id: string }).id;
      if (f.id) await must(sb().from("contacts").update(row).eq("id", id));
      await must(sb().from("contact_markets").delete().eq("contact_id", id));
      if (mk.length) await must(sb().from("contact_markets").insert(mk.map((market_id) => ({ contact_id: id, market_id }))));
      await invalidate("contacts");
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <Modal title={f.id ? "Contact" : "Add a person"} onClose={onClose}>
      <form onSubmit={save} className="space-y-3">
        <div className="grid grid-cols-2 gap-3">
          <input required value={f.full_name ?? ""} onChange={(e) => set("full_name", e.target.value)} placeholder="Name" className="input" />
          <select value={f.firm_id ?? ""} onChange={(e) => set("firm_id", e.target.value)} className="input">
            <option value="">No firm</option>{[...firms].sort((a, b) => a.name.localeCompare(b.name)).map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
          </select>
          <input value={f.role_title ?? ""} onChange={(e) => set("role_title", e.target.value)} placeholder="Role" className="input" />
          <select value={f.contact_type} onChange={(e) => set("contact_type", e.target.value)} className="input">
            {Object.entries(TYPES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <input type="email" value={f.email ?? ""} onChange={(e) => set("email", e.target.value)} placeholder="Email" className="input" />
          <input value={f.phone ?? ""} onChange={(e) => set("phone", e.target.value)} placeholder="Phone" className="input" />
          <input value={f.country ?? ""} onChange={(e) => set("country", e.target.value)} placeholder="Country" className="input" />
          <input type="date" value={f.last_contacted ?? ""} onChange={(e) => set("last_contacted", e.target.value)} className="input" />
        </div>
        <textarea rows={2} value={f.handles ?? ""} onChange={(e) => set("handles", e.target.value)} placeholder="What they handle for us" className="input" />
        <textarea rows={2} value={f.notes ?? ""} onChange={(e) => set("notes", e.target.value)} placeholder="Notes (how to engage, response times)" className="input" />
        <div>
          <span className="label">Markets</span>
          <div className="flex flex-wrap gap-1">
            {markets.map((m) => (
              <button type="button" key={m.id} onClick={() => setMk(mk.includes(m.id) ? mk.filter((x) => x !== m.id) : [...mk, m.id])}
                className={`rounded-full border px-2 py-0.5 text-xs ${mk.includes(m.id) ? "border-brand-600 bg-brand-50 text-brand-700" : "border-gray-300 text-gray-600"}`}>{m.code}</button>
            ))}
          </div>
        </div>
        {err && <p className="text-sm text-red-600">{err}</p>}
        <div className="flex justify-end gap-2"><button type="button" onClick={onClose} className="btn-ghost">Cancel</button><button className="btn-primary">Save</button></div>
      </form>
    </Modal>
  );
}

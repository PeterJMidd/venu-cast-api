"use client";

import { useMemo, useState } from "react";
import { sb } from "@/lib/supabase/client";
import { must, useContacts, useInvalidate, useMarkets, useMe } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import type { Contact } from "@/lib/types";
import { Empty, Modal, Section } from "@/components/ui";

const TYPES: Record<string, string> = {
  adviser_tax: "Tax adviser", adviser_legal: "Lawyer", accountant: "Accountant", auditor: "Auditor", bank: "Bank",
  partner: "Partner", landlord: "Landlord", government: "Government", consultant: "Consultant", internal: "Yo-Chi team", other: "Other",
};

type Row = Contact & { contact_markets: { market_id: string }[] };

export default function ContactsPage() {
  const { data: me } = useMe();
  const { data: contacts = [] } = useContacts();
  const { data: markets = [] } = useMarkets();
  const [q, setQ] = useState("");
  const [type, setType] = useState("");
  const [market, setMarket] = useState("");
  const [edit, setEdit] = useState<Partial<Row> | null>(null);
  const canEdit = me?.role === "admin" || me?.role === "member";

  const list = useMemo(() => {
    const t = q.trim().toLowerCase();
    return contacts.filter((c) =>
      (!type || c.contact_type === type) &&
      (!market || c.contact_markets?.some((x) => x.market_id === market)) &&
      (!t || `${c.full_name} ${c.organisation ?? ""} ${c.handles ?? ""} ${c.country ?? ""} ${c.email ?? ""}`.toLowerCase().includes(t)));
  }, [contacts, q, type, market]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Contacts</h1>
          <p className="text-sm text-gray-500">Advisers, banks, partners and the team — who they are, which markets they cover and what they handle.</p>
        </div>
        {canEdit && <button onClick={() => setEdit({ contact_type: "adviser_tax", contact_markets: [] })} className="btn-primary">+ Add contact</button>}
      </div>
      <div className="card grid gap-2 p-3 md:grid-cols-4">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search name, firm, country, what they handle…" className="input md:col-span-2" />
        <select value={type} onChange={(e) => setType(e.target.value)} className="input">
          <option value="">All types</option>{Object.entries(TYPES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <select value={market} onChange={(e) => setMarket(e.target.value)} className="input">
          <option value="">All markets</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
      </div>
      <Section title={`${list.length} contact${list.length === 1 ? "" : "s"}`}>
        {list.length === 0 ? <Empty>No contacts match.</Empty> : (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {list.map((c) => (
              <div key={c.id} onClick={() => canEdit && setEdit(c)} className={`rounded-lg border border-gray-200 p-3 ${canEdit ? "cursor-pointer hover:border-brand-500" : ""}`}>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold">{c.full_name}</div>
                    <div className="text-xs text-gray-500">{[c.role_title, c.organisation].filter(Boolean).join(" · ")}</div>
                  </div>
                  <span className="rounded bg-gray-100 px-1.5 py-0.5 text-[10px] font-semibold text-gray-600">{TYPES[c.contact_type] ?? c.contact_type}</span>
                </div>
                {c.handles && <p className="mt-2 text-xs text-gray-700">{c.handles}</p>}
                <div className="mt-2 flex flex-wrap gap-x-3 text-xs">
                  {c.email && <a onClick={(e) => e.stopPropagation()} href={`mailto:${c.email}`} className="text-brand-700">{c.email}</a>}
                  {c.phone && <span>{c.phone}</span>}
                  {c.country && <span className="text-gray-500">{c.country}</span>}
                </div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {c.contact_markets?.map((x) => (
                    <span key={x.market_id} className="rounded-full bg-brand-50 px-2 text-[10px] text-brand-700">{markets.find((m) => m.id === x.market_id)?.code}</span>
                  ))}
                </div>
                {c.last_contacted && <div className="mt-1 text-[10px] text-gray-400">Last contact {fmtDate(c.last_contacted)}</div>}
                {!c.approved && <div className="mt-1 text-[10px] font-semibold text-amber-600">Suggested from email — awaiting approval</div>}
              </div>
            ))}
          </div>
        )}
      </Section>
      {edit && <ContactModal contact={edit} onClose={() => setEdit(null)} />}
    </div>
  );
}

function ContactModal({ contact, onClose }: { contact: Partial<Row>; onClose: () => void }) {
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const [f, setF] = useState<Partial<Row>>(contact);
  const [mk, setMk] = useState<string[]>(contact.contact_markets?.map((x) => x.market_id) ?? []);
  const [err, setErr] = useState<string | null>(null);
  const set = (k: keyof Row, v: unknown) => setF({ ...f, [k]: v });

  async function save(e: React.FormEvent) {
    e.preventDefault();
    try {
      const row = {
        full_name: f.full_name, organisation: f.organisation ?? null, role_title: f.role_title ?? null,
        contact_type: f.contact_type, email: f.email ?? null, phone: f.phone ?? null, country: f.country ?? null,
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
    <Modal title={f.id ? "Contact" : "Add a contact"} onClose={onClose}>
      <form onSubmit={save} className="space-y-3">
        <div className="grid grid-cols-2 gap-3">
          <input required value={f.full_name ?? ""} onChange={(e) => set("full_name", e.target.value)} placeholder="Name" className="input" />
          <input value={f.organisation ?? ""} onChange={(e) => set("organisation", e.target.value)} placeholder="Organisation" className="input" />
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
        <textarea rows={2} value={f.notes ?? ""} onChange={(e) => set("notes", e.target.value)} placeholder="Notes (fees, how to engage, response times)" className="input" />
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

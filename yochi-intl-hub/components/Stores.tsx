"use client";

// Store register for a market (and its child markets): status, opening date,
// royalty invoiced, and the royalty-minimum position for the agreement year.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import { Empty } from "./ui";

type Store = { id: string; market_id: string; name: string; aliases: string[]; status: string; opened_on: string | null; closed_on: string | null; minimum_applies: boolean; notes: string | null };
type Min = { store_id: string; status: string; minimum: number; currency: string; royalty_to_date: number | null; projected: number | null; notes: string | null };

const MIN_CLS: Record<string, string> = {
  on_track: "text-emerald-700", at_risk: "text-amber-700", shortfall: "text-red-600", too_early: "text-gray-500", "n/a": "text-gray-400",
};
const MIN_LABEL: Record<string, string> = {
  on_track: "✓ On track", at_risk: "! At risk", shortfall: "✕ Below minimum", too_early: "… Too early", "n/a": "Opening date needed",
};
const STATUS_LABEL: Record<string, string> = { pipeline: "Pipeline", in_build: "In build", trading: "Trading", closed: "Closed" };

export default function Stores({ marketIds, primaryMarketId }: { marketIds: string[]; primaryMarketId: string }) {
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const canEdit = me?.role === "admin" || me?.role === "member";
  const [edit, setEdit] = useState<Partial<Store> | null>(null);
  const { data: stores = [] } = useQuery({
    queryKey: ["stores", marketIds.join(",")],
    queryFn: async () => (await must(sb().from("stores").select("*").in("market_id", marketIds).order("name"))) as Store[],
  });
  const { data: royalty = [] } = useQuery({
    queryKey: ["royalty_lines", marketIds.join(",")],
    queryFn: async () => (await must(sb().from("royalty_lines").select("store_id,invoiced,currency,period").in("market_id", marketIds))) as
      { store_id: string | null; invoiced: number; currency: string; period: string }[],
  });
  const { data: mins = [] } = useQuery({
    queryKey: ["minimum_checks", marketIds.join(",")],
    queryFn: async () => (await must(sb().from("minimum_checks").select("*").in("market_id", marketIds).order("year_start", { ascending: false }))) as Min[],
  });

  async function save() {
    if (!edit?.name) return;
    const row = {
      market_id: edit.market_id ?? primaryMarketId, name: edit.name.trim(), status: edit.status ?? "pipeline", opened_on: edit.opened_on || null,
      closed_on: edit.closed_on || null, minimum_applies: edit.minimum_applies ?? true, notes: edit.notes || null,
      aliases: (edit.aliases ?? []).filter(Boolean),
    };
    if (edit.id) await must(sb().from("stores").update(row).eq("id", edit.id));
    else await must(sb().from("stores").insert(row));
    setEdit(null);
    invalidate("stores");
  }

  return (
    <div>
      {stores.length === 0 ? <Empty>No stores recorded.</Empty> : (
        <table className="w-full text-sm">
          <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Store</th><th>Status</th><th>Opened</th><th className="text-right">Royalty invoiced</th><th>Annual minimum</th></tr></thead>
          <tbody className="divide-y divide-gray-100">{stores.map((s) => {
            const lines = royalty.filter((r) => r.store_id === s.id);
            const tot = lines.reduce((a, r) => a + Number(r.invoiced), 0);
            const ccy = lines[0]?.currency;
            const mc = mins.find((x) => x.store_id === s.id);
            return (
              <tr key={s.id} className={canEdit ? "cursor-pointer hover:bg-gray-50" : ""} onClick={() => canEdit && setEdit(s)}>
                <td className="py-1.5 font-medium">{s.name}</td>
                <td className="text-xs">{STATUS_LABEL[s.status]}</td>
                <td className="text-xs">{s.opened_on ? fmtDate(s.opened_on) : s.status === "trading" ? <span className="text-amber-700">add date</span> : "—"}</td>
                <td className="text-right text-xs tabular-nums">{lines.length ? `${ccy} ${Math.round(tot).toLocaleString()} (${lines.length} mth)` : "—"}</td>
                <td className={`text-xs ${MIN_CLS[mc?.status ?? ""] ?? "text-gray-400"}`} title={mc?.notes ?? ""}>
                  {mc ? MIN_LABEL[mc.status] : s.minimum_applies ? "—" : "Not applicable"}
                </td>
              </tr>
            );
          })}</tbody>
        </table>
      )}
      {canEdit && !edit && <button onClick={() => setEdit({ status: "pipeline", minimum_applies: true, aliases: [] })} className="mt-2 text-xs text-brand-700 underline">+ Add store</button>}
      {edit && (
        <div className="mt-3 grid gap-2 rounded-lg bg-gray-50 p-3 text-sm md:grid-cols-3">
          <input value={edit.name ?? ""} onChange={(e) => setEdit({ ...edit, name: e.target.value })} placeholder="Store name (as on invoices)" className="input" />
          <select value={edit.status} onChange={(e) => setEdit({ ...edit, status: e.target.value })} className="input">
            {Object.entries(STATUS_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <label className="flex items-center gap-2 text-xs">Opened <input type="date" value={edit.opened_on ?? ""} onChange={(e) => setEdit({ ...edit, opened_on: e.target.value })} className="input" /></label>
          <input value={(edit.aliases ?? []).join(", ")} onChange={(e) => setEdit({ ...edit, aliases: e.target.value.split(",").map((x) => x.trim()) })} placeholder="Other names used on invoices/POS (comma separated)" className="input md:col-span-2" />
          <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={edit.minimum_applies ?? true} onChange={(e) => setEdit({ ...edit, minimum_applies: e.target.checked })} /> Royalty minimum applies</label>
          <input value={edit.notes ?? ""} onChange={(e) => setEdit({ ...edit, notes: e.target.value })} placeholder="Notes" className="input md:col-span-3" />
          <div className="flex gap-2 md:col-span-3"><button onClick={save} className="btn-primary">Save</button><button onClick={() => setEdit(null)} className="btn-ghost">Cancel</button></div>
        </div>
      )}
      <p className="mt-2 text-[11px] text-gray-400">Royalty per store comes from the outlet named on each Yochi IP royalty invoice. The minimum is checked against each store&rsquo;s agreement year from its opening date; hover a status for the detail.</p>
    </div>
  );
}

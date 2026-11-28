"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMarkets, useMe, useProfiles } from "@/lib/hooks";
import { fmtDate } from "@/lib/format";
import type { Profile } from "@/lib/types";
import { Empty, Section } from "@/components/ui";
import DataHealth from "@/components/DataHealth";

export default function AdminPage() {
  const { data: me } = useMe();
  if (me && me.role !== "admin") return <Empty>Admins only.</Empty>;
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Admin</h1>
      <Section title="Data health"><DataHealth /></Section>
      <Users />
      <SuggestedMarkets />
      <AsanaSync />
    </div>
  );
}

function Users() {
  const { data: people = [] } = useProfiles();
  const { data: markets = [] } = useMarkets();
  const invalidate = useInvalidate();
  const { data: access = [] } = useQuery({
    queryKey: ["market_access"],
    queryFn: async () => (await must(sb().from("market_access").select("*"))) as { market_id: string; user_id: string }[],
  });
  const [inv, setInv] = useState({ email: "", full_name: "", organisation: "", role: "member", all_markets: true });
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function invite(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setMsg(null);
    const r = await fetch("/api/admin/invite", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(inv) });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    setMsg(r.ok ? `Invitation sent to ${inv.email}.` : j.error ?? `Error ${r.status}`);
    if (r.ok) {
      setInv({ ...inv, email: "", full_name: "" });
      invalidate("profiles");
    }
  }

  async function patch(p: Profile, change: Partial<Profile>) {
    await must(sb().from("profiles").update(change).eq("id", p.id));
    invalidate("profiles", "me");
  }
  async function toggleMarket(userId: string, marketId: string, on: boolean) {
    if (on) await must(sb().from("market_access").insert({ user_id: userId, market_id: marketId }));
    else await must(sb().from("market_access").delete().eq("user_id", userId).eq("market_id", marketId));
    invalidate("market_access");
  }

  return (
    <Section title="People and access">
      <form onSubmit={invite} className="mb-4 grid gap-2 rounded-lg bg-gray-50 p-3 md:grid-cols-6">
        <input required type="email" value={inv.email} onChange={(e) => setInv({ ...inv, email: e.target.value })} placeholder="Email" className="input md:col-span-2" />
        <input value={inv.full_name} onChange={(e) => setInv({ ...inv, full_name: e.target.value })} placeholder="Full name" className="input" />
        <input value={inv.organisation} onChange={(e) => setInv({ ...inv, organisation: e.target.value })} placeholder="Organisation" className="input" />
        <select value={inv.role} onChange={(e) => setInv({ ...inv, role: e.target.value })} className="input">
          <option value="member">Member (can edit)</option><option value="viewer">Viewer (read-only)</option><option value="admin">Admin</option>
        </select>
        <button disabled={busy} className="btn-primary justify-center">{busy ? "Sending…" : "Invite"}</button>
        <label className="flex items-center gap-2 text-xs md:col-span-6">
          <input type="checkbox" checked={inv.all_markets} onChange={(e) => setInv({ ...inv, all_markets: e.target.checked })} />
          Can see every market (untick to choose markets below after they accept)
        </label>
        {msg && <p className="text-sm md:col-span-6">{msg}</p>}
      </form>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Person</th><th>Role</th><th>Markets</th><th>Daily email</th><th>Active</th></tr></thead>
          <tbody className="divide-y divide-gray-100">
            {people.map((p) => (
              <tr key={p.id} className="align-top">
                <td className="py-2"><div className="font-medium">{p.full_name ?? "—"}</div><div className="text-xs text-gray-500">{p.email}{p.organisation ? ` · ${p.organisation}` : ""}</div></td>
                <td><select value={p.role} onChange={(e) => patch(p, { role: e.target.value as Profile["role"] })} className="input py-1 text-xs">
                  <option value="admin">Admin</option><option value="member">Member</option><option value="viewer">Viewer</option></select></td>
                <td className="max-w-md">
                  <label className="mb-1 flex items-center gap-1 text-xs"><input type="checkbox" checked={p.all_markets} onChange={(e) => patch(p, { all_markets: e.target.checked })} /> All markets</label>
                  {!p.all_markets && (
                    <div className="flex flex-wrap gap-1">
                      {markets.map((m) => {
                        const on = access.some((a) => a.user_id === p.id && a.market_id === m.id);
                        return (
                          <button key={m.id} onClick={() => toggleMarket(p.id, m.id, !on)}
                            className={`rounded-full border px-2 text-[10px] ${on ? "border-brand-600 bg-brand-50 text-brand-700" : "border-gray-300 text-gray-500"}`}>{m.code}</button>
                        );
                      })}
                    </div>
                  )}
                </td>
                <td><input type="checkbox" checked={p.digest_opt_in} onChange={(e) => patch(p, { digest_opt_in: e.target.checked })} /></td>
                <td><input type="checkbox" checked={p.is_active} onChange={(e) => patch(p, { is_active: e.target.checked })} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

function SuggestedMarkets() {
  const invalidate = useInvalidate();
  const { data: suggested = [] } = useQuery({
    queryKey: ["markets", "suggested"],
    queryFn: async () => (await must(sb().from("markets").select("*").eq("confirmed", false))) as { id: string; name: string; summary: string | null }[],
  });
  if (!suggested.length) return null;
  async function confirm(id: string) {
    await must(sb().from("markets").update({ confirmed: true }).eq("id", id));
    await sb().rpc("apply_template", { p_market: id, p_template: "Standard market" });
    invalidate("markets", "checklist");
  }
  async function reject(id: string) {
    await must(sb().from("markets").update({ is_active: false, confirmed: true }).eq("id", id));
    invalidate("markets");
  }
  return (
    <Section title="New markets spotted in email">
      <ul className="divide-y divide-gray-100">
        {suggested.map((m) => (
          <li key={m.id} className="flex items-center gap-3 py-2 text-sm">
            <div className="flex-1"><div className="font-medium">{m.name}</div><div className="text-xs text-gray-500">{m.summary}</div></div>
            <button onClick={() => confirm(m.id)} className="btn-primary">Add as market</button>
            <button onClick={() => reject(m.id)} className="btn-ghost">Ignore</button>
          </li>
        ))}
      </ul>
    </Section>
  );
}

function AsanaSync() {
  const invalidate = useInvalidate();
  const { data: projects = [] } = useQuery({
    queryKey: ["asana_projects"],
    queryFn: async () => (await must(sb().from("asana_projects").select("*").order("name"))) as
      { gid: string; name: string; title_filter: string | null; sync_enabled: boolean; push_new: boolean; last_pulled_at: string | null }[],
  });
  const { data: log = [] } = useQuery({
    queryKey: ["sync_log"],
    queryFn: async () => (await must(sb().from("sync_log").select("*").order("started_at", { ascending: false }).limit(10))) as
      { id: number; job: string; started_at: string; ok: boolean | null; stats: Record<string, number> | null; error: string | null }[],
  });
  const [running, setRunning] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function runNow() {
    setRunning(true);
    setMsg(null);
    const r = await fetch("/api/admin/run-sync", { method: "POST" });
    const j = await r.json().catch(() => ({}));
    setRunning(false);
    setMsg(r.ok ? `Done: ${JSON.stringify(j.stats)}` : j.error ?? `Error ${r.status}`);
    invalidate("sync_log", "asana_projects", "actions");
  }
  async function toggle(gid: string, field: "sync_enabled" | "push_new", value: boolean) {
    await must(sb().from("asana_projects").update({ [field]: value }).eq("gid", gid));
    invalidate("asana_projects");
  }

  return (
    <Section title="Asana two-way sync" action={<button onClick={runNow} disabled={running} className="btn-primary">{running ? "Syncing…" : "Sync now"}</button>}>
      <p className="mb-3 text-xs text-gray-500">Pulls international tasks every 30 minutes; status, due date, owner and updates made here are written back to Asana. Marketing and venue-launch projects are excluded.</p>
      {msg && <p className="mb-2 text-sm">{msg}</p>}
      <table className="mb-4 w-full text-sm">
        <thead><tr className="text-left text-[11px] uppercase text-gray-500"><th className="py-1">Asana project</th><th>Filter</th><th>Sync</th><th>New Hub actions go here</th><th>Last pulled</th></tr></thead>
        <tbody className="divide-y divide-gray-100">
          {projects.map((p) => (
            <tr key={p.gid}>
              <td className="py-1.5"><a href={`https://app.asana.com/0/${p.gid}`} target="_blank" rel="noreferrer" className="text-brand-700 hover:underline">{p.name}</a></td>
              <td className="text-xs text-gray-500">{p.title_filter ?? "all tasks"}</td>
              <td><input type="checkbox" checked={p.sync_enabled} onChange={(e) => toggle(p.gid, "sync_enabled", e.target.checked)} /></td>
              <td><input type="checkbox" checked={p.push_new} onChange={(e) => toggle(p.gid, "push_new", e.target.checked)} /></td>
              <td className="text-xs">{p.last_pulled_at ? new Date(p.last_pulled_at).toLocaleString("en-AU") : "never"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="label">Recent runs</div>
      <ul className="text-xs">
        {log.map((l) => (
          <li key={l.id} className="py-0.5">
            <span className={l.ok ? "text-emerald-600" : l.ok === false ? "text-red-600" : "text-gray-400"}>●</span>{" "}
            {l.job} · {fmtDate(l.started_at.slice(0, 10))} {new Date(l.started_at).toLocaleTimeString("en-AU")} · {l.stats ? JSON.stringify(l.stats) : ""} {l.error}
          </li>
        ))}
        {log.length === 0 && <li className="text-gray-400">No runs yet.</li>}
      </ul>
    </Section>
  );
}

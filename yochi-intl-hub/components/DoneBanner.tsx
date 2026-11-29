"use client";

// On a task: why the Hub thinks (or decided) it is done, with one click to confirm, keep open or reopen.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate } from "@/lib/hooks";

type Check = { id: string; status: string; confidence: string; evidence: string; evidence_url: string | null; evidence_date: string | null; remaining: string | null; created_at: string };

export default function DoneBanner({ actionId, canEdit }: { actionId: string; canEdit: boolean }) {
  const invalidate = useInvalidate();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { data: c } = useQuery({
    queryKey: ["completion_check", actionId],
    queryFn: async () => ((await must(sb().from("completion_checks").select("*").eq("action_id", actionId).in("status", ["pending", "auto_closed"])
      .order("created_at", { ascending: false }).limit(1))) as Check[])[0] ?? null,
  });
  if (!c) return null;
  const closed = c.status === "auto_closed";
  async function decide(decision: "accept" | "keep") {
    setBusy(true); setErr(null);
    const r = await fetch("/api/admin/done/decide", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ finding_id: c!.id, decision }) });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    if (!r.ok) { setErr(j.error ?? `Error ${r.status}`); return; }
    invalidate("completion_check", "action", "actions", "comments", "decisions");
  }
  return (
    <div className={`rounded-lg border p-3 text-sm ${closed ? "border-green-200 bg-green-50" : "border-amber-200 bg-amber-50"}`}>
      <p className="font-medium">{closed ? "The Hub marked this done" : "This looks done"}{c.evidence_date ? ` (${c.evidence_date})` : ""}</p>
      <p className="mt-1 text-gray-700">{c.evidence}{c.evidence_url && <> · <a href={c.evidence_url} target="_blank" rel="noreferrer" className="text-brand-700 underline">evidence</a></>}</p>
      {canEdit && (
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <button disabled={busy} onClick={() => decide("accept")} className="btn-primary py-0.5 text-xs">{closed ? "Confirm" : "Mark done"}</button>
          <button disabled={busy} onClick={() => decide("keep")} className="btn-ghost py-0.5 text-xs">{closed ? "Reopen" : "Not done yet"}</button>
          {err && <span className="text-xs text-red-600">{err}</span>}
        </div>
      )}
    </div>
  );
}

"use client";

// "Do it on every open action": queues the task agent's execute run on each
// open action in the current list. Prepares only - drafts are never sent.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate } from "@/lib/hooks";
import { Modal } from "./ui";

type Batch = { id: string; total: number; cancelled: boolean; created_at: string };

export default function BulkRun({ actionIds, mode = "execute" }: { actionIds: string[]; mode?: "execute" | "propose" }) {
  const plans = mode === "propose";
  const invalidate = useInvalidate();
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const { data } = useQuery({
    queryKey: ["agent_batch", mode],
    queryFn: async () => {
      const b = ((await must(sb().from("agent_batches").select("*").eq("mode", mode).order("created_at", { ascending: false }).limit(1))) as Batch[])[0];
      if (!b) return null;
      const runs = (await must(sb().from("agent_runs").select("status").eq("batch_id", b.id))) as { status: string }[];
      const c = (s: string) => runs.filter((r) => r.status === s).length;
      return { batch: b, queued: c("queued"), running: c("running"), done: c("done"), failed: c("failed") };
    },
    refetchInterval: (q) => {
      const d = q.state.data as { queued: number; running: number } | null | undefined;
      return d && d.queued + d.running > 0 ? 8000 : false;
    },
  });
  const active = !!data && data.queued + data.running > 0;

  async function start() {
    setBusy(true); setMsg(null);
    const r = await fetch("/api/actions/run-all", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ action_ids: actionIds, mode }) });
    const j = await r.json().catch(() => ({}));
    setBusy(false); setConfirm(false);
    setMsg(r.ok ? `Queued ${j.queued}${j.skipped ? ` (${j.skipped} skipped: already worked on in the last 7 days or in progress)` : ""}.` : j.error ?? `Error ${r.status}`);
    invalidate("agent_batch", "agent_runs");
  }
  async function cancel() {
    if (!data) return;
    await fetch("/api/actions/run-all", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ cancel: data.batch.id }) });
    invalidate("agent_batch");
  }

  const pct = data && data.batch.total ? Math.round(((data.done + data.failed) / data.batch.total) * 100) : 0;
  return (
    <div className="text-right">
      {active ? (
        <div className="w-72">
          <div className="flex items-center justify-between text-xs"><span className="font-semibold">{plans ? "Drafting plans" : "Working through open actions"}</span><button onClick={cancel} className="text-red-600 underline">Stop</button></div>
          <div className="mt-1 h-2 w-full overflow-hidden rounded bg-gray-200"><div className="h-full rounded bg-brand-600" style={{ width: `${pct}%` }} /></div>
          <div className="mt-0.5 text-[11px] text-gray-500">{data!.done} done · {data!.running} working · {data!.queued} queued{data!.failed ? ` · ${data!.failed} failed` : ""}</div>
        </div>
      ) : (
        <>
          <button onClick={() => setConfirm(true)} disabled={!actionIds.length} className={plans ? "btn-primary" : "btn-ghost"}>{plans ? `Draft plans for ${actionIds.length} tasks` : `▶ Do it on all ${actionIds.length} open`}</button>
          <div className="mt-0.5 text-[11px] text-gray-500">{msg ?? (data ? `Last run ${new Date(data.batch.created_at).toLocaleDateString("en-AU")}: ${data.done} done${data.failed ? `, ${data.failed} failed or stopped` : ""}` : "")}</div>
        </>
      )}
      {confirm && (
        <Modal title={plans ? "Draft an execution plan for each task?" : "Do it on every open action?"} onClose={() => setConfirm(false)}>
          <div className="space-y-3 text-left text-sm">
            {plans ? (
              <p>The task agent will write an execution plan for each of the <b>{actionIds.length}</b> tasks, four at a time: what is needed, how to do it, research, documents found, delegation, lodgement and completion, and the emails it could draft. Plans are posted on each task. Nothing is sent and nothing else changes.</p>
            ) : <p>The task agent will work through the <b>{actionIds.length}</b> open actions in this list, four at a time, and on each one:</p>}
            {!plans && <ul className="ml-5 list-disc text-gray-700">
              <li>research it and find and attach the documents</li>
              <li>save <b>email drafts</b> for anything that needs to go to someone. <b>Nothing is sent</b>: drafts wait in the action for a person</li>
              <li>add a follow-up action only where genuinely new work is needed</li>
              <li>say exactly what still needs a person</li>
            </ul>}
            <p className="text-gray-600">Actions the agent already completed a run on in the last 7 days are skipped. It takes roughly {Math.max(1, Math.round((actionIds.length / 4) * 3))} minutes and uses AI credits for each action. You can stop it at any time.</p>
            <div className="flex justify-end gap-2"><button onClick={() => setConfirm(false)} className="btn-ghost">Cancel</button><button onClick={start} disabled={busy} className="btn-primary">{busy ? "Queuing…" : "Start"}</button></div>
          </div>
        </Modal>
      )}
    </div>
  );
}

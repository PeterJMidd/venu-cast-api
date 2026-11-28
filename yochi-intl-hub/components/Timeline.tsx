"use client";

// Market history: who changed what, when (from the audit log + updates).
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { Empty } from "./ui";

type Ev = { at: string; kind: string; summary: string; actor: string };
const ICON: Record<string, string> = { action: "☐", checklist: "✓", issue: "!", document: "📄", market: "◆", email: "✉", update: "💬" };
const KINDS = [
  { k: "", label: "Everything" }, { k: "checklist", label: "Checklist" }, { k: "action", label: "Actions" }, { k: "issue", label: "Issues" },
  { k: "email", label: "Emails" }, { k: "update", label: "Updates" }, { k: "document", label: "Documents" }, { k: "market", label: "Stage" },
];

export default function Timeline({ marketId }: { marketId: string }) {
  const [kind, setKind] = useState("");
  const [limit, setLimit] = useState(40);
  const { data: events = [], isLoading } = useQuery({
    queryKey: ["timeline", marketId],
    queryFn: async () => {
      const { data, error } = await sb().rpc("market_timeline", { p_market: marketId, p_limit: 300 });
      if (error) throw new Error(error.message);
      return (data ?? []) as Ev[];
    },
  });
  const shown = useMemo(() => events.filter((e) => !kind || e.kind === kind), [events, kind]);
  if (isLoading) return <p className="text-sm text-gray-400">Loading…</p>;
  return (
    <div>
      <div className="mb-2 flex flex-wrap gap-1 no-print">
        {KINDS.map((x) => (
          <button key={x.k} onClick={() => setKind(x.k)}
            className={`rounded-full border px-2 py-0.5 text-[11px] ${kind === x.k ? "border-brand-600 bg-brand-50 text-brand-700" : "border-gray-300 text-gray-600"}`}>{x.label}</button>
        ))}
      </div>
      {shown.length === 0 ? <Empty>No history yet.</Empty> : (
        <ol className="relative border-l border-gray-200 pl-4">
          {shown.slice(0, limit).map((e, i) => (
            <li key={i} className="mb-2.5">
              <span className="absolute -left-[7px] flex h-3.5 w-3.5 items-center justify-center rounded-full bg-white text-[9px] ring-1 ring-gray-300">{ICON[e.kind] ?? "•"}</span>
              <div className="text-sm text-gray-800">{e.summary}</div>
              <div className="text-[11px] text-gray-400">{format(parseISO(e.at), "d MMM yyyy, h:mm a")} · {e.actor}</div>
            </li>
          ))}
        </ol>
      )}
      {shown.length > limit && <button onClick={() => setLimit(limit + 60)} className="text-xs text-brand-700 underline">Show more ({shown.length - limit})</button>}
    </div>
  );
}

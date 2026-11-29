"use client";

// How good are the Hub's recommendations? Agreement between what the Hub recommended and what people decided,
// by kind of decision and by how sure the Hub said it was - and the most recent times a person went the other way.
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must } from "@/lib/hooks";
import { agreementTable } from "@/lib/recoutcome";
import { Empty } from "@/components/ui";
import { selectAll } from "@/lib/pages";

type O = { source: string; title: string; rec_action: string; rec_confidence: string; rec_reason: string | null; decision: string; agreed: boolean; decided_by: string | null; decided_at: string };
const SOURCES: [string, string][] = [["document", "Document findings"], ["compliance", "Compliance dates"], ["urgent", "Urgent problems"], ["fee", "Fee terms"], ["contact", "Suggested contacts"], ["proposal", "Email proposals"], ["all", "All"]];
const CONF: [string, string][] = [["high", "High"], ["medium", "Medium"], ["low", "Low"], ["all", "All"]];

export function RecAgreement() {
  const { data: rows = [], isLoading } = useQuery({
    queryKey: ["rec_outcomes"],
    queryFn: async () => (await selectAll((a, b) => sb().from("rec_outcomes").select("source,title,rec_action,rec_confidence,rec_reason,decision,agreed,decided_by,decided_at").order("decided_at", { ascending: false }).order("id").range(a, b))) as O[],
  });
  if (isLoading) return <p className="text-sm text-gray-500">Loading…</p>;
  if (!rows.length) return <Empty>No decisions on recommended items yet. Each one you make in Decisions is counted here.</Empty>;
  const t = agreementTable(rows);
  const cell = (k: string) => {
    const v = t.get(k);
    if (!v) return <td className="px-2 py-1 text-center text-gray-400">-</td>;
    const pct = Math.round((100 * v.agreed) / v.total);
    return <td className="px-2 py-1 text-center"><b>{pct}%</b> <span className="text-gray-500">({v.agreed}/{v.total})</span></td>;
  };
  const misses = rows.filter((r) => !r.agreed).slice(0, 12);
  return (
    <div className="space-y-3">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] text-xs">
          <thead className="text-gray-500"><tr><th className="py-1 text-left font-medium">Decision</th>{CONF.map(([k, l]) => <th key={k} className="px-2 font-medium">{l} confidence</th>)}</tr></thead>
          <tbody>{SOURCES.filter(([s]) => s === "all" || rows.some((r) => r.source === s)).map(([s, l]) => (
            <tr key={s} className={`border-t border-gray-100 ${s === "all" ? "font-medium" : ""}`}><td className="py-1">{l}</td>{CONF.map(([c]) => <td key={c} className="p-0">{cell(`${s}|${c}`)}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
      {misses.length > 0 && (
        <div>
          <p className="mb-1 text-xs font-medium text-gray-600">Where people went the other way (these teach the Hub most)</p>
          <ul className="space-y-1 text-xs">{misses.map((m, i) => (
            <li key={i} className="border-t border-gray-100 pt-1">
              <b>{m.title}</b> <span className="text-gray-500">· {format(parseISO(m.decided_at), "d MMM")}{m.decided_by ? ` · ${m.decided_by}` : ""}</span><br />
              Hub said {m.rec_action === "accept" ? "accept" : "set aside"} ({m.rec_confidence}){m.rec_reason ? `: ${m.rec_reason}` : ""}; the decision was {m.decision === "accept" ? "accept" : "set aside"}.
            </li>
          ))}</ul>
        </div>
      )}
    </div>
  );
}

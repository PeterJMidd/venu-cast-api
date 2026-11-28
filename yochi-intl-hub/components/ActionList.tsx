"use client";

import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";
import { dueState } from "@/lib/format";
import { useMarkets, useProfiles } from "@/lib/hooks";
import type { Action } from "@/lib/types";
import { Due, Empty, Pill } from "./ui";

export default function ActionList({ actions, showMarket = true, empty = "Nothing here." }:
  { actions: Action[]; showMarket?: boolean; empty?: string }) {
  const { data: people = [] } = useProfiles();
  const { data: markets = [] } = useMarkets();
  const pathname = usePathname();
  const params = useSearchParams();
  if (!actions.length) return <Empty>{empty}</Empty>;
  const href = (id: string) => {
    const p = new URLSearchParams(params.toString());
    p.set("action", id);
    return `${pathname}?${p}`;
  };
  return (
    <ul className="divide-y divide-gray-100">
      {actions.map((a) => {
        const owner = people.find((p) => p.id === a.assignee_id);
        const market = markets.find((m) => m.id === a.market_id);
        return (
          <li key={a.id}>
            <Link href={href(a.id)} scroll={false} className="flex items-center gap-3 px-1 py-2 hover:bg-gray-50">
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-medium">
                  {a.priority === "urgent" && <span className="mr-1 text-red-600">●</span>}
                  {a.title}
                </div>
                <div className="truncate text-[11px] text-gray-500">
                  {showMarket && <span className="mr-2">{market?.name ?? "Group-wide"}</span>}
                  {owner?.full_name ?? owner?.email ?? a.assignee_text ?? "Unassigned"}
                  {a.requested_by && <span className="ml-2">· asked by {a.requested_by}</span>}
                  {a.source === "asana" && <span className="ml-2 text-gray-400">· Asana</span>}
                </div>
              </div>
              <Due date={a.due_date} state={dueState(a)} />
              <Pill status={a.status} />
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

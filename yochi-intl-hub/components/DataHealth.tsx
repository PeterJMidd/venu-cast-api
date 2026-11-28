"use client";

// Things in the Hub's data that look wrong or incomplete, each with a link to fix it.
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must } from "@/lib/hooks";
import { Empty } from "./ui";

type Check = { key: string; title: string; why: string; items: { label: string; href: string }[] };

export default function DataHealth() {
  const { data: checks = [], isLoading } = useQuery({
    queryKey: ["data_health"],
    queryFn: async (): Promise<Check[]> => {
      const s = sb();
      const [markets, stores, royalty, issues, actions, fees, contacts] = await Promise.all([
        must(s.from("markets").select("id,code,name,stage,partner_name,parent_id,confirmed,is_active").eq("is_active", true)),
        must(s.from("stores").select("id,market_id,name,status,opened_on")),
        must(s.from("royalty_lines").select("market_id,store_id,period")),
        must(s.from("issues").select("id,title,market_id,owner_id,owner_text,severity").neq("status", "resolved")),
        must(s.from("actions").select("id,title,market_id,assignee_id,assignee_text,due_date").not("status", "in", "(done,cancelled)")),
        must(s.from("fee_terms").select("id,market_id,fee_type,verified")),
        must(s.from("contacts").select("id,full_name,approved").eq("approved", false)),
      ]);
      const M = markets as { id: string; code: string; name: string; stage: string; partner_name: string | null; parent_id: string | null; confirmed: boolean }[];
      const S = stores as { id: string; market_id: string; name: string; status: string; opened_on: string | null }[];
      const R = royalty as { market_id: string; store_id: string | null; period: string }[];
      const name = (id: string | null) => M.find((m) => m.id === id);
      const out: Check[] = [];

      // a store earning royalties must be trading, and so must its market
      const billingStores = new Set(R.map((r) => r.store_id).filter(Boolean) as string[]);
      const storeNotTrading = S.filter((st) => billingStores.has(st.id) && st.status !== "trading");
      const marketNotTrading = [...new Set(S.filter((st) => billingStores.has(st.id)).map((st) => st.market_id))]
        .map((id) => name(id)).filter((m) => m && m.stage !== "trading") as typeof M;
      if (storeNotTrading.length || marketNotTrading.length) out.push({
        key: "stage", title: "Billing royalties but not marked as trading",
        why: "Royalty invoices exist, so these are trading. Update the stage so dashboards and reviews are right.",
        items: [...marketNotTrading.map((m) => ({ label: `${m.name} (stage: ${m.stage.replace("_", " ")})`, href: `/markets/${m.code}` })),
                ...storeNotTrading.map((st) => ({ label: `Store ${st.name} (status: ${st.status})`, href: `/markets/${name(st.market_id)?.code}` }))],
      });
      const noDate = S.filter((st) => st.status === "trading" && !st.opened_on);
      if (noDate.length) out.push({ key: "opened", title: "Trading stores without an opening date",
        why: "Royalty minimums are checked per agreement year from the opening date.",
        items: noDate.map((st) => ({ label: `${st.name} (${name(st.market_id)?.name})`, href: `/markets/${name(st.market_id)?.code}` })) });
      const iss = (issues as { id: string; title: string; market_id: string | null; owner_id: string | null; owner_text: string | null; severity: string }[])
        .filter((i) => !i.owner_id && !i.owner_text);
      if (iss.length) out.push({ key: "issue_owner", title: "Open issues with no owner", why: "Unowned issues don't get resolved.",
        items: iss.map((i) => ({ label: `${i.severity}: ${i.title}`, href: "/issues" })) });
      const act = (actions as { id: string; title: string; market_id: string | null; assignee_id: string | null; assignee_text: string | null }[])
        .filter((a) => !a.assignee_id && !a.assignee_text);
      if (act.length) out.push({ key: "action_owner", title: "Open actions with no owner", why: "Assign them so they appear in someone's My work and daily email.",
        items: act.slice(0, 25).map((a) => ({ label: `${a.title} (${name(a.market_id)?.code ?? "Group"})`, href: `/actions?action=${a.id}` })) });
      const noPartner = M.filter((m) => m.confirmed && ["signed", "setting_up", "trading"].includes(m.stage) && !m.parent_id && !m.partner_name);
      if (noPartner.length) out.push({ key: "partner", title: "Signed or trading markets with no partner recorded", why: "Reviews and briefings name the partner.",
        items: noPartner.map((m) => ({ label: m.name, href: `/markets/${m.code}` })) });
      const unverified = (fees as { market_id: string; fee_type: string; verified: boolean }[]).filter((f) => !f.verified);
      if (unverified.length) out.push({ key: "fees", title: `Agreement fee terms not yet verified (${unverified.length})`,
        why: "These came from the August tax plan. Check each against the executed agreement (the task agent can read it).",
        items: [...new Set(unverified.map((f) => f.market_id))].map((id) => ({ label: `${name(id)?.name}: ${unverified.filter((f) => f.market_id === id).map((f) => f.fee_type.replace("_", " ")).join(", ")}`, href: `/markets/${name(id)?.code}` })) });
      const { data: nocopy } = await s.from("events").select("id,title,starts_on,market_id,obligations!inner(needs_copy)").eq("status", "filed").is("document_id", null).eq("obligations.needs_copy", true);
      if (nocopy?.length) out.push({ key: "nocopy", title: "Filings marked filed with no copy on file", why: "Attach the lodged return, receipt or declaration on the Registers page so there is evidence.",
        items: (nocopy as { title: string; starts_on: string; market_id: string | null }[]).map((e) => ({ label: `${name(e.market_id)?.code ?? "Group"}: ${e.title} (due ${e.starts_on})`, href: "/registers#filings" })) });
      const pending = contacts as { id: string; full_name: string }[];
      if (pending.length) out.push({ key: "contacts", title: "Contacts suggested from email, awaiting approval", why: "Approve or delete them on the Contacts page.",
        items: pending.map((c) => ({ label: c.full_name, href: "/contacts" })) });
      return out;
    },
  });
  if (isLoading) return <p className="text-sm text-gray-400">Checking…</p>;
  if (!checks.length) return <Empty>Nothing to fix. The data looks complete.</Empty>;
  return (
    <div className="space-y-3">
      {checks.map((c) => (
        <div key={c.key} className="rounded-lg border border-amber-200 bg-amber-50/60 p-3">
          <div className="text-sm font-semibold">{c.title} <span className="font-normal text-gray-500">({c.items.length})</span></div>
          <div className="mb-1 text-xs text-gray-600">{c.why}</div>
          <ul className="ml-4 list-disc text-xs">
            {c.items.slice(0, 12).map((i, k) => <li key={k}><Link href={i.href} className="text-brand-700 hover:underline">{i.label}</Link></li>)}
          </ul>
          {c.items.length > 12 && <div className="ml-4 text-[11px] text-gray-500">+{c.items.length - 12} more</div>}
        </div>
      ))}
    </div>
  );
}

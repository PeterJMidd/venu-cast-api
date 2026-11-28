"use client";

// Search across the Hub. Every query runs as the signed-in person, so
// row-level security limits results to markets they can see.
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { useMarkets } from "@/lib/hooks";
import { statusLabel } from "@/lib/format";
import DocLink from "@/components/DocLink";
import { Empty, Section } from "@/components/ui";

type Hit = Record<string, string | null>;

export default function SearchPage() {
  const q = (useSearchParams().get("q") ?? "").trim();
  const { data: markets = [] } = useMarkets();
  const safe = q.replace(/[%_,()*]/g, " ").trim();
  const words = safe.split(/\s+/).filter((w) => w.length > 1).slice(0, 5);
  const or = (cols: string[]) => (words.length ? words : [safe]).flatMap((w) => cols.map((c) => `${c}.ilike.%${w}%`)).join(",");

  const { data, isLoading } = useQuery({
    queryKey: ["search", safe],
    enabled: safe.length >= 2,
    queryFn: async () => {
      const s = sb();
      const [actions, issues, checklist, docs, contacts, knowledge] = await Promise.all([
        s.from("actions").select("id,title,status,market_id,due_date").or(or(["title", "description"])).limit(25),
        s.from("issues").select("id,title,status,market_id,severity").or(or(["title", "description", "resolution"])).limit(15),
        s.from("checklist_items").select("id,title,status,market_id").or(or(["title", "notes"])).limit(15),
        s.from("documents").select("id,title,kind,url,storage_path,market_id,doc_type,sharepoint_status").or(or(["title", "notes", "counterparty"])).limit(15),
        s.from("contacts").select("id,full_name,organisation,email,country,handles").or(or(["full_name", "organisation", "handles", "email", "country"])).limit(15),
        s.from("knowledge").select("id,title,category,country").or(or(["title", "body"])).limit(10),
      ]);
      return { actions: actions.data ?? [], issues: issues.data ?? [], checklist: checklist.data ?? [], docs: docs.data ?? [], contacts: contacts.data ?? [], knowledge: knowledge.data ?? [] } as Record<string, Hit[]>;
    },
  });
  const mk = (id: string | null) => markets.find((m) => m.id === id);
  const marketHits = markets.filter((m) => words.some((w) => `${m.name} ${m.code} ${m.partner_name ?? ""}`.toLowerCase().includes(w.toLowerCase())));
  const total = data ? Object.values(data).reduce((a, x) => a + x.length, 0) + marketHits.length : 0;

  if (safe.length < 2) return <Empty>Type at least two characters in the search box above.</Empty>;
  return (
    <div className="space-y-4">
      <h1 className="text-2xl font-bold">Search: &ldquo;{q}&rdquo;</h1>
      {isLoading ? <p className="text-sm text-gray-400">Searching…</p> : total === 0 ? <Empty>Nothing found. Try fewer or different words, or use Ask the Hub for a researched answer.</Empty> : (
        <div className="grid gap-4 lg:grid-cols-2">
          {marketHits.length > 0 && (
            <Section title={`Markets (${marketHits.length})`}>
              <ul className="space-y-1 text-sm">{marketHits.map((m) => <li key={m.id}><Link href={`/markets/${m.code}`} className="text-brand-700 hover:underline">{m.name}</Link> <span className="text-xs text-gray-500">· {m.partner_name}</span></li>)}</ul>
            </Section>
          )}
          {data!.actions.length > 0 && (
            <Section title={`Actions (${data!.actions.length})`}>
              <ul className="space-y-1 text-sm">{data!.actions.map((a) => (
                <li key={a.id!} className="flex gap-2"><Link href={`/search?q=${encodeURIComponent(q)}&action=${a.id}`} scroll={false} className="flex-1 truncate hover:underline">{a.title}</Link>
                  <span className="text-xs text-gray-500">{mk(a.market_id)?.code ?? "Group"} · {statusLabel(a.status!)}{a.due_date ? ` · ${a.due_date}` : ""}</span></li>
              ))}</ul>
            </Section>
          )}
          {data!.issues.length > 0 && (
            <Section title={`Issues (${data!.issues.length})`}>
              <ul className="space-y-1 text-sm">{data!.issues.map((i) => (
                <li key={i.id!} className="flex gap-2"><Link href="/issues" className="flex-1 truncate hover:underline">{i.title}</Link>
                  <span className="text-xs text-gray-500">{mk(i.market_id)?.code ?? "Group"} · {i.severity} · {statusLabel(i.status!)}</span></li>
              ))}</ul>
            </Section>
          )}
          {data!.checklist.length > 0 && (
            <Section title={`Checklist items (${data!.checklist.length})`}>
              <ul className="space-y-1 text-sm">{data!.checklist.map((c) => (
                <li key={c.id!} className="flex gap-2"><Link href={`/markets/${mk(c.market_id)?.code}`} className="flex-1 truncate hover:underline">{c.title}</Link>
                  <span className="text-xs text-gray-500">{mk(c.market_id)?.code} · {statusLabel(c.status!)}</span></li>
              ))}</ul>
            </Section>
          )}
          {data!.docs.length > 0 && (
            <Section title={`Documents (${data!.docs.length})`}>
              <ul className="space-y-1 text-sm">{data!.docs.map((d) => (
                <li key={d.id!} className="flex gap-2"><DocLink doc={{ kind: d.kind!, url: d.url, storage_path: d.storage_path, title: d.title!, sharepoint_status: d.sharepoint_status ?? undefined }} />
                  <span className="text-xs text-gray-500">{mk(d.market_id)?.code ?? "Group"} · {d.doc_type}</span></li>
              ))}</ul>
            </Section>
          )}
          {data!.contacts.length > 0 && (
            <Section title={`Contacts (${data!.contacts.length})`}>
              <ul className="space-y-1 text-sm">{data!.contacts.map((c) => (
                <li key={c.id!}><Link href="/contacts" className="hover:underline">{c.full_name}</Link> <span className="text-xs text-gray-500">· {[c.organisation, c.country].filter(Boolean).join(", ")}{c.email ? ` · ${c.email}` : ""}</span></li>
              ))}</ul>
            </Section>
          )}
          {data!.knowledge.length > 0 && (
            <Section title={`Knowledge (${data!.knowledge.length})`}>
              <ul className="space-y-1 text-sm">{data!.knowledge.map((k) => (
                <li key={k.id!}><Link href="/knowledge" className="hover:underline">{k.title}</Link> <span className="text-xs text-gray-500">· {k.category}{k.country ? ` · ${k.country}` : ""}</span></li>
              ))}</ul>
            </Section>
          )}
        </div>
      )}
      <p className="text-[11px] text-gray-400">Need an answer rather than a list? <Link href="/ask" className="underline">Ask the Hub</Link>.</p>
    </div>
  );
}

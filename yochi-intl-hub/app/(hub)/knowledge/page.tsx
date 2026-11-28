"use client";

import { useMemo, useState } from "react";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useKnowledge, useMarkets, useMe } from "@/lib/hooks";
import { fmtDate, localDay } from "@/lib/format";
import { renderMarkdown } from "@/lib/markdown";
import type { Knowledge } from "@/lib/types";
import { Empty } from "@/components/ui";
import PlaybookWriter from "@/components/PlaybookWriter";
import KnowledgeReview, { nextCheck } from "@/components/KnowledgeReview";

const CATS: Record<string, string> = { playbook: "Playbook", process: "How-to", reference: "Reference", research: "Research", lesson: "Lesson learned" };

export default function KnowledgePage() {
  const { data: me } = useMe();
  const { data: items = [] } = useKnowledge();
  const { data: markets = [] } = useMarkets();
  const [q, setQ] = useState("");
  const [cat, setCat] = useState("");
  const [sel, setSel] = useState<string | null>(null);
  const [editing, setEditing] = useState<Partial<Knowledge> | null>(null);
  const canEdit = me?.role === "admin" || me?.role === "member";

  const list = useMemo(() => {
    const t = q.trim().toLowerCase();
    return items.filter((k) => (!cat || k.category === cat) &&
      (!t || `${k.title} ${k.body} ${k.country ?? ""} ${k.tags.join(" ")}`.toLowerCase().includes(t)));
  }, [items, q, cat]);
  const current = items.find((k) => k.id === sel) ?? list[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Knowledge</h1>
          <p className="text-sm text-gray-500">Playbooks and how-tos so anyone can pick up a task — from opening a US bank account to entering a new market.</p>
        </div>
        {canEdit && <button onClick={() => setEditing({ category: "process", body: "", tags: [] })} className="btn-primary">+ New page</button>}
      </div>
      {canEdit && <PlaybookWriter onOpen={(id) => { setSel(id); setEditing(null); }} />}
      <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
        <div className="card p-3">
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search knowledge…" className="input mb-2" />
          <select value={cat} onChange={(e) => setCat(e.target.value)} className="input mb-2">
            <option value="">Everything</option>{Object.entries(CATS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <ul className="divide-y divide-gray-100">
            {list.map((k) => (
              <li key={k.id}>
                <button onClick={() => { setSel(k.id); setEditing(null); }}
                  className={`w-full px-1 py-2 text-left ${current?.id === k.id ? "font-semibold text-brand-700" : ""}`}>
                  <div className="text-sm">{k.title}</div>
                  <div className="text-[11px] text-gray-400">{CATS[k.category]}{k.country ? ` · ${k.country}` : ""}
                    {(nextCheck(k)?.getTime() ?? Infinity) < Date.now() && <span className="text-amber-700"> · re-check due</span>}</div>
                </button>
              </li>
            ))}
          </ul>
          {list.length === 0 && <Empty>Nothing matches.</Empty>}
        </div>
        <div className="card p-5">
          {editing ? <Editor k={editing} markets={markets} onDone={(id) => { setEditing(null); if (id) setSel(id); }} />
            : current ? (
              <article>
                <div className="mb-1 flex items-start justify-between gap-2">
                  <h2 className="text-xl font-bold">{current.title}</h2>
                  {canEdit && <button onClick={() => setEditing(current)} className="btn-ghost">Edit</button>}
                </div>
                <div className="mb-3 text-xs text-gray-400">{CATS[current.category]} · updated {fmtDate(localDay(current.updated_at))}
                  {current.tags.length > 0 && <> · {current.tags.join(", ")}</>}</div>
                <KnowledgeReview key={current.id} k={current} canEdit={canEdit} />
                <div className="prose-hub" dangerouslySetInnerHTML={{ __html: renderMarkdown(current.body) }} />
                {current.sources?.length > 0 && (
                  <div className="mt-4 border-t pt-2 text-xs">
                    <div className="label">Sources</div>
                    <ul className="list-disc pl-4">{current.sources.map((s, i) => (
                      <li key={i}>{/^https?:\/\//.test(s.url) ? <a href={s.url} target="_blank" rel="noreferrer" className="text-brand-700 underline">{s.title || s.url}</a> : s.title}</li>
                    ))}</ul>
                  </div>
                )}
              </article>
            ) : <Empty>No knowledge pages yet.</Empty>}
        </div>
      </div>
    </div>
  );
}

function Editor({ k, markets, onDone }: { k: Partial<Knowledge>; markets: { id: string; name: string }[]; onDone: (id?: string) => void }) {
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const [f, setF] = useState(k);
  const [tags, setTags] = useState((k.tags ?? []).join(", "));
  const [err, setErr] = useState<string | null>(null);
  async function save() {
    try {
      const row = {
        title: f.title, category: f.category, body: f.body ?? "", country: f.country || null, market_id: f.market_id || null,
        tags: tags.split(",").map((t) => t.trim()).filter(Boolean), updated_by: me?.id,
      };
      let id = f.id;
      if (id) await must(sb().from("knowledge").update(row).eq("id", id));
      else id = (await must(sb().from("knowledge").insert({ ...row, created_by: me?.id }).select("id").single()) as { id: string }).id;
      await invalidate("knowledge");
      onDone(id);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }
  return (
    <div className="space-y-3">
      <input value={f.title ?? ""} onChange={(e) => setF({ ...f, title: e.target.value })} placeholder="Title, e.g. How to open a US bank account" className="input text-lg font-semibold" />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <select value={f.category} onChange={(e) => setF({ ...f, category: e.target.value })} className="input">
          {Object.entries(CATS).map(([c, v]) => <option key={c} value={c}>{v}</option>)}
        </select>
        <input value={f.country ?? ""} onChange={(e) => setF({ ...f, country: e.target.value })} placeholder="Country" className="input" />
        <select value={f.market_id ?? ""} onChange={(e) => setF({ ...f, market_id: e.target.value || null })} className="input">
          <option value="">All markets</option>{markets.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
        </select>
        <input value={tags} onChange={(e) => setTags(e.target.value)} placeholder="Tags, comma separated" className="input" />
      </div>
      <textarea rows={18} value={f.body ?? ""} onChange={(e) => setF({ ...f, body: e.target.value })}
        placeholder={"## Steps\n1. …\n\n## Documents needed\n- …\n\n## Who to call\n- …\n\n## Traps"} className="input font-mono text-xs" />
      {err && <p className="text-sm text-red-600">{err}</p>}
      <div className="flex gap-2"><button onClick={save} disabled={!f.title} className="btn-primary">Save</button><button onClick={() => onDone()} className="btn-ghost">Cancel</button></div>
      <p className="text-[11px] text-gray-400">Formatting: ## heading, - bullet, | table |, **bold**, [link](https://…)</p>
    </div>
  );
}

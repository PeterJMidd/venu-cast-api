"use client";

// Comment box with @mentions. Type "@" and a name, pick a person (Hub team first, then
// anyone in the Asana workspace); the comment is posted to the linked Asana task with
// real mentions, so Asana notifies the people tagged.
import { useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useProfiles } from "@/lib/hooks";

type Person = { gid: string; name: string; email: string | null; team: boolean };

export default function MentionBox({ actionId, linked, disabled }: { actionId: string; linked: boolean; disabled?: boolean }) {
  const { data: profiles = [] } = useProfiles();
  const invalidate = useInvalidate();
  const { data: asanaUsers = [] } = useQuery({
    queryKey: ["asana_users"],
    queryFn: async () => (await must(sb().from("asana_users").select("gid,name,email").order("name"))) as { gid: string; name: string; email: string | null }[],
    staleTime: 3600_000,
  });
  const people = useMemo<Person[]>(() => {
    const team = profiles.filter((p) => p.is_active && (p as { asana_user_gid?: string | null }).asana_user_gid)
      .map((p) => ({ gid: (p as { asana_user_gid?: string }).asana_user_gid as string, name: p.full_name ?? p.email, email: p.email, team: true }));
    const others = asanaUsers.filter((u) => !team.some((t) => t.gid === u.gid)).map((u) => ({ ...u, team: false }));
    return [...team, ...others];
  }, [profiles, asanaUsers]);

  const [text, setText] = useState("");
  const [tags, setTags] = useState<Person[]>([]);
  const [query, setQuery] = useState<string | null>(null);   // text after the "@" being typed
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  const matches = query == null ? [] : people.filter((p) => p.name.toLowerCase().includes(query.toLowerCase()) || (p.email ?? "").toLowerCase().startsWith(query.toLowerCase())).slice(0, 8);

  function onChange(v: string) {
    setText(v);
    const caret = box.current?.selectionStart ?? v.length;
    const m = v.slice(0, caret).match(/(?:^|\s)@([\w.'-]{0,30})$/);
    setQuery(m ? m[1] : null);
  }
  function pick(p: Person) {
    const caret = box.current?.selectionStart ?? text.length;
    const before = text.slice(0, caret).replace(/@([\w.'-]{0,30})$/, `@${p.name} `);
    setText(before + text.slice(caret));
    if (!tags.some((t) => t.gid === p.gid)) setTags([...tags, p]);
    setQuery(null);
    setTimeout(() => { box.current?.focus(); box.current?.setSelectionRange(before.length, before.length); }, 0);
  }
  async function post() {
    const body = text.trim();
    if (!body) return;
    setBusy(true); setMsg(null);
    const mentions = tags.filter((t) => body.includes(`@${t.name}`)).map((t) => ({ gid: t.gid, name: t.name }));
    const r = await fetch("/api/actions/comment", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ action_id: actionId, body, mentions }) });
    const j = await r.json().catch(() => ({}));
    setBusy(false);
    if (!r.ok) { setMsg(j.error ?? `Error ${r.status}`); return; }
    setText(""); setTags([]);
    setMsg(j.asana === "posted" ? `Posted to Asana${mentions.length ? `; ${mentions.map((m) => m.name).join(", ")} notified there` : ""}.`
      : j.asana === "will retry" ? "Saved. Asana didn't respond, so it will be posted on the next sync." : "Saved (this task isn't linked to Asana).");
    invalidate("comments");
  }

  return (
    <div className="relative">
      <textarea ref={box} disabled={disabled} rows={2} value={text} onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (query != null && matches.length && (e.key === "Enter" || e.key === "Tab")) { e.preventDefault(); pick(matches[0]); }
          else if (e.key === "Escape") setQuery(null);
          else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); post(); }
        }}
        placeholder={linked ? "Add an update. Type @ to tag someone; it's posted to Asana and they're notified there." : "Add an update. Type @ to tag someone."}
        className="input w-full" />
      {query != null && matches.length > 0 && (
        <ul role="listbox" className="absolute left-0 right-0 z-20 mt-0.5 max-h-56 overflow-y-auto rounded-md border border-gray-200 bg-white text-sm shadow-lg">
          {matches.map((p, i) => (
            <li key={p.gid} role="option" aria-selected={i === 0}>
              <button type="button" onMouseDown={(e) => { e.preventDefault(); pick(p); }} className={`flex w-full items-center justify-between px-2 py-1.5 text-left hover:bg-brand-50 ${i === 0 ? "bg-gray-50" : ""}`}>
                <span>{p.name}</span><span className="text-[10px] text-gray-400">{p.team ? "Hub team" : p.email ?? "Asana"}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      <div className="mt-1 flex items-center gap-2">
        {tags.filter((t) => text.includes(`@${t.name}`)).length > 0 && <span className="text-[11px] text-gray-500">Tagging: {tags.filter((t) => text.includes(`@${t.name}`)).map((t) => t.name).join(", ")}</span>}
        {msg && <span className="text-[11px] text-gray-600">{msg}</span>}
        <button onClick={post} disabled={busy || !text.trim() || disabled} className="btn-primary ml-auto py-1 text-xs">{busy ? "Posting…" : "Post"}</button>
      </div>
    </div>
  );
}

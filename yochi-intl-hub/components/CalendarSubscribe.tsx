"use client";

// "Add to Outlook": each person makes a private calendar link that Outlook subscribes to and refreshes itself.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { format, parseISO } from "date-fns";
import { sb } from "@/lib/supabase/client";
import { must, useInvalidate, useMe } from "@/lib/hooks";

type F = { scope: "mine" | "team"; created_at: string; last_used_at: string | null };
const LABEL = { mine: ["My tasks", "Your open tasks with due dates, and compliance deadlines you own. At-risk and late tasks are marked."],
  team: ["Compliance calendar", "Every deadline, meeting and milestone in the markets you can see, plus your tasks."] } as const;

export function CalendarSubscribe() {
  const { data: me } = useMe();
  const invalidate = useInvalidate();
  const { data: feeds = [] } = useQuery({
    queryKey: ["calendar_feeds", me?.id],
    enabled: !!me,
    queryFn: async () => (await must(sb().from("calendar_feeds").select("scope,created_at,last_used_at").is("revoked_at", null))) as F[],
  });
  const [url, setUrl] = useState<{ scope: string; url: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  async function call(method: "POST" | "DELETE", scope: string) {
    setErr(null);
    const r = await fetch("/api/calendar-feed", { method, headers: { "content-type": "application/json" }, body: JSON.stringify({ scope }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { setErr(j.error ?? `Error ${r.status}`); return; }
    if (method === "POST") { setUrl({ scope, url: j.url }); setCopied(false); } else if (url?.scope === scope) setUrl(null);
    invalidate("calendar_feeds");
  }

  return (
    <div className="card space-y-3 p-3 text-sm">
      <div>
        <p className="font-medium">Add to Outlook</p>
        <p className="text-xs text-gray-600">Make a private link, then in Outlook choose <b>Add calendar → Subscribe from web</b> and paste it. Outlook refreshes it every few hours; nothing is ever sent from it.
          Treat the link like a password: anyone with it can see the calendar. Making a new link switches the old one off.</p>
      </div>
      {(["mine", "team"] as const).map((s) => {
        const f = feeds.find((x) => x.scope === s);
        return (
          <div key={s} className="flex flex-wrap items-start gap-2 border-t border-gray-100 pt-2">
            <div className="min-w-0 flex-1">
              <p className="font-medium">{LABEL[s][0]}</p>
              <p className="text-xs text-gray-500">{LABEL[s][1]}</p>
              {f && <p className="text-[11px] text-gray-500">Link made {format(parseISO(f.created_at), "d MMM")}{f.last_used_at ? `, last read by your calendar ${format(parseISO(f.last_used_at), "d MMM, h:mm a")}` : ", not read yet"}</p>}
            </div>
            <button onClick={() => call("POST", s)} className="btn-ghost py-0.5 text-xs">{f ? "Make a new link" : "Make my link"}</button>
            {f && <button onClick={() => call("DELETE", s)} className="text-xs text-gray-500 underline">Switch off</button>}
            {url?.scope === s && (
              <div className="w-full space-y-1">
                <div className="flex gap-2">
                  <input readOnly value={url.url} className="input flex-1 font-mono text-[11px]" onFocus={(e) => e.target.select()} aria-label="Calendar link" />
                  <button onClick={() => { navigator.clipboard.writeText(url.url); setCopied(true); }} className="btn-primary py-0.5 text-xs">{copied ? "Copied" : "Copy"}</button>
                </div>
                <p className="text-[11px] text-amber-700">Copy it now: for safety the Hub only shows the full link once.</p>
              </div>
            )}
          </div>
        );
      })}
      {err && <p className="text-xs text-red-600">{err}</p>}
    </div>
  );
}

import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { SUGGESTED, processKnowledgeQueue, queueRefreshes } from "@/lib/knowledgegen";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {topic, country?, market_id?} queues one playbook; POST {suggested: true} queues the suggested set.
export async function POST(req: Request) {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  // POST {refresh: [knowledge ids]} re-checks those pages against current sources now
  if (Array.isArray(b.refresh)) {
    // only pages this person can see (RLS on their own session)
    const asked = b.refresh.map(String).slice(0, 20);
    const ids = ((await sbServer().from("knowledge").select("id").in("id", asked)).data ?? []).map((k) => k.id);
    if (!ids.length) return NextResponse.json({ error: "Not found" }, { status: 404 });
    const queued = await queueRefreshes(db, { ids, max: ids.length, createdBy: auth.me.id });
    if (queued) waitUntil(processKnowledgeQueue(db));
    return NextResponse.json({ ok: true, queued });
  }
  const topics: { topic: string; country: string | null; market_id: string | null }[] = b.suggested
    ? SUGGESTED.map((s) => ({ topic: s.topic, country: s.country, market_id: null }))
    : [{ topic: String(b.topic ?? "").trim().slice(0, 500), country: b.country ? String(b.country).slice(0, 60) : null, market_id: b.market_id || null }];
  if (!topics[0]?.topic) return NextResponse.json({ error: "Type a topic" }, { status: 400 });
  // a playbook for a market must be for one this person can see
  if (topics[0].market_id && !(await sbServer().from("markets").select("id").eq("id", topics[0].market_id).maybeSingle()).data)
    return NextResponse.json({ error: "Not found" }, { status: 404 });
  const { data: open } = await db.from("knowledge_jobs").select("topic").in("status", ["queued", "running"]);
  const fresh = topics.filter((t) => !(open ?? []).some((o) => o.topic === t.topic));
  if (fresh.length) await db.from("knowledge_jobs").insert(fresh.map((t) => ({ ...t, status: "queued", created_by: auth.me.id })));
  waitUntil(processKnowledgeQueue(db));
  return NextResponse.json({ ok: true, queued: fresh.length });
}

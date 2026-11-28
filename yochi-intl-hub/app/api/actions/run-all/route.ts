import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { cancelBatch, processQueue, queueAll } from "@/lib/agentqueue";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {action_ids} queues "Do it" on every listed open action; POST {cancel: batch_id} stops the rest.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  if (b.cancel) {
    await cancelBatch(db, String(b.cancel));
    return NextResponse.json({ ok: true });
  }
  const ids: string[] = Array.isArray(b.action_ids) ? b.action_ids.map(String) : [];
  if (!ids.length) return NextResponse.json({ error: "No actions" }, { status: 400 });
  const res = await queueAll(db, ids, auth.me.id, b.mode === "propose" ? "propose" : "execute");
  waitUntil(processQueue(db));
  return NextResponse.json({ ok: true, ...res });
}

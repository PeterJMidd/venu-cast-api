import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { answerQuestion } from "@/lib/ask";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// Ask the Hub: store the question, research the answer in the background;
// the page polls intl.questions until it is answered.
export async function POST(req: Request) {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });
  const b = await req.json().catch(() => ({}));
  const question = String(b.question ?? "").trim().slice(0, 2000);
  if (!question) return NextResponse.json({ error: "Type a question" }, { status: 400 });

  const db = sbAdmin();
  const { count } = await db.from("questions").select("id", { count: "exact", head: true })
    .eq("asked_by", auth.me.id).eq("status", "pending").gte("created_at", new Date(Date.now() - 15 * 60_000).toISOString());
  if ((count ?? 0) >= 3) return NextResponse.json({ error: "You have 3 questions still being researched. Wait for one to finish." }, { status: 429 });

  const { data, error } = await sbServer().from("questions")
    .insert({ asked_by: auth.me.id, question, market_id: b.market_id || null }).select("id").single();
  if (error) return NextResponse.json({ error: error.message }, { status: 400 });
  waitUntil(answerQuestion(db, data.id));
  return NextResponse.json({ ok: true, id: data.id });
}

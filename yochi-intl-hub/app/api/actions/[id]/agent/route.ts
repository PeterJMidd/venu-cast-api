import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { runAgent } from "@/lib/agent";
import { sbAdmin, sbServer } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// Start an agent run on an action. Returns at once with the run id; the run
// continues in the background and the page polls intl.agent_runs.
export async function POST(req: Request, { params }: { params: { id: string } }) {
  const b = await req.json().catch(() => ({}));
  const mode = ["propose", "research", "execute"].includes(b.mode) ? b.mode : "propose";
  const auth = await requireUser(mode === "execute" ? "member" : "viewer");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });

  // the caller must be able to see this action (RLS check as the user)
  const { data: visible } = await sbServer().from("actions").select("id").eq("id", params.id).maybeSingle();
  if (!visible) return NextResponse.json({ error: "Action not found" }, { status: 404 });

  const db = sbAdmin();
  const { data: busy } = await db.from("agent_runs").select("id").eq("action_id", params.id).eq("status", "running")
    .gte("created_at", new Date(Date.now() - 15 * 60_000).toISOString()).limit(1);
  if (busy?.length) return NextResponse.json({ error: "The agent is already working on this action" }, { status: 409 });

  const question = typeof b.question === "string" ? b.question.trim().slice(0, 2000) : null;
  if (mode === "research" && !question) return NextResponse.json({ error: "Type a question" }, { status: 400 });
  const { data: run, error } = await db.from("agent_runs")
    .insert({ action_id: params.id, mode, question, created_by: auth.me.id }).select("id").single();
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  waitUntil(runAgent(db, run.id));
  return NextResponse.json({ ok: true, run_id: run.id });
}

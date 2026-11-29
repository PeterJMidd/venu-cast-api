import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { checkHealth } from "@/lib/health";
import { stepLabel } from "@/lib/stepsplan";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET: the Hub's health checks (jobs, queues, morning outputs, email feed) and the latest day's morning steps
export async function GET() {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  try {
    const db = sbAdmin();
    const [checks, { data: last }, { data: markets }] = await Promise.all([
      checkHealth(db),
      db.from("daily_steps").select("run_date").order("run_date", { ascending: false }).limit(1).maybeSingle(),
      db.from("markets").select("id,name"),
    ]);
    const name = (id: string) => markets?.find((m) => m.id === id)?.name ?? id;
    const { data: rows } = last ? await db.from("daily_steps").select("id,run_date,seq,step,status,attempts,started_at,finished_at,error,stats").eq("run_date", last.run_date).order("seq") : { data: [] };
    return NextResponse.json({ checks, steps: (rows ?? []).map((r) => ({ ...r, label: stepLabel(r.step, name) })) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 500 });
  }
}

// POST { rerun: <step id> }: queue a failed or skipped step to run again (the steps runner picks it up within 5 minutes)
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  const { rerun } = await req.json().catch(() => ({}));
  if (!Number.isInteger(rerun)) return NextResponse.json({ error: "rerun must be a step id" }, { status: 400 });
  const db = sbAdmin();
  const { data, error } = await db.from("daily_steps").update({ status: "pending", attempts: 0, error: null, finished_at: null })
    .eq("id", rerun).in("status", ["failed", "skipped"]).select("id,step").maybeSingle();
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  if (!data) return NextResponse.json({ error: "Only a failed or skipped step can be run again" }, { status: 409 });
  await db.from("audit_log").insert({ table_name: "daily_steps", row_id: String(data.id), op: "RERUN", actor_id: auth.me.id, new_row: { step: data.step, status: "pending" } as never });
  return NextResponse.json({ ok: true });
}

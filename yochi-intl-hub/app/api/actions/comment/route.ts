import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin, sbServer } from "@/lib/supabase/server";
import { pushComment, type Mention } from "@/lib/asanacomments";

export const fetchCache = "force-no-store";

// POST {action_id, body, mentions: [{gid, name}]}: add a comment to a task and post it to the
// linked Asana task now, with the tagged people as Asana mentions (Asana notifies them).
export async function POST(req: Request) {
  const auth = await requireUser("member");
  if ("error" in auth) return auth.error;
  const b = await req.json().catch(() => ({}));
  const body = String(b.body ?? "").trim().slice(0, 10000);
  if (!body) return NextResponse.json({ error: "Write a comment" }, { status: 400 });
  // the person must be able to see the task (their own access rules)
  const { data: action } = await sbServer().from("actions").select("id").eq("id", String(b.action_id ?? "")).maybeSingle();
  if (!action) return NextResponse.json({ error: "Task not found" }, { status: 404 });
  const mentions: Mention[] = (Array.isArray(b.mentions) ? b.mentions : [])
    .filter((m: Mention) => m && /^\d+$/.test(String(m.gid)) && body.includes(`@${m.name}`))
    .map((m: Mention) => ({ gid: String(m.gid), name: String(m.name).slice(0, 120) })).slice(0, 20);
  const db = sbAdmin();
  const { data: c, error } = await db.from("comments").insert({ action_id: action.id, author_id: auth.me.id, body, mentions }).select("id").single();
  if (error || !c) return NextResponse.json({ error: error?.message ?? "Could not save" }, { status: 500 });
  let asana: "posted" | "not linked" | "will retry" = "not linked";
  try { asana = (await pushComment(db, c.id)) ? "posted" : "not linked"; } catch { asana = "will retry"; }
  return NextResponse.json({ ok: true, id: c.id, asana });
}

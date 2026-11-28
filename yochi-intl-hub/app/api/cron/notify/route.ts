import { NextResponse } from "next/server";
import { cronOk } from "@/lib/auth";
import { actionRow, sendMail, wrap } from "@/lib/mail";
import { sbAdmin } from "@/lib/supabase/server";
import { signedInIds } from "@/lib/people";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// Sends queued "assigned to you" / "new update" emails, one email per person.
export async function GET(req: Request) {
  console.log("[cron/notify] start", { auth: cronOk(req) });
  if (!cronOk(req)) return NextResponse.json({ error: "unauthorised" }, { status: 401 });
  const db = sbAdmin();
  const { data: queue, error: qErr } = await db.from("notify_outbox")
    .select("id, kind, user_id, action_id, profiles!notify_outbox_user_id_fkey(email,full_name,is_active), actions(id,title,due_date,market_id)")
    .is("sent_at", null).in("kind", ["assigned", "comment"]).limit(500);
  if (qErr) console.error("[cron/notify] queue query failed", qErr.message);
  type Row = { id: number; kind: string; user_id: string; profiles: { email: string; full_name: string | null; is_active: boolean } | null;
    actions: { id: string; title: string; due_date: string | null } | null };
  const byUser = new Map<string, Row[]>();
  for (const r of (queue ?? []) as unknown as Row[]) byUser.set(r.user_id, [...(byUser.get(r.user_id) ?? []), r]);

  let sent = 0;
  const active = byUser.size ? await signedInIds(db) : new Set<string>();
  for (const rows of byUser.values()) {
    const p = rows[0].profiles;
    const ids = rows.map((r) => r.id);
    if (p?.is_active && active.has(rows[0].user_id) && rows.some((r) => r.actions)) {
      const assigned = rows.filter((r) => r.kind === "assigned" && r.actions);
      const updates = rows.filter((r) => r.kind === "comment" && r.actions);
      const html = wrap(
        assigned.length ? `${assigned.length} action${assigned.length > 1 ? "s" : ""} assigned to you` : "New updates on your actions",
        (assigned.length ? `<p style="font-size:13px">Assigned to you:</p><table>${assigned.map((r) => actionRow(r.actions!)).join("")}</table>` : "") +
        (updates.length ? `<p style="font-size:13px">New updates:</p><table>${updates.map((r) => actionRow(r.actions!)).join("")}</table>` : ""));
      try {
        await sendMail(p.email, assigned.length ? "New international actions for you" : "Updates on your international actions", html);
        sent++;
      } catch (e) {
        console.error("notify", p.email, e);
        continue; // leave unsent, retry next run
      }
    }
    await db.from("notify_outbox").update({ sent_at: new Date().toISOString() }).in("id", ids);
  }
  console.log("[cron/notify] done", { people: byUser.size, sent });
  return NextResponse.json({ ok: true, people: byUser.size, sent });
}

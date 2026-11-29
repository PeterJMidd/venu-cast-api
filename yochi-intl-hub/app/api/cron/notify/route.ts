import { NextResponse } from "next/server";
import { heartbeat } from "@/lib/health";
import { cronOk } from "@/lib/auth";
import { actionRow, esc, sendMail, wrap } from "@/lib/mail";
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
    .select("id, kind, user_id, action_id, payload, profiles!notify_outbox_user_id_fkey(email,full_name,is_active), actions(id,title,due_date,market_id)")
    .is("sent_at", null).in("kind", ["assigned", "comment", "at_risk"]).limit(500);
  if (qErr) console.error("[cron/notify] queue query failed", qErr.message);
  type Row = { id: number; kind: string; user_id: string; payload: { risk?: string; note?: string; next_step?: string } | null; profiles: { email: string; full_name: string | null; is_active: boolean } | null;
    actions: { id: string; title: string; due_date: string | null } | null };
  const byUser = new Map<string, Row[]>();
  for (const r of (queue ?? []) as unknown as Row[]) byUser.set(r.user_id, [...(byUser.get(r.user_id) ?? []), r]);

  let sent = 0;
  const sendErrors: string[] = [];
  const active = byUser.size ? await signedInIds(db) : new Set<string>();
  for (const rows of byUser.values()) {
    const p = rows[0].profiles;
    const ids = rows.map((r) => r.id);
    if (p?.is_active && active.has(rows[0].user_id) && rows.some((r) => r.actions)) {
      const assigned = rows.filter((r) => r.kind === "assigned" && r.actions);
      const updates = rows.filter((r) => r.kind === "comment" && r.actions);
      const risk = rows.filter((r) => r.kind === "at_risk" && r.actions);
      const html = wrap(
        assigned.length ? `${assigned.length} action${assigned.length > 1 ? "s" : ""} assigned to you` : risk.length && !updates.length ? "Your actions that may miss their date" : "New updates on your actions",
        (risk.length ? `<p style="font-size:13px">These may not land by their due date:</p><table>${risk.map((r) => actionRow(r.actions!, r.payload?.risk === "late")
          + `<tr><td></td><td style="padding:0 0 8px;font-size:12px;color:#555">${esc(r.payload?.note ?? "")}${r.payload?.next_step ? `<br><b>Next step:</b> ${esc(r.payload.next_step)}` : ""}</td></tr>`).join("")}</table>` : "") +
        (assigned.length ? `<p style="font-size:13px">Assigned to you:</p><table>${assigned.map((r) => actionRow(r.actions!)).join("")}</table>` : "") +
        (updates.length ? `<p style="font-size:13px">New updates:</p><table>${updates.map((r) => actionRow(r.actions!)).join("")}</table>` : ""));
      try {
        await sendMail(p.email, assigned.length ? "New international actions for you" : risk.length && !updates.length ? "International actions at risk of missing their date" : "Updates on your international actions", html);
        sent++;
      } catch (e) {
        console.error("notify", p.email, e);
        sendErrors.push(e instanceof Error ? e.message : String(e));
        continue; // leave unsent, retry next run
      }
    }
    await db.from("notify_outbox").update({ sent_at: new Date().toISOString() }).in("id", ids);
  }
  console.log("[cron/notify] done", { people: byUser.size, sent });
  const errs = [qErr?.message, ...sendErrors.map((m) => `sending failed: ${m}`)].filter(Boolean);
  await heartbeat(db, "notify", { ok: errs.length === 0, error: errs.join(" | ") || null, stats: { people: byUser.size, sent, send_failures: sendErrors.length } });
  return NextResponse.json({ ok: true, people: byUser.size, sent });
}

import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";
import { AREAS, matchEvidence, queueAudit } from "@/lib/auditchecklist";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const ACTIVE_STAGES = ["trading", "setting_up", "signed"];   // markets with entities to audit
const FREQ = ["once", "monthly", "quarterly", "half_yearly", "annual", "ongoing"];

// POST { queue: <market id> | "group" | "all" }   admin: draft or refresh the checklist by research (the agents cron runs it)
// POST { match: <market id> | "group" }           admin: look for the saved copies in SharePoint again
// POST { add: { market_id, area, title, ... } }   member with access to the market: add an item by hand
// POST { remove: <item id> }                       admin: remove an item (kept in the audit log)
export async function POST(req: Request) {
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  if (b.queue !== undefined || b.match !== undefined || b.remove !== undefined) {
    const auth = await requireUser("admin");
    if ("error" in auth) return auth.error;
    if (b.queue === "all") {
      const { data: mk } = await db.from("markets").select("id").eq("is_active", true).in("stage", ACTIVE_STAGES);
      let queued = 0;
      for (const m of [...(mk ?? []).map((x) => x.id as string | null), null]) if ((await queueAudit(db, m, auth.me.id)).queued) queued++;
      return NextResponse.json({ ok: true, queued, note: "The Hub researches one market at a time, about 5-10 minutes each, within the daily AI cap." });
    }
    if (b.queue !== undefined) {
      const r = await queueAudit(db, b.queue === "group" ? null : String(b.queue), auth.me.id);
      return NextResponse.json({ ok: true, ...r });
    }
    if (b.match !== undefined) {
      waitUntil(matchEvidence(db, b.match === "group" ? null : String(b.match)).catch((e) => console.error("[audit match]", e)));
      return NextResponse.json({ ok: true });
    }
    const { error } = await db.from("audit_items").delete().eq("id", String(b.remove));
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });
    return NextResponse.json({ ok: true });
  }
  if (b.add) {
    const auth = await requireUser("member");
    if ("error" in auth) return auth.error;
    const a = b.add as Record<string, unknown>;
    const market_id = a.market_id ? String(a.market_id) : null;
    const s = (v: unknown, n: number) => (typeof v === "string" && v.trim() ? v.trim().slice(0, n) : null);
    const title = s(a.title, 200), area = String(a.area ?? "");
    if (!title || !(AREAS as readonly string[]).includes(area)) return NextResponse.json({ error: "Give the item a title and an area" }, { status: 400 });
    if (market_id && auth.me.role !== "admin") {
      const { data: p } = await db.from("profiles").select("all_markets").eq("id", auth.me.id).single();
      const { data: acc } = await db.from("market_access").select("market_id").eq("user_id", auth.me.id).eq("market_id", market_id).maybeSingle();
      if (!p?.all_markets && !acc) return NextResponse.json({ error: "You don't have access to this market" }, { status: 403 });
    }
    const { data, error } = await db.from("audit_items").insert({
      market_id, area, title, detail: s(a.detail, 2000), evidence: s(a.evidence, 500), authority: s(a.authority, 200), entity: s(a.entity, 200),
      period: s(a.period, 60), frequency: FREQ.includes(String(a.frequency)) ? a.frequency : "annual", owed_by: a.owed_by === "partner" ? "partner" : "us",
      source: "manual", confidence: "high", sort: 900,
    }).select("id").single();
    if (error) return NextResponse.json({ error: /duplicate|unique/i.test(error.message) ? "That item is already on this market's checklist" : error.message }, { status: 400 });
    return NextResponse.json({ ok: true, id: data?.id });
  }
  return NextResponse.json({ error: "Nothing to do" }, { status: 400 });
}

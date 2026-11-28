import { NextResponse } from "next/server";
import { waitUntil } from "@vercel/functions";
import { requireUser } from "@/lib/auth";
import { processObligationQueue } from "@/lib/obligationverify";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const maxDuration = 800;

// POST {market: "<code>" | "GRP" | "all"} queues a check of that market's compliance
// dates (all = every market with active obligations). Two run at a time.
export async function POST(req: Request) {
  const auth = await requireUser("admin");
  if ("error" in auth) return auth.error;
  if (!process.env.ANTHROPIC_API_KEY) return NextResponse.json({ error: "The AI key is not configured" }, { status: 503 });
  const b = await req.json().catch(() => ({}));
  const db = sbAdmin();
  const { data: obs } = await db.from("obligations").select("market_id").eq("is_active", true);
  const withObs = [...new Set((obs ?? []).map((o) => o.market_id as string | null))];
  const { data: markets } = await db.from("markets").select("id,code");
  const code = String(b.market ?? "");
  const targets = code === "all" ? withObs
    : code === "GRP" ? [null] : [markets?.find((m) => m.code === code)?.id ?? "missing"];
  if (targets.includes("missing")) return NextResponse.json({ error: "Market not found" }, { status: 404 });
  const { data: open } = await db.from("obligation_verifications").select("market_id").in("status", ["queued", "running"]);
  const busy = new Set((open ?? []).map((o) => o.market_id ?? "GRP"));
  const fresh = targets.filter((t) => !busy.has(t ?? "GRP") && withObs.includes(t));
  if (fresh.length) await db.from("obligation_verifications").insert(fresh.map((t) => ({ market_id: t, status: "queued", created_by: auth.me.id })));
  waitUntil(processObligationQueue(db));
  return NextResponse.json({ ok: true, queued: fresh.length });
}

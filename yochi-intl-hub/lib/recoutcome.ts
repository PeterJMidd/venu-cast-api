// Records whether a person agreed with the Hub's recommendation when they decided an item (server only).
// Never blocks a decision: a failed write is logged and ignored.
import type { sbAdmin } from "./supabase/server";

type Db = ReturnType<typeof sbAdmin>;
type Rec = { action?: string; confidence?: string; reason?: string } | null | undefined;

export async function recordOutcome(db: Db, o: { source: "document" | "compliance" | "urgent" | "fee" | "contact" | "proposal"; item_ref: string; market_id: string | null;
  title: string; rec: Rec; decision: "accept" | "keep"; who: string }) {
  if (!o.rec?.action || !["accept", "keep"].includes(o.rec.action)) return;
  const { error } = await db.from("rec_outcomes").insert({ source: o.source, item_ref: o.item_ref, market_id: o.market_id, title: o.title.slice(0, 300),
    rec_action: o.rec.action, rec_confidence: o.rec.confidence ?? "medium", rec_reason: (o.rec.reason ?? "").slice(0, 400), decision: o.decision, decided_by: o.who.slice(0, 120) });
  if (error) console.error("[rec outcome]", error.message);
}

// agreement rate by source x confidence (for the Learning page)
export function agreementTable(rows: { source: string; rec_confidence: string; agreed: boolean }[]) {
  const t = new Map<string, { agreed: number; total: number }>();
  for (const r of rows) for (const k of [`${r.source}|${r.rec_confidence}`, `${r.source}|all`, `all|${r.rec_confidence}`, "all|all"]) {
    const v = t.get(k) ?? { agreed: 0, total: 0 };
    v.total++; if (r.agreed) v.agreed++;
    t.set(k, v);
  }
  return t;
}

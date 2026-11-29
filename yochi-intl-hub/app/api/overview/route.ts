import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { sbAdmin } from "@/lib/supabase/server";

export const fetchCache = "force-no-store";
export const dynamic = "force-dynamic";

// GET: whole-system counts for the "How the Hub works" page. Counts only (no content), and only for people who see
// every market - others get the page without the numbers.
export async function GET() {
  const auth = await requireUser("viewer");
  if ("error" in auth) return auth.error;
  const db = sbAdmin();
  const { data: p } = await db.from("profiles").select("role,all_markets").eq("id", auth.me.id).single();
  if (!(p?.role === "admin" || p?.all_markets)) return NextResponse.json({ numbers: null });
  const head = { count: "exact" as const, head: true };
  const c = async (q: PromiseLike<{ count: number | null }>) => (await q).count ?? 0;
  const [markets, emails, relevant, docs, reviews, tasks, open, asana, rules, drafts, deadlines, firms, contacts, decided] = await Promise.all([
    c(db.from("markets").select("id", head).eq("is_active", true)),
    c(db.from("email_items").select("id", head)),
    c(db.from("email_items").select("id", head).gt("relevance", 0)),
    c(db.from("source_files").select("item_id", head).is("deleted_at", null)),
    c(db.from("source_reviews").select("id", head)),
    c(db.from("actions").select("id", head)),
    c(db.from("actions").select("id", head).not("status", "in", "(done,cancelled)")),
    c(db.from("actions").select("id", head).not("asana_gid", "is", null)),
    c(db.from("learned_rules").select("id", head).eq("status", "active")),
    c(db.from("email_drafts").select("id", head)),
    c(db.from("events").select("id", head).eq("kind", "deadline")),
    c(db.from("firms").select("id", head)),
    c(db.from("contacts").select("id", head).eq("approved", true)),
    c(db.from("rec_outcomes").select("id", head)),
  ]);
  return NextResponse.json({ numbers: { markets, emails, relevant, docs, reviews, tasks, open, asana, rules, drafts, deadlines, firms, contacts, decided } });
}

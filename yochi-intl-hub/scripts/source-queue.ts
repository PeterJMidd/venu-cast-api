import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  for (const s of ["changed", "queued", "reviewing", "reviewed", "skipped", "failed", "new"]) {
    const { count } = await db.from("source_files").select("*", { count: "exact", head: true }).eq("review_status", s).is("deleted_at", null);
    console.log(s, count);
  }
  const since = new Date(Date.now() - 3 * 864e5).toISOString();
  const { count: rv } = await db.from("source_reviews").select("*", { count: "exact", head: true }).gte("created_at", since);
  console.log("reviews last 3 days:", rv);
  const { data } = await db.from("source_reviews").select("created_at").order("created_at", { ascending: false }).limit(5);
  console.log("latest reviews:", JSON.stringify(data?.map((d) => d.created_at)));
}
main().catch((e) => { console.error(e); process.exit(1); });

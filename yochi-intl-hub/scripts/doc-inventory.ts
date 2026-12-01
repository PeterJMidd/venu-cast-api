// Inventory of what the Hub knows per market: saved files, reviews, documents register, firms.
import { sbAdmin } from "../lib/supabase/server";
async function all<T>(q: (a: number, b: number) => any): Promise<T[]> { const out: T[] = []; for (let a = 0; ; a += 1000) { const { data, error } = await q(a, a + 999); if (error) throw error; out.push(...data); if (data.length < 1000) break; } return out; }
async function main() {
  const db = sbAdmin();
  const { data: mk } = await db.from("markets").select("id,code,name,stage,entities,partner_name,sharepoint_folder,is_active").order("sort");
  const files = await all<any>((a, b) => db.from("source_files").select("market_id,top_folder,review_status,deleted_at,name").is("deleted_at", null).range(a, b));
  const revs = await all<any>((a, b) => db.from("source_reviews").select("market_id").range(a, b));
  const docs = await all<any>((a, b) => db.from("documents").select("market_id,doc_type,version_status").range(a, b));
  const { data: firms } = await db.from("firms").select("name,category,country,markets,handles");
  for (const m of mk ?? []) {
    const f = files.filter((x) => x.market_id === m.id);
    console.log(m.code.padEnd(7), m.stage.padEnd(12), "files", String(f.length).padStart(5), "reviewed", String(f.filter((x) => x.review_status === "reviewed").length).padStart(4), "reviews", revs.filter((x) => x.market_id === m.id).length, "docs", docs.filter((x) => x.market_id === m.id).length, "|", m.sharepoint_folder, "|", (m.entities ?? "").slice(0, 60));
  }
  console.log("no-market files", files.filter((x) => !x.market_id).length, "top folders:", JSON.stringify(files.reduce((a: any, x) => ((a[x.top_folder] = (a[x.top_folder] ?? 0) + 1), a), {})));
  console.log("doc types", JSON.stringify(docs.reduce((a: any, x) => ((a[`${x.doc_type}/${x.version_status}`] = (a[`${x.doc_type}/${x.version_status}`] ?? 0) + 1), a), {})));
  console.log("firms", firms?.length); for (const f of firms ?? []) if (!["supplier", "internal", "government"].includes(f.category)) console.log("  ", f.category.padEnd(10), f.country.padEnd(12), (f.markets ?? []).join(",").padEnd(18), f.name, "-", (f.handles ?? "").slice(0, 70));
}
main().catch((e) => { console.error(e); process.exit(1); });

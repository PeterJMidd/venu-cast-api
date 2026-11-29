// Live check for the 1,000-row paging change: runs the read-only entry points that now page, and compares a few paged
// reads with exact row counts. Writes nothing except the hourly Trends snapshot gatherExec already makes.
import { sbAdmin } from "../lib/supabase/server";
import { selectAll } from "../lib/pages";
import { summariseDecisions } from "../lib/decisioncount";
import { selectDaily } from "../lib/dailyimprove";
import { gatherExec } from "../lib/execupdate";

async function main() {
  const db = sbAdmin();
  const exact = async (t: string, f?: (q: any) => any) => {
    let q: any = db.from(t).select("*", { count: "exact", head: true });
    if (f) q = f(q);
    return (await q).count as number;
  };
  const files = await selectAll((a, b) => db.from("source_files").select("review_status").is("deleted_at", null).order("item_id").range(a, b));
  console.log("source_files (not deleted): paged", files.length, "exact", await exact("source_files", (q) => q.is("deleted_at", null)));
  const by: Record<string, number> = {};
  for (const f of files) by[f.review_status] = (by[f.review_status] ?? 0) + 1;
  console.log("  by status", JSON.stringify(by));
  const audit = await selectAll((a, b) => db.from("audit_log").select("id").order("at").order("id").range(a, b));
  console.log("audit_log: paged", audit.length, "exact", await exact("audit_log"), "distinct", new Set(audit.map((r) => r.id)).size);
  const emails = await selectAll((a, b) => db.from("email_items").select("id").order("id").range(a, b));
  console.log("email_items: paged", emails.length, "exact", await exact("email_items"));
  const checklist = await selectAll((a, b) => db.from("checklist_items").select("id").order("sort").order("id").range(a, b));
  console.log("checklist_items: paged", checklist.length, "exact", await exact("checklist_items"), "distinct", new Set(checklist.map((r) => r.id)).size);

  let t = Date.now();
  const d = await summariseDecisions(db);
  console.log("summariseDecisions OK", Math.round((Date.now() - t) / 1000), "s", JSON.stringify(d).slice(0, 300));
  t = Date.now();
  const s = await selectDaily(db);
  console.log("selectDaily OK", Math.round((Date.now() - t) / 1000), "s refresh", s.refresh.length, "progress", s.progress.length);
  t = Date.now();
  const e = await gatherExec(db);
  console.log("gatherExec OK", Math.round((Date.now() - t) / 1000), "s keys", Object.keys(e).join(","));
}
main().catch((e) => { console.error("FAILED", e); process.exit(1); });

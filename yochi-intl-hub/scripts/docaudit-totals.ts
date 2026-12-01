// Totals of the document & set-up review across markets.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin(); const rows: any[] = [];
  for (let a = 0; ; a += 1000) { const { data } = await db.from("audit_records").select("market_id,section,status,issues,url").range(a, a + 999); rows.push(...(data ?? [])); if (!data || data.length < 1000) break; }
  const docs = rows.filter((r) => r.section === "documents");
  const c = (f: (r: any) => boolean) => rows.filter(f).length;
  console.log("rows", rows.length, "docs", docs.length, "linked", docs.filter((r) => r.url).length, "executed", c((r) => r.status === "executed"), "not_found", c((r) => r.status === "not_found"),
    "not fully signed", c((r) => ["draft", "unsigned", "part_signed"].includes(r.status)), "setup", rows.length - docs.length, "missing", c((r) => r.status === "missing"), "unknown", c((r) => r.status === "unknown"), "issues", c((r) => !!r.issues));
}
main().catch((e) => { console.error(e); process.exit(1); });

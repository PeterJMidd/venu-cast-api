// Load a document & set-up review into intl.audit_records. DIR holds <group>.audit.json files written by the review
// (see the brief in the session scratchpad: one entry per market code with documents[], setup[] and a summary).
// Every link must be a SharePoint link the Hub's index knows (intl.source_files.web_url) - anything else is dropped.
// Re-running updates rows in place and keeps people's ticks (reviewed / issue cleared); review rows that are no longer
// in the file are removed unless someone reviewed them; rows added by hand are never touched.
// FILES=SG.audit.json,UK.audit.json (default: every *.audit.json in DIR). DRY=1 to only report.
import { readdirSync, readFileSync } from "fs";
import { sbAdmin } from "../lib/supabase/server";

const DOC_CATS = ["formation", "governance", "agreements", "property", "ip", "regulatory", "banking", "insurance", "finance", "plans", "employment"];
const SETUP_CATS = ["advisers", "systems", "operations"];
const DOC_STATUS = ["executed", "final", "part_signed", "unsigned", "draft", "superseded", "not_found", "not_needed", "unclear"];
const SETUP_STATUS = ["in_place", "partial", "missing", "unknown", "not_needed"];
const s = (v: unknown, n: number) => (typeof v === "string" && v.trim() ? v.trim().slice(0, n) : null);
const date = (v: unknown) => (typeof v === "string" && /^\d{4}-\d{2}-\d{2}$/.test(v) && !isNaN(Date.parse(v)) ? v : null);
const k = (sec: string, cat: string, title: string) => `${sec}|${cat}|${title.toLowerCase()}`;

async function main() {
  const db = sbAdmin();
  const dir = process.env.DIR!;
  const files = process.env.FILES ? process.env.FILES.split(",") : readdirSync(dir).filter((f) => f.endsWith(".audit.json"));
  const { data: mk } = await db.from("markets").select("id,code");
  const known = new Set<string>();
  for (let a = 0; ; a += 1000) {
    const { data } = await db.from("source_files").select("web_url").not("web_url", "is", null).range(a, a + 999);
    for (const r of data ?? []) known.add(r.web_url);
    if (!data || data.length < 1000) break;
  }
  for (const f of files) {
    const j = JSON.parse(readFileSync(`${dir}/${f}`, "utf8"));
    for (const m of j.markets ?? []) {
      const market_id = m.code === "GROUP" ? null : mk?.find((x) => x.code === m.code)?.id;
      if (market_id === undefined) { console.log(f, "unknown market code", m.code); continue; }
      const rows: Record<string, unknown>[] = [];
      let dropped = 0, fixed = 0;
      const link = (u: unknown) => { const x = s(u, 1000); if (x && !known.has(x)) { dropped++; return null; } return x; };
      (m.documents ?? []).forEach((d: any, i: number) => {
        const category = DOC_CATS.includes(d.category) ? d.category : "agreements";
        let status = DOC_STATUS.includes(d.status) ? d.status : "unclear";
        const url = link(d.url);
        if (!url && !["not_found", "not_needed"].includes(status) && !d.path) { status = "not_found"; fixed++; }
        const title = s(d.title, 200); if (!title) return;
        rows.push({ market_id, section: "documents", category, title, counterparty: s(d.counterparty, 300), doc_date: date(d.doc_date), status,
          sharepoint_path: s(d.path, 600), url, issues: s(d.issues, 2000), notes: s(d.notes, 3000), source: "review", sort: (DOC_CATS.indexOf(category) + 1) * 1000 + i });
      });
      (m.setup ?? []).forEach((d: any, i: number) => {
        const category = SETUP_CATS.includes(d.area) ? d.area : "operations";
        const title = s(d.item, 200); if (!title) return;
        const detail = [s(d.detail, 2500)].filter(Boolean).join("");
        rows.push({ market_id, section: "setup", category, title, counterparty: s(d.provider, 300), doc_date: null,
          status: SETUP_STATUS.includes(d.status) ? d.status : "unknown", sharepoint_path: s(d.evidence_path, 600), url: link(d.evidence_url),
          issues: s(d.issues, 2000), notes: detail || null, source: "review", sort: (SETUP_CATS.indexOf(category) + 1) * 1000 + i });
      });
      // de-duplicate within the file (same section/category/title): keep the first
      const seen = new Set<string>(); const uniq = rows.filter((r) => { const x = k(r.section as string, r.category as string, r.title as string); if (seen.has(x)) return false; seen.add(x); return true; });
      let q = db.from("audit_records").select("id,section,category,title,source,reviewed,issue_cleared");
      q = market_id ? q.eq("market_id", market_id) : q.is("market_id", null);
      const { data: existing } = await q;
      const byKey = new Map((existing ?? []).map((e) => [k(e.section, e.category, e.title), e]));
      let ins = 0, upd = 0, del = 0;
      if (!process.env.DRY) {
        for (const r of uniq) {
          const e = byKey.get(k(r.section as string, r.category as string, r.title as string));
          if (e && e.source === "manual") continue;
          if (e) { const { error } = await db.from("audit_records").update(r).eq("id", e.id); if (error) throw new Error(`${m.code} ${r.title}: ${error.message}`); upd++; }
          else { const { error } = await db.from("audit_records").insert(r); if (error) throw new Error(`${m.code} ${r.title}: ${error.message}`); ins++; }
        }
        for (const [key, e] of byKey) if (e.source === "review" && !e.reviewed && !e.issue_cleared && !seen.has(key)) { await db.from("audit_records").delete().eq("id", e.id); del++; }
        if (s(m.summary, 4000)) await db.from("audit_record_reviews").insert({ market_id, summary: s(m.summary, 4000) });
      }
      const st = (sec: string) => JSON.stringify(uniq.filter((r) => r.section === sec).reduce((a: any, r) => ((a[r.status as string] = (a[r.status as string] ?? 0) + 1), a), {}));
      console.log(`${m.code.padEnd(7)} docs ${st("documents")} setup ${st("setup")} | +${ins} ~${upd} -${del} | links dropped ${dropped}${fixed ? `, ${fixed} with no copy -> not_found` : ""}`);
    }
  }
}
main().catch((e) => { console.error(e); process.exit(1); });

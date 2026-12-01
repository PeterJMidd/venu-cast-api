// Export, per audit market, the context a document/setup review needs: every saved file (path -> SharePoint link),
// the Hub's earlier document reviews, the documents register, firms and contacts, market facts and knowledge titles.
import { writeFileSync } from "fs";
import { sbAdmin } from "../lib/supabase/server";
async function all<T>(q: (a: number, b: number) => any): Promise<T[]> { const out: T[] = []; for (let a = 0; ; a += 1000) { const { data, error } = await q(a, a + 999); if (error) throw error; out.push(...data); if (data.length < 1000) break; } return out; }
const OUT = process.env.OUT!;
const GROUPS: Record<string, { markets: string[]; folders: string[] }> = {
  SG: { markets: ["SG"], folders: ["21. Singapore"] },
  UK: { markets: ["UK"], folders: ["20. UK"] },
  US: { markets: ["US", "US-TX"], folders: ["10. USA Corporate", "11. USA Texas"] },
  USB: { markets: ["US-FL", "US-NY"], folders: ["12. USA Florida", "13. USA New York"] },
  SEA: { markets: ["SEA", "SEA-TH", "SEA-MY", "SEA-VN", "SEA-PH", "SEA-ID"], folders: ["22. South East Asia"] },
  HK: { markets: ["HK"], folders: ["23. Hong Kong"] },
  GROUP: { markets: ["GROUP"], folders: ["01. Group and Corporate", "03. Partner share master pack", "05. Trademarks and IP", "02. Templates and Playbooks"] },
};
async function main() {
  const db = sbAdmin();
  const { data: mk } = await db.from("markets").select("id,code,name,stage,structure,partner_name,yochi_share,entities,currency,summary,sharepoint_folder");
  const files = await all<any>((a, b) => db.from("source_files").select("item_id,path,name,web_url,modified_at,market_id").is("deleted_at", null).range(a, b));
  const revs = await all<any>((a, b) => db.from("source_reviews").select("item_id,market_id,file_name,web_url,summary,created_at").order("created_at", { ascending: false }).range(a, b));
  const docs = await all<any>((a, b) => db.from("documents").select("market_id,title,doc_type,version_status,url,doc_date,counterparty,notes").range(a, b));
  const { data: firms } = await db.from("firms").select("name,category,country,markets,handles,fee_terms,notes,fees_total,last_invoice");
  const contacts = await all<any>((a, b) => db.from("contacts").select("full_name,organisation,role_title,contact_type,country,handles,approved").eq("approved", true).range(a, b));
  const { data: know } = await db.from("knowledge").select("title,market_id");
  const latest = new Map<string, any>(); for (const r of revs) if (!latest.has(r.item_id)) latest.set(r.item_id, r);
  for (const [g, cfg] of Object.entries(GROUPS)) {
    const ms = (mk ?? []).filter((m) => cfg.markets.includes(m.code));
    const ids = new Set(ms.map((m) => m.id));
    const fl = files.filter((f) => cfg.folders.some((p) => f.path.startsWith(p)) && !f.path.startsWith("_to_delete"));
    const codes = new Set(cfg.markets);
    const out = {
      group: g, markets: g === "GROUP" ? [{ code: "GROUP", name: "Yo-Chi group (Australian entities: Yochi Pty Ltd, Yochi IP Pty Ltd, Yochi International etc.)" }] : ms,
      files: fl.map((f) => ({ path: f.path, url: f.web_url, modified: f.modified_at?.slice(0, 10), review: latest.get(f.item_id)?.summary?.slice(0, 1200) ?? null })),
      documents_register: docs.filter((d) => (g === "GROUP" ? !d.market_id : ids.has(d.market_id))),
      firms: (firms ?? []).filter((f) => g === "GROUP" ? f.country === "Australia" || (f.markets ?? []).length === 0 : (f.markets ?? []).some((c: string) => codes.has(c))),
      contacts: contacts.filter((c) => g === "GROUP" || ms.some((m) => (c.country ?? "").toLowerCase() && (m.name ?? "").toLowerCase().includes((c.country ?? "").toLowerCase()))),
      knowledge_titles: (know ?? []).filter((k) => (g === "GROUP" ? !k.market_id : ids.has(k.market_id))).map((k) => k.title),
    };
    writeFileSync(`${OUT}/${g}.context.json`, JSON.stringify(out, null, 1));
    console.log(g, "files", out.files.length, "reviewed", out.files.filter((f) => f.review).length, "register", out.documents_register.length, "firms", out.firms.length, "contacts", out.contacts.length);
  }
}
main().catch((e) => { console.error(e); process.exit(1); });

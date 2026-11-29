// How many files are in the email drop folder, how many are history exports (hist-*), and how many the Hub has processed.
import { createClient } from "@supabase/supabase-js";
import { graphToken } from "../lib/mail";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
const GRAPH = "https://graph.microsoft.com/v1.0";
(async () => {
  const token = await graphToken();
  const g = async (p: string) => (await fetch(p.startsWith("http") ? p : GRAPH + p, { headers: { authorization: `Bearer ${token}` } })).json();
  const site = await g("/sites/embraceyochi.sharepoint.com:/sites/YochiTeamSharepoint");
  const drive = await g(`/sites/${site.id}/drive`);
  const files: { id: string; name: string; size: number }[] = [];
  let url: string | null = `/drives/${drive.id}/root:/${encodeURI("ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop")}:/children?$select=id,name,size,file&$top=200`;
  while (url) { const j = await g(url); files.push(...(j.value ?? []).filter((f: { file?: unknown }) => f.file)); url = j["@odata.nextLink"] ?? null; }
  const hist = files.filter((f) => f.name.startsWith("hist-"));
  const { count } = await db.from("email_drop_files").select("file_id", { count: "exact", head: true }).in("file_id", hist.slice(0, 1000).map((f) => f.id));
  console.log(JSON.stringify({ all: files.length, history_files: hist.length, history_processed: count, avg_kb: hist.length ? Math.round(hist.reduce((a, f) => a + f.size, 0) / hist.length / 1024) : 0 }));
})();

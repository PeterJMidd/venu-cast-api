// Read-only: newest files in the email drop folder vs what the Hub has processed.
import { createClient } from "@supabase/supabase-js";
import { graphToken } from "../lib/mail";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
const GRAPH = "https://graph.microsoft.com/v1.0";
(async () => {
  const token = await graphToken();
  const g = async (p: string) => (await fetch(p.startsWith("http") ? p : GRAPH + p, { headers: { authorization: `Bearer ${token}` } })).json();
  const site = await g("/sites/embraceyochi.sharepoint.com:/sites/YochiTeamSharepoint");
  const drive = await g(`/sites/${site.id}/drive`);
  const files: { id: string; name: string; createdDateTime: string; file?: unknown }[] = [];
  let url: string | null = `/drives/${drive.id}/root:/${encodeURI("ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop")}:/children?$select=id,name,createdDateTime,file&$top=200`;
  while (url) { const j = await g(url); files.push(...j.value); url = j["@odata.nextLink"] ?? null; }
  const json = files.filter((f) => f.file && f.name.endsWith(".json")).sort((a, b) => b.createdDateTime.localeCompare(a.createdDateTime));
  console.log("drop files:", json.length, "folders:", files.filter((f) => !f.file).map((f) => f.name).join(","));
  const { data: done } = await db.from("email_drop_files").select("file_id,processed_at").in("file_id", json.slice(0, 40).map((f) => f.id));
  const seen = new Set((done ?? []).map((d) => d.file_id));
  for (const f of json.slice(0, 15)) console.log(f.createdDateTime, seen.has(f.id) ? "done" : "NEW ", f.name.slice(0, 70));
  const att = await g(`/drives/${drive.id}/root:/${encodeURI("ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop/attachments")}:/children?$select=name,createdDateTime&$top=20`);
  console.log("attachment folders:", (att.value ?? []).length, (att.value ?? []).slice(0, 5).map((a: { name: string }) => a.name).join(" | "), att.error?.code ?? "");
  const { data: runs } = await db.from("email_drop_files").select("processed_at").order("processed_at", { ascending: false }).limit(1);
  console.log("last processed:", runs?.[0]?.processed_at);
})();

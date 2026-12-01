// How many open drafts would open with the body in the Outlook link vs on the clipboard.
import { composeLink, composeUrl } from "../lib/compose";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const { data } = await sbAdmin().from("email_drafts").select("to_addresses,cc_addresses,subject,body").eq("status", "draft");
  const lens = (data ?? []).map((d) => composeUrl(d).length).sort((a, b) => a - b);
  const pasted = (data ?? []).filter((d) => composeLink(d).pasted).length;
  console.log("drafts", lens.length, "median url", lens[Math.floor(lens.length / 2)], "max", lens.at(-1), "-> clipboard:", pasted, "in link:", lens.length - pasted);
}
main().catch((e) => { console.error(e); process.exit(1); });

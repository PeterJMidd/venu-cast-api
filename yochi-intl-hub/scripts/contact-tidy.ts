// Refresh firms (fees, email counts, link people to firms) and propose duplicate-contact merges.
// Run: py scripts/run-live.py scripts/contact-tidy.ts
import { createClient } from "@supabase/supabase-js";
import { refreshFirms } from "../lib/firms";
import { findDuplicates, linkContacts } from "../lib/contacttidy";
import { suggestFirms } from "../lib/firmsuggest";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const before = (await db.from("contacts").select("id", { count: "exact", head: true }).is("firm_id", null)).count;
  const l = await linkContacts(db as never); console.log("no firm before", before, "linked", l.linked, "typed", l.typed);
  console.log("firms refreshed", await refreshFirms(db as never)); console.log("merges proposed", await findDuplicates(db as never));
  const { data } = await db.from("contact_merges").select("reason,keep:keep_id(full_name,organisation,email),drop:drop_id(full_name,organisation,email)").eq("status", "pending");
  for (const m of (data ?? []) as any[]) console.log(`- ${m.drop?.full_name} (${m.drop?.email ?? "-"}) -> ${m.keep?.full_name} (${m.keep?.email ?? "-"}, ${m.keep?.organisation ?? ""}): ${m.reason}`);
  console.log("firms suggested", JSON.stringify(await suggestFirms(db as never)));
  const { data: fs } = await db.from("firm_suggestions").select("domain,kind,name,category,country,people,handles").eq("status", "pending").order("people", { ascending: false });
  for (const f of fs ?? []) console.log(`  [${f.kind}] ${f.domain} -> ${f.name} (${f.category}, ${f.country}; ${f.people} people): ${f.handles}`);
  console.log("still no firm", (await db.from("contacts").select("id", { count: "exact", head: true }).is("firm_id", null)).count);
  const { data: f } = await db.from("firms").select("name,emails_90d,emails_total,last_email").order("emails_total", { ascending: false }).limit(8); console.log(f); })();

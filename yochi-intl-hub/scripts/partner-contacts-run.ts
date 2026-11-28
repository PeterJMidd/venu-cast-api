import { createClient } from "@supabase/supabase-js";
import { findPartnerContacts } from "../lib/partnercontacts";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  console.log("added", await findPartnerContacts(db as never));
  const { data } = await db.from("contacts").select("full_name,email,organisation,role_title,notes,contact_markets(markets(code))").eq("approved", false).eq("contact_type", "partner");
  for (const c of data ?? []) console.log((c as any).contact_markets?.[0]?.markets?.code, "|", c.full_name, "|", c.email, "|", c.role_title ?? "", "|", c.notes);
})();

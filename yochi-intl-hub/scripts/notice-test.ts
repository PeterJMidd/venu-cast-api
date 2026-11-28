// Draft a chase notice for INV-0043, show it, then delete the test task + draft.
import { createClient } from "@supabase/supabase-js";
import { draftNotice } from "../lib/lateinterest";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: me } = await db.from("profiles").select("id,full_name,email").eq("email", "peterm@yochi.com.au").single();
  const r = await draftNotice(db as never, "INV-0043", me!);
  try {
    const { data: a } = await db.from("actions").select("title,due_date,description,asana_gid").eq("id", r.action_id!).single();
    const { data: dr } = await db.from("email_drafts").select("to_addresses,subject,body").eq("action_id", r.action_id!);
    console.log("TASK", JSON.stringify(a), "\nTO", dr?.[0]?.to_addresses, "\nSUBJECT", dr?.[0]?.subject, "\n" + dr?.[0]?.body);
  } finally {
    await db.from("fee_invoices").update({ chase_action_id: null }).eq("invoice_number", "INV-0043");
    await db.from("actions").delete().eq("id", r.action_id!);
    console.log("cleaned up");
  }
})();

import { sbAdmin } from "../lib/supabase/server";
(async () => {
  const { data } = await sbAdmin().from("source_files").select("name,review_status,changed_at,reviewed_at,modified_at,error,priority").ilike("name", "%Signed_Agreements_Tracker%");
  console.log(JSON.stringify(data, null, 1));
})();

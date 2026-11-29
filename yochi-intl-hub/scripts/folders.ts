import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const { data } = await db.from("markets").select("code,name,sharepoint_folder,confirmed").order("sort"); for (const m of data ?? []) console.log(m.code, "|", m.sharepoint_folder ?? "-"); })();

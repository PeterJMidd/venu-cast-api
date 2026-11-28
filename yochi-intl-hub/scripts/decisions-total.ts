// How many decisions are waiting, by group (same rules as the Decisions page, briefing and digest).
import { createClient } from "@supabase/supabase-js";
import { summariseDecisions } from "../lib/decisioncount";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => { const d = await summariseDecisions(db as never); console.log("total", d.total, JSON.stringify(d.groups)); })();

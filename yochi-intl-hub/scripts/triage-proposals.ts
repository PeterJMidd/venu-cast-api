// Flag pending proposals that later email shows were already dealt with (flags only). LIMIT env (default 300).
// Run: py scripts/run-live.py scripts/triage-proposals.ts
import { createClient } from "@supabase/supabase-js";
import { triageProposals } from "../lib/proposaltriage";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => console.log(JSON.stringify(await triageProposals(db as never, { limit: Number(process.env.LIMIT ?? 300) }))))();

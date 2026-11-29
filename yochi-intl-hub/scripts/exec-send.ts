// Build the exec update now and send it (EMAIL_ENABLED=true) or just print the facts and the writing.
import { createClient } from "@supabase/supabase-js";
import { writeFileSync } from "node:fs";
import { gatherExec, writeExec, renderExec, sendExecUpdate } from "../lib/execupdate";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  if (process.env.SEND === "1") { console.log(JSON.stringify(await sendExecUpdate(db as never, { force: true }))); return; }
  const f = await gatherExec(db as never);
  const w = await writeExec(f);
  console.log(JSON.stringify({ added: f.added.length, achieved: f.achieved.length, overdue: f.overdue_tasks.length, filings: f.overdue_filings.length, money: f.money_overdue.length, critical: f.critical_problems.length, decisions: f.decisions_waiting }));
  console.log(JSON.stringify(w, null, 1));
  if (process.env.OUT) writeFileSync(process.env.OUT, renderExec(f, w, "https://yochi-intl-hub.vercel.app"));
})();

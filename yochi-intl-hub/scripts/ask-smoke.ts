// One-off: ask the Hub a question as a given user against the live database.
import { createClient } from "@supabase/supabase-js";
import { answerQuestion } from "../lib/ask";

async function main() {
  const [userId, ...q] = process.argv.slice(2);
  const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" }, auth: { persistSession: false } });
  const { data } = await db.from("questions").insert({ asked_by: userId, question: q.join(" ") }).select("id").single();
  const t = Date.now();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  await answerQuestion(db as any, data!.id);
  const { data: r } = await db.from("questions").select("status,error,answer,sources").eq("id", data!.id).single();
  console.log(JSON.stringify({ seconds: Math.round((Date.now() - t) / 1000), status: r?.status, error: r?.error, sources: (r?.sources as unknown[])?.length }));
  console.log(r?.answer ?? "");
}
main().catch((e) => { console.error("FAILED", e?.message ?? e); process.exit(1); });

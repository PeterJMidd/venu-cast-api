import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data } = await db.from("obligation_verifications").select("market_id,created_at,findings,markets(code)").eq("status", "done").order("created_at", { ascending: false });
  const seen = new Set<string>(); const tally: Record<string, number> = {};
  const titles: string[] = [];
  for (const r of data ?? []) {
    const k = r.market_id ?? "GRP"; if (seen.has(k)) continue; seen.add(k);
    for (const f of r.findings as any[]) {
      if (f.decision || ["match", "internal", "urgent"].includes(f.kind)) continue;
      const dated = !!f.official?.next_due && !!f.official?.frequency;
      const key = `${f.kind}:${dated ? "dated" : "no-date"}`; tally[key] = (tally[key] ?? 0) + 1;
      if (f.kind === "new") titles.push(`${(r as any).markets?.code ?? "GRP"} ${dated ? "D" : "-"} ${f.official?.frequency ?? "?"} ${f.title}`);
    }
  }
  console.log(JSON.stringify(tally)); console.log(titles.join("\n"));
})();

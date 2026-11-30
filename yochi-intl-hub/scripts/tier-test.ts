// Live check that the cheaper models accept what the Hub's jobs send: structured output, effort, no fallback.
import { claude, modelFor, fallbackFor } from "../lib/ai";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import { sbAdmin } from "../lib/supabase/server";
const Out = z.object({ international: z.boolean(), reason: z.string() });
async function main() {
  for (const job of ["sourcecheck", "emailscan", "briefing"]) {
    const model = modelFor(job);
    for (const effort of ["low", "medium"] as const) {
      try {
        const m = await claude("tiertest").beta.messages.parse({ model, max_tokens: 2000, ...fallbackFor(model), output_config: { effort, format: betaZodOutputFormat(Out) },
          messages: [{ role: "user", content: "FILE: 21. Singapore/1 Signed agreements/Yochi Asia SHA.pdf - a signed shareholders agreement for the Singapore JV. Could it matter to the international business?" }] });
        console.log(job, model, effort, "->", JSON.stringify(m.parsed_output), m.usage.input_tokens, "in", m.usage.output_tokens, "out");
      } catch (e) { console.log(job, model, effort, "FAILED", e instanceof Error ? e.message.slice(0, 200) : e); }
    }
  }
  await new Promise((r) => setTimeout(r, 1500));
  await sbAdmin().from("ai_usage").delete().eq("job", "tiertest");
}
main().catch((e) => { console.error(e); process.exit(1); });

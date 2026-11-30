// Live check: does Haiku 5.5 accept the research agent's tools (web search versions, the data-lake MCP connector)?
import { claude } from "../lib/ai";
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const lakeUrl = process.env.YOCHI_LAKE_MCP_URL, lakeToken = (process.env.YOCHI_LAKE_AUTH ?? "").replace(/^Bearer\s+/i, "");
  for (const ws of ["web_search_20260209", "web_search_20250305"] as const) {
    for (const withLake of [false, true]) {
      if (withLake && !(lakeUrl && lakeToken)) { console.log(ws, "lake: no MCP settings here - skipped"); continue; }
      try {
        const r = await claude("tiertest").beta.messages.create({
          model: "claude-haiku-5-5", max_tokens: 400, betas: ["mcp-client-2025-11-20"], thinking: { type: "adaptive" }, output_config: { effort: "low" },
          tools: [{ type: ws, name: "web_search", max_uses: 1 } as never, ...(withLake ? [{ type: "mcp_toolset" as const, mcp_server_name: "yochi-lake" }] : [])],
          ...(withLake ? { mcp_servers: [{ type: "url" as const, url: lakeUrl!, name: "yochi-lake", authorization_token: lakeToken }] } : {}),
          messages: [{ role: "user", content: "Reply with the single word OK. Do not use any tools." }],
        });
        console.log(ws, withLake ? "+lake" : "", "-> OK", r.stop_reason, r.usage.input_tokens, "in");
      } catch (e) { console.log(ws, withLake ? "+lake" : "", "-> FAILED", e instanceof Error ? e.message.slice(0, 220) : e); }
    }
  }
  await new Promise((r) => setTimeout(r, 1500));
  await sbAdmin().from("ai_usage").delete().eq("job", "tiertest");
}
main().catch((e) => { console.error(e); process.exit(1); });

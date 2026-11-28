// Read-only SQL against the Yo-Chi data lake via its MCP server (JSON-RPC
// over HTTP, stateless). Server only.
export async function lakeQuery<T = Record<string, unknown>>(sql: string): Promise<T[]> {
  const url = process.env.YOCHI_LAKE_MCP_URL;
  const auth = process.env.YOCHI_LAKE_AUTH;
  if (!url || !auth) throw new Error("Data lake connection is not configured");
  const r = await fetch(url, {
    method: "POST",
    cache: "no-store",
    headers: { authorization: auth, "content-type": "application/json", accept: "application/json, text/event-stream" },
    body: JSON.stringify({ jsonrpc: "2.0", id: Date.now(), method: "tools/call", params: { name: "query", arguments: { sql } } }),
  });
  let text = await r.text();
  if (!r.ok) throw new Error(`Lake ${r.status}: ${text.slice(0, 200)}`);
  // tolerate an SSE-framed reply
  const dataLine = text.split("\n").find((l) => l.startsWith("data:"));
  if (dataLine) text = dataLine.slice(5).trim();
  const msg = JSON.parse(text);
  if (msg.error) throw new Error(`Lake: ${msg.error.message}`);
  const payload = JSON.parse(msg.result?.content?.[0]?.text ?? "{}");
  if (payload.error) throw new Error(`Lake SQL: ${String(payload.error).slice(0, 300)}`);
  const cols: string[] = payload.columns ?? [];
  return (payload.rows ?? []).map((row: unknown[]) => Object.fromEntries(cols.map((c, i) => [c, row[i]])) as T);
}

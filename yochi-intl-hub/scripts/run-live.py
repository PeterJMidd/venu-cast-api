# Runs a Hub script (tsx) with the live settings loaded from Supabase / Azure / .mcp.json at run time.
# Nothing is stored; secrets are masked in the output. Usage: py scripts/run-live.py scripts/<name>.ts
import json, os, subprocess, sys
HUB = r"C:\Users\PeterMiddleton\OneDrive - Yochi\AI\Playwright\yochi-intl-hub"
REF = "vydhlivbjqyvvkfskdzb"
def run(a): return subprocess.run(a, cwd=HUB, capture_output=True, text=True, shell=True)
keys = json.loads(run(f"npx --yes supabase@latest projects api-keys --project-ref {REF} --reveal -o json").stdout)
keys = keys.get("keys", keys) if isinstance(keys, dict) else keys
s = {x["name"]: x["value"] for x in json.loads(run("py -m azure.cli functionapp config appsettings list -g rg-yochi-ops -n yochi-taskhub-fn -o json").stdout)}
mcp = json.load(open(r"C:\Users\PeterMiddleton\OneDrive - Yochi\AI\Playwright\.mcp.json"))
env = dict(os.environ,
    NEXT_PUBLIC_SUPABASE_URL=f"https://{REF}.supabase.co",
    SUPABASE_SERVICE_ROLE_KEY=next(k["api_key"] for k in keys if k.get("type") == "secret"),
    ANTHROPIC_API_KEY=s["ANTHROPIC_API_KEY"],
    GRAPH_TENANT_ID=s["TENANT_ID"], GRAPH_CLIENT_ID=s["CLIENT_ID"], GRAPH_CLIENT_SECRET=s["CLIENT_SECRET"],
    YOCHI_LAKE_MCP_URL="https://yochi-lake-mcp.azurewebsites.net/mcp/",
    YOCHI_LAKE_AUTH=mcp["mcpServers"]["yochi-lake"]["headers"]["Authorization"],
    ASANA_PAT=s.get("ASANA_PAT", ""))
r = subprocess.run(["npx", "--yes", "tsx", sys.argv[1]], cwd=HUB, env=env, capture_output=True, text=True, shell=True, encoding="utf-8", errors="replace")
out = r.stdout + r.stderr
for v in [x for x in (env["SUPABASE_SERVICE_ROLE_KEY"], env["ANTHROPIC_API_KEY"], env["GRAPH_CLIENT_SECRET"], env["YOCHI_LAKE_AUTH"], env["ASANA_PAT"]) if x]:
    out = out.replace(v, "***")
sys.stdout.buffer.write(out[-16000:].encode("utf-8"))

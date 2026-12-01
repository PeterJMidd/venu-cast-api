// Task agent (server only). For one action it can:
//   propose  - work out how to get it done: what we know, steps, owners,
//              documents found, research with sources, a suggested routine
//   research - answer a specific question about the action, with sources
//   execute  - carry out the agreed plan: email DRAFTS (never sent), attach
//              documents, create follow-up actions, write a knowledge page
//   routine  - a scheduled re-run of a saved instruction
// Evidence: Hub data (scoped to what the person running it can see), the
// Yo-Chi data lake (yochi-lake MCP), SharePoint search (Graph) and the web.
import { rulesFor } from "./learning";
import Anthropic from "@anthropic-ai/sdk";
import { claude, fallbackFor, modelFor } from "./ai";
import type { sbAdmin } from "./supabase/server";
import { graphToken } from "./mail";

type Db = ReturnType<typeof sbAdmin>;
type Source = { kind: string; title: string; url?: string };

const MODEL = modelFor("agent");
const MAX_TURNS = 14;

const SYSTEM = `You are the task agent inside the Yo-Chi International Hub, used by Yo-Chi's international team and its chair, Janine. Yo-Chi is an Australian frozen-yoghurt group expanding through joint ventures and master franchises (Singapore, UK, USA - Texas/Florida/New York/California, South East Asia, Hong Kong, GCC, Iberia, Canada, South Africa). Yochi IP Pty Ltd licenses the brand and receives royalties.

Your job is to make an action easy to complete: find what the business already knows, work out the steps, find the documents, research what is missing, and prepare the work.

Evidence, in this order:
1. The action and the Hub context in the first message.
2. search_hub for related actions, issues, documents, contacts, playbooks and fee terms.
3. search_sharepoint for agreements, filings, invoices, approvals and correspondence (the "1.International Confidential" folder is organised by market).
4. The yochi-lake tools for financial and operating data (Xero, sales, purchasing). Query only what the action needs.
5. web_search for regulations, filing requirements, tax rules, banking and adviser options. Prefer official government and regulator sources.

Rules:
- Never send email. You can only save drafts (save_email_draft) for a person to review and send.
- Tax, legal and accounting points are briefing material for a decision or an adviser, not a filing position. Say who should confirm them.
- Cite every external fact with its source. Mark anything unverified as "to verify".
- Be concrete: names, dates, amounts, document titles, links. Australian English, AUD unless stated.
- If something cannot be found, say what is missing and how to get it.
- Write for busy executives: short headings, short bullets, no filler.`;

const FORMAT: Record<string, string> = {
  propose: `Reply in markdown with exactly these sections:
## What this needs
## What we already know
## How to get it done
(numbered steps; each with owner, rough effort, and the document or system involved)
## Documents found
(title - link - why it matters)
## Research
(findings with sources)
## Who to involve
## Delegation
(who in the team should do each step, and what to hand to them or to an adviser / partner, with the ask in one line each)
## Lodgement and completion
(what must be filed, lodged, signed, paid or sent to close this out, where and by when, and the evidence to keep; how we will know it is done)
## Risks and open questions
## Make it repeatable
(only if this recurs: suggest a cadence, and a one-paragraph routine instruction the Hub could re-run, starting "ROUTINE:")
## Drafts I can prepare
(emails or documents the "Do it" step would draft)`,
  research: `Answer the question directly first, then the evidence, in markdown, with sources.`,
  execute: `Carry out the agreed plan with your tools: save email drafts, attach the documents you found, create follow-up actions, and write a knowledge page if it would help the next person. Do not repeat work already done. Then reply in markdown: ## Done (what you prepared, with links) ## Still needs a person (and why).`,
  routine: `Run the routine instruction against current data and report in markdown: ## Result ## Exceptions ## Suggested next step. Be brief.`,
  lesson: `This action has just been COMPLETED. Capture how it was done so the next person (or the next market) can do it faster.
Use search_hub first to find an existing knowledge page on the same topic; extend it rather than creating a near-duplicate.
Then call write_knowledge ONCE with a concise section titled after the action, covering: what was needed, the steps actually taken (from the updates and agent runs), who helped (advisers, banks, partners) with contact details if known, documents used or produced (with links), how long it took, the team's guidance and corrections (TEAM GUIDANCE above - these are the most valuable lessons), and traps or lessons. Use the market/country in the title where it matters (e.g. "Opening a US bank account (Texas)"). Facts only from the evidence; mark anything inferred.
Finish with one line saying which page you created or extended.`,
};

function clientTools(mode: string, isAdmin = false): Anthropic.Beta.BetaTool[] {
  const t: Anthropic.Beta.BetaTool[] = [
    {
      name: "search_hub",
      description: "Search the Hub for related actions, issues, documents, contacts, knowledge pages and agreement fee terms. Use short keywords.",
      input_schema: {
        type: "object",
        properties: {
          query: { type: "string", description: "Keywords, e.g. 'royalty Singapore' or 'bank account Texas'" },
          kind: { type: "string", enum: ["all", "actions", "issues", "documents", "contacts", "knowledge", "fees"] },
        },
        required: ["query"],
      },
    },
    {
      name: "search_sharepoint",
      description: "Search Yo-Chi's SharePoint (agreements, filings, invoices, approvals, board papers, correspondence). Returns titles, links, drive_id/item_id and matching snippets.",
      input_schema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
    },
    {
      name: "read_document",
      description: "Read a whole SharePoint document (PDF, Word, Excel, PowerPoint) found by search_sharepoint and answer a specific question from it, quoting clauses with page numbers. Use it when a snippet is not enough, e.g. to check an agreement's fee, termination or withholding clause.",
      input_schema: {
        type: "object",
        properties: {
          drive_id: { type: "string" }, item_id: { type: "string" },
          question: { type: "string", description: "What to find or check in the document" },
        },
        required: ["drive_id", "item_id", "question"],
      },
    },
  ];
  if (mode === "ask" && isAdmin) {
    t.push({
      name: "search_emails",
      description: "Search summaries of international emails received in peterm@ / finance@ (sender, subject, date, AI summary). Admin only.",
      input_schema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
    });
  }
  if (mode === "lesson") {
    t.push({
      name: "write_knowledge",
      description: "Create or extend a knowledge page (playbook / how-to) so the next person can do this faster.",
      input_schema: {
        type: "object",
        properties: { title: { type: "string" }, body: { type: "string", description: "Markdown" }, category: { type: "string", enum: ["playbook", "process", "reference", "lesson"] } },
        required: ["title", "body"],
      },
    });
  }
  if (mode === "execute") {
    t.push(
      {
        name: "save_email_draft",
        description: "Save an email DRAFT on this action for a person to review and send from Outlook. It is never sent automatically.",
        input_schema: {
          type: "object",
          properties: {
            to: { type: "string", description: "Comma-separated addresses, or blank if unknown" },
            cc: { type: "string" },
            subject: { type: "string" },
            body: { type: "string", description: "Plain-text email body" },
          },
          required: ["subject", "body"],
        },
      },
      {
        name: "attach_document",
        description: "Link a document (SharePoint or web URL) to this action and the market's document hub.",
        input_schema: {
          type: "object",
          properties: {
            title: { type: "string" },
            url: { type: "string" },
            doc_type: { type: "string", enum: ["agreement", "invoice", "approval", "filing", "due_diligence", "bank", "board", "corporate", "plan", "correspondence", "other"] },
          },
          required: ["title", "url"],
        },
      },
      {
        name: "create_follow_up",
        description: "Create a follow-up action in the same market (only for genuinely separate pieces of work).",
        input_schema: {
          type: "object",
          properties: {
            title: { type: "string" },
            description: { type: "string" },
            due_date: { type: "string", description: "YYYY-MM-DD" },
            owner: { type: "string", description: "Person or firm responsible" },
          },
          required: ["title"],
        },
      },
      {
        name: "write_knowledge",
        description: "Create or extend a knowledge page (playbook / how-to) so the next person can do this faster.",
        input_schema: {
          type: "object",
          properties: {
            title: { type: "string" },
            body: { type: "string", description: "Markdown" },
            category: { type: "string", enum: ["playbook", "process", "reference", "lesson"] },
          },
          required: ["title", "body"],
        },
      },
    );
  }
  return t;
}

export async function runAgent(db: Db, runId: string) {
  const { data: run } = await db.from("agent_runs").select("*").eq("id", runId).single();
  if (!run) return;
  const steps: { tool: string; input: unknown }[] = [];
  const sources: Source[] = [];
  try {
    const ctx = await buildContext(db, run.action_id, run.created_by);
    const { action, visibleMarkets, isAdmin, marketCode } = ctx;

    let task = `${FORMAT[run.mode]}\n\n${ctx.text}`;
    if (run.mode === "research") task = `QUESTION: ${run.question}\n\n${task}`;
    if (run.mode === "routine") task = `ROUTINE INSTRUCTION: ${run.question}\n\n${task}`;
    if (run.mode === "lesson") {
      const { data: prior } = await db.from("agent_runs").select("mode,output").eq("action_id", run.action_id)
        .eq("status", "done").neq("mode", "lesson").order("created_at").limit(6);
      task = `${task}\n\nAGENT WORK ON THIS ACTION:\n${(prior ?? []).map((r) => `[${r.mode}]\n${(r.output ?? "").slice(0, 4000)}`).join("\n\n") || "(none)"}`;
    }
    // the daily refresh says what to look for (the current plan is added below)
    if (run.mode === "propose" && run.question) task = `${run.question}\n\n${task}`;
    if (run.mode === "execute") {
      const { data: plan } = await db.from("action_plans").select("body,source").eq("action_id", run.action_id)
        .order("updated_at", { ascending: false }).limit(1).maybeSingle();
      task = `AGREED PLAN (${plan?.source === "edited" ? "edited by the team - follow it" : plan?.source === "placeholder" ? "placeholder drafted for review - follow it, but check facts and fill gaps" : "latest proposal"}):\n${plan?.body ?? "(no plan yet - make a sensible one first)"}\n\n${run.question ? `EXTRA INSTRUCTION: ${run.question}\n\n` : ""}${task}`;
    }
    if (run.mode === "propose") {
      const { data: prev } = await db.from("action_plans").select("body,source").eq("action_id", run.action_id)
        .order("updated_at", { ascending: false }).limit(1).maybeSingle();
      if (prev) task = `${task}\n\nCURRENT PLAN (${prev.source === "edited" ? "edited by the team" : prev.source === "placeholder" ? "placeholder drafted for review" : "previous proposal"}) - revise it; keep what the team changed unless their guidance says otherwise:\n${prev.body.slice(0, 8000)}`;
    }

    let finalText = await agentLoop(task, run.mode, { run, action, visibleMarkets, isAdmin, marketCode, sources }, steps, db, { model: run.batch_id ? modelFor("agentbatch") : undefined });
    if (!finalText) finalText = "_The agent ran out of steps before finishing. Try again with a narrower request._";
    const uniq = [...new Map(sources.map((s) => [s.url ?? s.title, s])).values()].slice(0, 40);
    await db.from("agent_runs").update({ status: "done", output: finalText, sources: uniq, steps, finished_at: new Date().toISOString() }).eq("id", runId);
    if (run.mode === "propose" && run.action_id) {
      await db.from("action_plans").insert({ action_id: run.action_id, body: finalText, source: "agent", run_id: runId, created_by: run.created_by });
    }
    // every plan / execution / answer is also posted on the task, so its history shows what was prepared
    if (["propose", "execute", "research"].includes(run.mode) && run.action_id && !(run.mode === "propose" && /^DAILY REFRESH/.test(run.question ?? ""))) {
      const head = { propose: "Execution plan prepared by the Hub agent", execute: "Hub agent worked on this task (drafts only, nothing sent)", research: "Hub agent answered a question" }[run.mode as "propose"];
      const firstPart = finalText.split(/\n## /)[0].trim() || finalText.split("\n").slice(0, 6).join("\n");
      await db.from("comments").insert({ action_id: run.action_id, author_text: "Hub agent",
        body: `**${head}.**\n\n${firstPart.slice(0, 1200)}${firstPart.length > 1200 ? "…" : ""}\n\n_Full detail on the Execution page and in the task's agent panel._` });
    }
  } catch (e) {
    const msg = e instanceof Anthropic.APIError ? `AI service error ${e.status}: ${e.message}` : e instanceof Error ? e.message : String(e);
    await db.from("agent_runs").update({ status: "failed", error: msg.slice(0, 1000), steps, finished_at: new Date().toISOString() }).eq("id", runId);
  }
}


// Shared research loop: client tools + web search + data lake (MCP).
export type ToolCtx = {
  run: { id: string; action_id: string | null; created_by: string | null } | null;
  action: { id: string; market_id: string | null; stream: string | null } | null;
  visibleMarkets: string[]; isAdmin: boolean; marketCode: string | null; sources: Source[];
};

export async function agentLoop(task: string, mode: string, ctx: ToolCtx, steps: { tool: string; input: unknown }[], db: Db, opts: { maxTokens?: number; model?: string; job?: string; effort?: "low" | "medium" | "high" } = {}): Promise<string> {
  const model = opts.model ?? MODEL;
  const sources = ctx.sources;
    const client = claude(opts.job ?? "agent");
    const lakeUrl = process.env.YOCHI_LAKE_MCP_URL;
    const lakeToken = (process.env.YOCHI_LAKE_AUTH ?? "").replace(/^Bearer\s+/i, "");
    // the data lake (MCP) is optional: if its server errors before the agent has used it, the run carries on without it
    let lake = !!(lakeUrl && lakeToken);
    const toolsNow = (): Anthropic.Beta.BetaToolUnion[] => [
      ...clientTools(mode, ctx.isAdmin),
      { type: "web_search_20260209", name: "web_search", max_uses: 6 },
      ...(lake ? [{ type: "mcp_toolset" as const, mcp_server_name: "yochi-lake" }] : []),
    ];
    const messages: Anthropic.Beta.BetaMessageParam[] = [{ role: "user", content: task }];
    let finalText = "", nudged = false;
    const usedLake = () => messages.some((m) => Array.isArray(m.content) && m.content.some((b) => (b as { type: string }).type === "mcp_tool_use"));

    for (let turn = 0; turn < MAX_TURNS; turn++) {
      // streamed, so long pages (playbooks) are not cut off by request time limits
      const send = () => client.beta.messages.stream({
        model,
        max_tokens: opts.maxTokens ?? 16000,
        betas: ["mcp-client-2025-11-20", ...(fallbackFor(model).betas ?? [])],
        ...(fallbackFor(model).fallbacks ? { fallbacks: "default" as const } : {}),
        thinking: { type: "adaptive" },
        output_config: { effort: opts.effort ?? (mode === "routine" ? "medium" : "high") },
        system: [{ type: "text", text: SYSTEM, cache_control: { type: "ephemeral" } }],
        // automatic caching: each step re-sends the whole conversation so far (the task plus every document and
        // search result read); the cache marker moves to the newest message, so earlier steps are read back at a
        // twentieth of the price instead of paid in full every turn
        cache_control: { type: "ephemeral" },
        tools: toolsNow(),
        ...(lake
          ? { mcp_servers: [{ type: "url" as const, url: lakeUrl!, name: "yochi-lake", authorization_token: lakeToken }] }
          : {}),
        messages,
      }).finalMessage();
      let response;
      try {
        response = await send();
      } catch (e) {
        if (!(lake && !usedLake() && e instanceof Anthropic.APIError && /mcp_servers|yochi-lake/i.test(e.message))) throw e;
        console.error("[agent] data lake unavailable - carrying on without it:", e.message.slice(0, 200));
        lake = false;
        response = await send();
      }

      for (const b of response.content) {
        if (b.type === "web_search_tool_result" && Array.isArray(b.content)) {
          for (const r of b.content) if (r.type === "web_search_result") sources.push({ kind: "web", title: r.title, url: r.url });
        }
        if (b.type === "mcp_tool_use") steps.push({ tool: `lake:${b.name}`, input: b.input });
        if (b.type === "server_tool_use") steps.push({ tool: b.name, input: b.input });
      }

      if (response.stop_reason === "refusal") throw new Error("The model declined this request.");
      messages.push({ role: "assistant", content: response.content });
      if (response.stop_reason === "pause_turn") continue;

      const uses = response.content.filter((b): b is Anthropic.Beta.BetaToolUseBlock => b.type === "tool_use");
      if (response.stop_reason !== "tool_use" || uses.length === 0) {
        finalText = response.content.filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === "text").map((b) => b.text).join("\n").trim();
        // the whole output allowance went on thinking and nothing was written (seen on Haiku at high effort, 1-Dec-26):
        // ask once more for the write-up from what has been found, before giving up
        if (response.stop_reason === "max_tokens" && finalText.length < 400 && !nudged && turn < MAX_TURNS - 1) {
          nudged = true;
          messages.push({ role: "user", content: "You ran out of room before writing anything. Stop researching and write your full report now from what you have already found - keep your thinking short." });
          continue;
        }
        if (response.stop_reason === "max_tokens") finalText += "\n\n_(cut short - ask a narrower question)_";
        break;
      }

      const results: Anthropic.Beta.BetaToolResultBlockParam[] = await Promise.all(uses.map(async (u) => {
        steps.push({ tool: u.name, input: u.input });
        try {
          const out = await runTool(db, u.name, (u.input ?? {}) as Record<string, string>, ctx);
          return { type: "tool_result" as const, tool_use_id: u.id, content: out.slice(0, 30000) };
        } catch (e) {
          return { type: "tool_result" as const, tool_use_id: u.id, is_error: true, content: e instanceof Error ? e.message : String(e) };
        }
      }));
      messages.push({ role: "user", content: results });
    }

  return finalText;
}

// ---------------------------------------------------------------- context
async function buildContext(db: Db, actionId: string, userId: string | null) {
  const { data: action } = await db.from("actions").select("*").eq("id", actionId).single();
  const { data: me } = userId ? await db.from("profiles").select("role,all_markets").eq("id", userId).maybeSingle() : { data: null };
  const isAdmin = me?.role === "admin";
  const { data: markets } = await db.from("markets").select("id,code,name,stage,summary,partner_name,structure,entities,yochi_share,currency,sharepoint_folder,next_milestone");
  let visibleMarkets = (markets ?? []).map((m) => m.id);
  if (!isAdmin && !me?.all_markets) {
    const { data: acc } = await db.from("market_access").select("market_id").eq("user_id", userId ?? "");
    visibleMarkets = (acc ?? []).map((a) => a.market_id);
  }
  const market = markets?.find((m) => m.id === action.market_id);
  const [{ data: comments }, { data: checklist }, { data: fees }, { data: issues }, { data: docs }, { data: people }] = await Promise.all([
    db.from("comments").select("body,author_text,created_at").eq("action_id", actionId).order("created_at").limit(30),
    action.market_id ? db.from("checklist_items").select("stream,title,status,notes").eq("market_id", action.market_id).neq("status", "done").limit(60) : Promise.resolve({ data: [] }),
    action.market_id ? db.from("fee_terms").select("fee_type,basis,rate_pct,amount,currency,frequency,due_rule,payer,payee,notes").eq("market_id", action.market_id) : Promise.resolve({ data: [] }),
    db.from("issues").select("title,description,severity,status").neq("status", "resolved").or(action.market_id ? `market_id.eq.${action.market_id},market_id.is.null` : "market_id.is.null").limit(20),
    db.from("documents").select("title,doc_type,version_status,url,sharepoint_path").eq("restricted", false).or(action.market_id ? `market_id.eq.${action.market_id},market_id.is.null` : "market_id.is.null").limit(40),
    db.from("profiles").select("id,full_name,email").eq("is_active", true),
  ]);
  const { data: guidance } = await db.from("action_guidance").select("body,created_at,created_by").eq("action_id", actionId).order("created_at");
  let similar: { body: string; title: string }[] = [];
  if (action.stream) {
    const { data: peers } = await db.from("actions").select("id,title").eq("stream", action.stream).neq("id", actionId)
      .or(action.market_id ? `market_id.eq.${action.market_id},market_id.is.null` : "market_id.is.null").limit(200);
    if (peers?.length) {
      const { data: g } = await db.from("action_guidance").select("action_id,body").in("action_id", peers.map((x) => x.id)).order("updated_at", { ascending: false }).limit(12);
      similar = (g ?? []).map((x) => ({ body: x.body, title: peers.find((p) => p.id === x.action_id)?.title ?? "" }));
    }
  }
  const owner = people?.find((p) => p.id === action.assignee_id);
  const houseRules = await rulesFor(db, ["plans", "drafts", "general"], { marketId: action.market_id, stream: action.stream });
  const j = (x: unknown) => JSON.stringify(x ?? []);
  const text = `TODAY: ${new Date().toISOString().slice(0, 10)}

ACTION
- Title: ${action.title}
- Detail: ${action.description ?? "(none)"}
- Market: ${market ? `${market.name} (${market.code})` : "Group-wide"}
- Stream: ${action.stream ?? "general"} | Status: ${action.status} | Priority: ${action.priority} | Due: ${action.due_date ?? "none"}
- Owner: ${owner?.full_name ?? owner?.email ?? action.assignee_text ?? "unassigned"} | Requested by: ${action.requested_by ?? "-"}
- Asana: ${action.asana_url ?? "-"} | Source: ${action.source}

TEAM GUIDANCE ON THIS TASK (follow it; it overrides your own judgement where they conflict):
${(guidance ?? []).map((g) => `- [${g.created_at.slice(0, 10)} ${people?.find((p) => p.id === g.created_by)?.full_name ?? ""}] ${g.body}`).join("\n") || "(none yet)"}

${houseRules}
GUIDANCE THE TEAM GAVE ON SIMILAR TASKS (same market and stream - reuse what applies):
${similar.map((g) => `- (${g.title}) ${g.body.slice(0, 600)}`).join("\n") || "(none)"}

UPDATES SO FAR: ${j(comments)}

MARKET: ${market ? j(market) : "group-wide"}
OPEN CHECKLIST ITEMS IN THIS MARKET: ${j(checklist)}
AGREEMENT FEE TERMS: ${j(fees)}
OPEN ISSUES: ${j(issues)}
DOCUMENTS IN THE HUB: ${j(docs)}
HUB USERS (for owners): ${j(people?.map((p) => ({ name: p.full_name, email: p.email })))}`;
  return { action, visibleMarkets, isAdmin, marketCode: market?.code ?? null, text };
}

// ------------------------------------------------------------------ tools
async function runTool(
  db: Db, name: string, input: Record<string, string>, c: ToolCtx,
): Promise<string> {
  const inMarkets = (rows: { market_id: string | null }[] | null) =>
    (rows ?? []).filter((r) => r.market_id === null || c.visibleMarkets.includes(r.market_id));
  const like = `%${(input.query ?? "").replace(/[%_,()]/g, " ").trim()}%`;

  switch (name) {
    case "search_hub": {
      const kind = input.kind ?? "all";
      const want = (k: string) => kind === "all" || kind === k;
      const out: Record<string, unknown> = {};
      const words = (input.query ?? "").split(/\s+/).filter((w) => w.length > 2).slice(0, 4);
      const orFor = (cols: string[]) => (words.length ? words : [input.query ?? ""])
        .flatMap((w) => cols.map((col) => `${col}.ilike.%${w.replace(/[%_,()]/g, "")}%`)).join(",");
      if (want("actions")) out.actions = inMarkets((await db.from("actions").select("title,status,due_date,market_id,assignee_text,description").or(orFor(["title", "description"])).limit(25)).data);
      if (want("issues")) out.issues = inMarkets((await db.from("issues").select("title,description,severity,status,resolution,market_id").or(orFor(["title", "description"])).limit(15)).data);
      if (want("documents")) out.documents = inMarkets((await db.from("documents").select("title,doc_type,version_status,url,sharepoint_path,market_id,restricted").or(orFor(["title", "notes", "counterparty"])).limit(20)).data)
        .filter((d) => !(d as { restricted?: boolean }).restricted || c.isAdmin);
      if (want("contacts")) out.contacts = (await db.from("contacts").select("full_name,organisation,role_title,contact_type,email,country,handles").eq("approved", true).or(orFor(["full_name", "organisation", "handles", "country"])).limit(15)).data;
      if (want("knowledge")) out.knowledge = inMarkets((await db.from("knowledge").select("title,category,body,market_id").or(orFor(["title", "body"])).limit(6)).data)
        .map((k) => ({ ...(k as object), body: String((k as unknown as { body: string }).body).slice(0, 3000) }));
      if (want("fees")) out.fees = inMarkets((await db.from("fee_terms").select("market_id,fee_type,basis,rate_pct,amount,currency,frequency,due_rule,payer,payee,notes").limit(40)).data);
      return JSON.stringify(out);
    }
    case "search_sharepoint": {
      const token = await graphToken();
      const r = await fetch("https://graph.microsoft.com/v1.0/search/query", {
        method: "POST",
        headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
        body: JSON.stringify({ requests: [{ entityTypes: ["driveItem"], query: { queryString: input.query }, from: 0, size: 12, region: "AUS" }] }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(`SharePoint search failed: ${JSON.stringify(j.error ?? j).slice(0, 300)}`);
      type Hit = { summary?: string; resource: { id: string; name: string; webUrl: string; lastModifiedDateTime?: string; parentReference?: { path?: string; driveId?: string } } };
      const hits: Hit[] = j.value?.[0]?.hitsContainers?.[0]?.hits ?? [];
      // never surface the restricted transaction files
      // non-admins (e.g. external board members) only see the team SharePoint site, never personal OneDrives
      const safe = hits.filter((h) => !/glitter|invester documents/i.test(`${h.resource.webUrl} ${h.resource.name}`)
        && (c.isAdmin || TEAM_SITE.test(h.resource.webUrl)));
      for (const h of safe.slice(0, 8)) c.sources.push({ kind: "sharepoint", title: h.resource.name, url: h.resource.webUrl });
      return JSON.stringify(safe.map((h) => ({
        name: h.resource.name, url: h.resource.webUrl, modified: h.resource.lastModifiedDateTime?.slice(0, 10),
        drive_id: h.resource.parentReference?.driveId, item_id: h.resource.id,
        snippet: (h.summary ?? "").replace(/<\/?c0>|<ddd\/>/g, "").slice(0, 400),
      })));
    }
    case "read_document": {
      return await readDocument(input.drive_id, input.item_id, input.question, c.sources, c.isAdmin);
    }
    case "save_email_draft": {
      if (!c.action || !c.run) throw new Error("Only available on an action");
      const { data } = await db.from("email_drafts").insert({
        action_id: c.action.id, run_id: c.run.id, to_addresses: input.to || null, cc_addresses: input.cc || null,
        subject: input.subject, body: input.body,
      }).select("id").single();
      return `Draft saved (id ${data?.id}). It will NOT be sent; a person opens it in Outlook to review and send.`;
    }
    case "attach_document": {
      if (!c.action || !c.run) throw new Error("Only available on an action");
      if (!/^https?:\/\//i.test(input.url ?? "")) throw new Error("url must start with http(s)://");
      const { data: d } = await db.from("documents").insert({
        market_id: c.action.market_id, title: input.title, doc_type: input.doc_type || "other", kind: "link", url: input.url,
        created_by: c.run.created_by, notes: "Linked by the task agent",
      }).select("id").single();
      if (d) await db.from("document_links").insert({ document_id: d.id, action_id: c.action.id });
      return "Attached.";
    }
    case "create_follow_up": {
      if (!c.action || !c.run) throw new Error("Only available on an action");
      const { data } = await db.from("actions").insert({
        title: input.title, description: input.description || null, market_id: c.action.market_id, stream: c.action.stream,
        due_date: /^\d{4}-\d{2}-\d{2}$/.test(input.due_date ?? "") ? input.due_date : null, assignee_text: input.owner || null,
        source: "system", source_ref: `agent:${c.run.id}`, created_by: c.run.created_by, sync_dirty: true,
      }).select("id").single();
      return `Follow-up created (${data?.id}).`;
    }
    case "write_knowledge": {
      if (!c.action || !c.run) throw new Error("Only available on an action");
      const { data: existing } = await db.from("knowledge").select("id,body").ilike("title", input.title).maybeSingle();
      if (existing) {
        await db.from("knowledge").update({ body: `${existing.body}\n\n${input.body}`, updated_by: c.run.created_by }).eq("id", existing.id);
        return "Knowledge page extended.";
      }
      await db.from("knowledge").insert({ title: input.title, body: input.body, category: input.category || "process", market_id: c.action.market_id, created_by: c.run.created_by, updated_by: c.run.created_by });
      return "Knowledge page created.";
    }
    case "search_emails": {
      if (!c.isAdmin) throw new Error("Not available");
      const { data } = await db.from("email_items").select("from_address,subject,received_at,summary,market_id,status")
        .or(`subject.ilike.${like},summary.ilike.${like},from_address.ilike.${like}`).order("received_at", { ascending: false }).limit(20);
      return JSON.stringify(data ?? []);
    }
    default:
      throw new Error(`Unknown tool ${name}`);
  }
}

// ------------------------------------------------------- document reading
// Downloads a SharePoint file (Office formats converted to PDF by Graph) and
// has Claude read it in a separate call, so the main conversation only gets
// the relevant extract.
const MAX_PDF_BYTES = 25 * 1024 * 1024;
const TEAM_SITE = /^https:\/\/embraceyochi\.sharepoint\.com\/sites\/YochiTeamSharepoint\//i;
async function readDocument(driveId: string, itemId: string, question: string, sources: Source[], isAdmin: boolean): Promise<string> {
  if (!/^[\w!.-]+$/.test(driveId ?? "") || !/^[\w!.-]+$/.test(itemId ?? "")) throw new Error("Use drive_id and item_id from search_sharepoint");
  const token = await graphToken();
  const meta = await fetch(`https://graph.microsoft.com/v1.0/drives/${driveId}/items/${itemId}?$select=name,webUrl,size,file`, {
    headers: { authorization: `Bearer ${token}` }, cache: "no-store",
  });
  if (!meta.ok) throw new Error(`Could not open the document (${meta.status})`);
  const m = await meta.json();
  if (/glitter|invester documents/i.test(`${m.webUrl} ${m.name}`)) throw new Error("This document is restricted.");
  if (!isAdmin && !TEAM_SITE.test(m.webUrl ?? "")) throw new Error("This document is outside the shared team site.");
  const isPdf = /\.pdf$/i.test(m.name);
  const convertible = /\.(docx?|xlsx?|pptx?|rtf|odt|ods|odp)$/i.test(m.name);
  if (!isPdf && !convertible) throw new Error(`Cannot read ${m.name}: only PDF and Office files`);
  const r = await fetch(`https://graph.microsoft.com/v1.0/drives/${driveId}/items/${itemId}/content${isPdf ? "" : "?format=pdf"}`, {
    headers: { authorization: `Bearer ${token}` }, cache: "no-store",
  });
  if (!r.ok) throw new Error(`Download failed (${r.status})`);
  const buf = Buffer.from(await r.arrayBuffer());
  if (buf.length > MAX_PDF_BYTES) throw new Error(`${m.name} is too large to read in full (${Math.round(buf.length / 1e6)} MB)`);
  sources.push({ kind: "sharepoint", title: m.name, url: m.webUrl });

  const client = claude("docread");
  const res = await client.beta.messages.create({
    model: modelFor("docread"),
    max_tokens: 8000,
    ...fallbackFor(modelFor("docread")),
    output_config: { effort: "low" },
    messages: [{
      role: "user",
      content: [
        { type: "document", source: { type: "base64", media_type: "application/pdf", data: buf.toString("base64") }, title: m.name },
        { type: "text", text: `From this document only, answer: ${question}

Quote the exact wording of relevant clauses with clause and page numbers. Say clearly if the document does not cover it, if it is a draft or unsigned, and give the document's date if shown. Keep it under 600 words.` },
      ],
    }],
  });
  if (res.stop_reason === "refusal") throw new Error("Could not read this document.");
  const text = res.content.filter((b): b is Anthropic.Beta.BetaTextBlock => b.type === "text").map((b) => b.text).join("\n");
  return `DOCUMENT: ${m.name} (${m.webUrl})\n${text}`;
}

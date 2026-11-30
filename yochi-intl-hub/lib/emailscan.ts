// Live email feed (server only).
// Two Power Automate flows save every new email in peterm@'s inbox and in the finance@ shared mailbox (where the team
// CC or forward international mail) as a JSON file in SharePoint "Finance/SYSTEMS/Intl Hub Email Drop".
// Every 5 minutes this reads new files and the AI triages each email:
//   - relates to an existing action  -> posted as an update on that action
//   - new international work          -> suggested action in the admin Email inbox
//   - a country we don't track yet    -> suggested market (Admin)
//   - a new external person           -> suggested contact
//   - not international               -> ignored
// Nothing is ever sent. Raw emails stay admin-only; others see the summary.
import { rulesFor } from "./learning";
import Anthropic from "@anthropic-ai/sdk";
import { betaZodOutputFormat } from "@anthropic-ai/sdk/helpers/beta/zod";
import { z } from "zod";
import type { sbAdmin } from "./supabase/server";
import { graphToken } from "./mail";

type Db = ReturnType<typeof sbAdmin>;
const GRAPH = "https://graph.microsoft.com/v1.0";
const SITE = "embraceyochi.sharepoint.com:/sites/YochiTeamSharepoint";
const FOLDER = "ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop";
const MAX_FILES = 60;
const BATCH = 12;

type Mail = {
  fileId: string; fileName: string; created: string; driveId: string;
  id: string; subject: string; from: string; to: string; cc: string; received: string; text: string; webLink: string;
};

const Triage = z.object({
  results: z.array(z.object({
    index: z.number().int(),
    relevant: z.boolean(),
    market_code: z.string().nullable(),
    summary: z.string(),
    update_action_id: z.string().nullable(),
    update_text: z.string().nullable(),
    new_action: z.object({
      title: z.string(), description: z.string(), stream: z.string().nullable(),
      owner_email: z.string().nullable(), due_date: z.string().nullable(), priority: z.string(),
    }).nullable(),
    new_market_name: z.string().nullable(),
    contact: z.object({ name: z.string(), organisation: z.string().nullable(), email: z.string(), role: z.string().nullable() }).nullable(),
  })),
});

const SYSTEM = `You triage incoming email for the Yo-Chi International Hub. Yo-Chi is an Australian frozen-yoghurt group expanding overseas via joint ventures and master franchises. The Hub tracks international markets, entity set-up, agreements and due diligence, international tax, accounting and audit, statutory compliance, and commercial items (monthly P&L, royalties, franchise fees, recharges).

For each email decide:
- relevant: true only if it concerns the international business (an overseas market, partner, JV, franchise, foreign entity, international tax/withholding, overseas bank/adviser, royalties/recharges, international expansion or a new country). Domestic Australian operations, newsletters, marketing, vendor promotions, automated reports and FX market commentary are NOT relevant.
- If it progresses, answers or changes an existing open action, set update_action_id to that action's id (only ids from the list) and update_text to a factual 1-3 sentence update: what happened, any decision, amount or date, and what is now needed.
- If it asks for or creates new work that no open action covers, fill new_action: an imperative title, description with the specific ask, stream (setup|agreements|tax|accounting|statutory|commercial), the best owner from the team list by area (Hollie = international tax and SG/UK filings; Steven = USA; Shannon = other statutory and commercial; Krista = payroll; Peter = agreements, deals and anything from Janine), a due date if one is stated or implied (YYYY-MM-DD), priority (urgent if Janine asks or a deadline is within 5 days, else high/normal).
- Team members copy (CC) or forward international emails to finance@ so the Hub sees them. When the sender is a Yo-Chi team member (an @yochi.com.au address in the team list) writing to an outside party with finance@ copied, or forwarding an email in, they are flagging work they are handling: a new_action's owner is that team member unless the team split plainly makes it someone else's. For a forwarded email, judge it by the forwarded original under "earlier in the thread": its sender is the sender for the contact and for the Janine rule, and its ask is the work.
- An email can have both an update and a new action. Requests from Janine Allis (j@etc-etc.com.au) are always relevant.
- new_market_name: only if a country/territory is discussed as a possible Yo-Chi market and it is not in the market list.
- contact: an external sender who is an adviser, bank, partner, landlord or government contact (not Yo-Chi staff, not automated senders).
- summary: one line for the email log.
Never include anything about "Glitter" or UBS transaction work.`;

function htmlToText(html: string) {
  return html
    .replace(/<(style|script)[\s\S]*?<\/\1>/gi, " ")
    .replace(/<br\s*\/?>|<\/p>|<\/div>|<\/tr>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/[ \t]+/g, " ").replace(/\n\s*\n+/g, "\n").trim();
}

// newest message first; the earlier thread follows (clearly marked) because
// short replies like "agree" only make sense with what they answer
function newestPart(text: string) {
  const clean = text.replace(/\[EXTERNAL EMAIL\][^\n]*\n?/gi, "");
  const cut = clean.search(/\n\s*(From:|-----Original Message-----|On .{5,80} wrote:)/i);
  if (cut < 0) return clean.slice(0, 6000);
  return `${clean.slice(0, cut).trim()}\n\n--- earlier in the thread ---\n${clean.slice(cut).trim()}`.slice(0, 6000);
}

// An email received more than 3 days before it reaches the Hub is HISTORY (e.g. the six-month
// backfill): it is recorded and linked, but nothing acts on the past - no task is created (not even
// for Janine), no comment is posted on a task, and work is only proposed if it still looks outstanding.
const HISTORY_DAYS = 3;
const isHistory = (m: Mail) => !!m.received && Date.now() - Date.parse(m.received) > HISTORY_DAYS * 86400_000;
const HISTORY_NOTE = `\n\nSOME OF THESE ARE HISTORICAL EMAILS (marked HISTORY, received days or months ago) being added to the Hub's record. For a HISTORY email, only fill new_action when the work is plausibly STILL OUTSTANDING today, given the open actions and the time that has passed; otherwise leave it null. Its update_text should say what happened and when (kept as a record, not posted).`;

const SKIP = (m: Mail) =>
  /^peterm@yochi\.com\.au$/i.test(m.from) ||
  /no-?reply|donotreply|notifications?@|mailer-daemon|hubspot|mailchimp|newsletter/i.test(m.from) ||
  /@ubs\.com$/i.test(m.from) || /glitter/i.test(`${m.subject} ${m.text}`) ||
  /^(Yo-Chi Operations Update|.*tasks? assigned to you in TaskHub|International Hub:)/i.test(m.subject);

async function g(path: string, token: string) {
  const r = await fetch(path.startsWith("http") ? path : GRAPH + path, { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
  if (!r.ok) throw new Error(`Graph ${r.status} ${path.slice(0, 80)}: ${(await r.text()).slice(0, 200)}`);
  return r;
}

async function listNewFiles(db: Db, token: string) {
  const site = await (await g(`/sites/${SITE}`, token)).json();
  const drive = await (await g(`/sites/${site.id}/drive`, token)).json();
  const files: { id: string; name: string; createdDateTime: string }[] = [];
  let url: string | null = `/drives/${drive.id}/root:/${encodeURI(FOLDER)}:/children?$select=id,name,createdDateTime,file&$top=200`;
  const since = Date.now() - 4 * 86400_000;
  while (url) {
    const j: { value: { id: string; name: string; createdDateTime: string; file?: unknown }[]; "@odata.nextLink"?: string } = await (await g(url, token)).json();
    for (const f of j.value) if (f.file && f.name.endsWith(".json") && Date.parse(f.createdDateTime) > since) files.push(f);
    url = j["@odata.nextLink"] ?? null;
  }
  if (!files.length) return { driveId: drive.id as string, files: [] };
  // in chunks: thousands of ids in one .in() overflow the request URL, the lookup silently returns nothing,
  // and every run re-reads (and skips) the same oldest files forever (29-Nov history import)
  const seen = new Set<string>();
  for (let i = 0; i < files.length; i += 150) {
    const { data: done, error } = await db.from("email_drop_files").select("file_id").in("file_id", files.slice(i, i + 150).map((f) => f.id));
    if (error) throw new Error(`drop file lookup: ${error.message}`);
    for (const d of done ?? []) seen.add(d.file_id);
  }
  const fresh = files.filter((f) => !seen.has(f.id)).sort((a, b) => a.createdDateTime.localeCompare(b.createdDateTime));
  // a local backlog drain (scripts/drain-drop.ts) works from the newest end so it never races the cron for the same files
  if (process.env.DROP_NEWEST_FIRST === "1") fresh.reverse();
  return { driveId: drive.id as string, files: fresh.slice(0, MAX_FILES) };
}

function parseMail(raw: Record<string, unknown>, f: { id: string; name: string; createdDateTime: string }, driveId: string): Mail {
  const s = (v: unknown) => (typeof v === "string" ? v : v == null ? "" : JSON.stringify(v));
  const body = s(raw.body ?? raw.Body);
  const text = newestPart(/<[a-z][\s\S]*>/i.test(body) ? htmlToText(body) : body || s(raw.bodyPreview));
  const id = s(raw.id ?? raw.messageId);
  return {
    fileId: f.id, fileName: f.name, created: f.createdDateTime, driveId, id,
    subject: s(raw.subject), from: s(raw.from).toLowerCase().trim(), to: s(raw.toRecipients ?? raw.to), cc: s(raw.ccRecipients ?? raw.cc),
    received: s(raw.receivedDateTime ?? raw.received) || f.createdDateTime, text,
    webLink: s(raw.webLink) || (id ? `https://outlook.office365.com/owa/?ItemID=${encodeURIComponent(id)}&exvsurl=1&viewmodel=ReadMessageItem` : ""),
  };
}

export const JANINE = /^j@etc-etc\.com\.au$/i;

// The same email sent to both peterm@ and finance@ arrives once per mailbox, each copy with its own Graph id: treat
// copies with the same sender and subject received within 3 minutes of each other as one email (the first one wins).
export const SAME_MAIL_MS = 3 * 60_000;
export function sameEmail(a: { from: string; subject: string; received: string }, b: { from: string; subject: string; received: string }) {
  if (!a.received || !b.received || a.from.toLowerCase() !== b.from.toLowerCase() || a.subject.trim() !== b.subject.trim()) return false;
  return Math.abs(Date.parse(a.received) - Date.parse(b.received)) <= SAME_MAIL_MS;
}
const DOC_TYPE = (name: string) =>
  /invoice|inv[-_ ]?\d/i.test(name) ? "invoice"
  : /agreement|mfa|licen[cs]e|deed|contract|term sheet|mou/i.test(name) ? "agreement"
  : /s45|withholding|wht|1042|ct61|return|lodg|acknowledg|receipt|certificate/i.test(name) ? "filing"
  : /board|minutes|resolution/i.test(name) ? "board"
  : /bank|statement|remittance/i.test(name) ? "bank"
  : "correspondence";

// files the flow saved next to the email: <drop>/attachments/<email file name without .json>/
async function registerAttachments(db: Db, token: string, m: Mail, marketId: string | null, actionIds: string[]) {
  // the flow names the folder after the email file (with .json); allow for it without
  let r: Response | null = null;
  for (const key of [m.fileName, m.fileName.replace(/\.json$/i, "")]) {
    r = await fetch(`${GRAPH}/drives/${m.driveId}/root:/${encodeURI(`${FOLDER}/attachments/${key}`)}:/children?$select=id,name,webUrl,size,file&$top=100`,
      { headers: { authorization: `Bearer ${token}` }, cache: "no-store" });
    if (r.ok) break;
  }
  if (!r?.ok) return [];
  const j: { value: { id: string; name: string; webUrl: string; size: number; file?: unknown }[] } = await r.json();
  const out: { document_id: string; name: string; url: string }[] = [];
  for (const f of j.value.filter((x) => x.file)) {
    if (/^(image\d+|outlook-[\w-]+)\.(png|jpe?g|gif)$/i.test(f.name) && f.size < 60_000) continue; // signature logos
    const { data: doc } = await db.from("documents").insert({
      title: f.name, market_id: marketId, doc_type: DOC_TYPE(f.name), version_status: "final", kind: "link", url: f.webUrl,
      doc_date: (m.received || m.created).slice(0, 10), counterparty: m.from,
      notes: `Attachment to the email "${m.subject}" from ${m.from}.`,
    }).select("id").single();
    if (!doc) continue;
    for (const a of actionIds) await db.from("document_links").insert({ document_id: doc.id, action_id: a });
    out.push({ document_id: doc.id, name: f.name, url: f.webUrl });
  }
  return out;
}

export async function scanEmailDrop(db: Db) {
  const stats = { files: 0, updates: 0, suggestions: 0, info: 0, ignored: 0, skipped: 0, markets: 0, contacts: 0, errors: 0 };
  const token = await graphToken();
  const { driveId, files } = await listNewFiles(db, token);
  if (!files.length) return stats;
  stats.files = files.length;

  const mails: Mail[] = [];
  for (const f of files) {
    try {
      const raw = await (await g(`/drives/${driveId}/items/${f.id}/content`, token)).json();
      const m = parseMail(raw, f, driveId);
      if (!m.id) throw new Error("no message id");
      const { data: dup } = await db.from("email_items").select("id").eq("graph_id", m.id).maybeSingle();
      let copy = mails.some((x) => sameEmail(x, m));
      if (!dup && !copy && m.received && m.from) {
        const t = Date.parse(m.received);
        const { data: near } = await db.from("email_items").select("id").eq("from_address", m.from).eq("subject", m.subject)
          .gte("received_at", new Date(t - SAME_MAIL_MS).toISOString()).lte("received_at", new Date(t + SAME_MAIL_MS).toISOString()).limit(1);
        copy = !!near?.length;
      }
      if (dup || copy || SKIP(m)) {
        stats.skipped++;
        await db.from("email_drop_files").insert({ file_id: f.id, file_name: f.name, created_at: f.createdDateTime, outcome: "skipped" });
        continue;
      }
      mails.push(m);
    } catch (e) {
      stats.errors++;
      console.error("drop file", f.name, e);
      await db.from("email_drop_files").insert({ file_id: f.id, file_name: f.name, created_at: f.createdDateTime, outcome: "error" });
    }
  }
  if (!mails.length) return stats;

  const [{ data: markets }, { data: actions }, { data: people }, { data: contacts }, { data: firms }] = await Promise.all([
    db.from("markets").select("id,code,name").eq("is_active", true),
    db.from("actions").select("id,title,market_id,assignee_id").not("status", "in", "(done,cancelled)").limit(600),
    db.from("profiles").select("id,email,full_name").eq("is_active", true),
    db.from("contacts").select("email"),
    db.from("firms").select("id,email_domains"),
  ]);
  const code = (id: string | null) => markets?.find((m) => m.id === id)?.code ?? "GROUP";
  const actionList = (actions ?? []).map((a) => `${a.id} | ${code(a.market_id)} | ${a.title}`).join("\n");
  const marketList = (markets ?? []).map((m) => `${m.code} = ${m.name}`).join("; ");
  const team = (people ?? []).map((p) => `${p.full_name ?? ""} <${p.email}>`).join("; ");
  const knownContacts = new Set((contacts ?? []).map((c) => (c.email ?? "").toLowerCase()));
  const client = new Anthropic();
  const houseRules = await rulesFor(db as never, ["email_triage", "general"], { allMarkets: true });

  const groups: [Mail[], boolean][] = [[mails.filter((m) => !isHistory(m)), false], [mails.filter(isHistory), true]];
  for (const [list, history] of groups) for (let i = 0; i < list.length; i += BATCH) {
    const batch = list.slice(i, i + BATCH);
    const prompt = `${houseRules}MARKETS: ${marketList}\nTEAM: ${team}\nTODAY: ${new Date().toISOString().slice(0, 10)}\n\nOPEN ACTIONS (id | market | title):\n${actionList}\n\nEMAILS:\n` +
      batch.map((m, k) => `--- EMAIL ${k}${history ? " (HISTORY)" : ""}\nFrom: ${m.from}\nTo: ${m.to}\nCc: ${m.cc}\nReceived: ${m.received}\nSubject: ${m.subject}\n\n${m.text}`).join("\n\n") +
      `\n\nReturn one result per email, with index matching the EMAIL number.${history ? HISTORY_NOTE : ""}`;
    let results: z.infer<typeof Triage>["results"] = [];
    try {
      const res = await client.beta.messages.parse({
        model: "claude-opus-5-5",
        max_tokens: 16000,
        betas: ["server-side-fallback-2026-07-01"],
        fallbacks: "default",
        output_config: { effort: "low", format: betaZodOutputFormat(Triage) },
        system: [{ type: "text", text: SYSTEM, cache_control: { type: "ephemeral" } }],
        messages: [{ role: "user", content: prompt }],
      });
      if (res.stop_reason === "refusal") throw new Error("model declined");
      results = res.parsed_output?.results ?? [];
    } catch (e) {
      console.error("triage", e);
      stats.errors += batch.length;
      continue; // files stay unprocessed and are retried next run
    }

    for (let k = 0; k < batch.length; k++) {
      const m = batch[k];
      const r = results.find((x) => x.index === k);
      let outcome = "ignored";
      try {
        const mk = markets?.find((x) => x.code === r?.market_code)?.id ?? null;
        const mailbox = /finance@yochi\.com\.au/i.test(`${m.to} ${m.cc}`) ? "finance@yochi.com.au" : "peterm@yochi.com.au";
        const validAction = r?.update_action_id && actions?.some((a) => a.id === r.update_action_id) ? r.update_action_id : null;
        const { data: item } = await db.from("email_items").insert({
          mailbox, graph_id: m.id, from_address: m.from, subject: m.subject, received_at: m.received || null,
          web_link: m.webLink, snippet: m.text.slice(0, 500), summary: r?.summary ? `${r.summary}${history && r.update_text ? ` (${r.update_text})` : ""}` : null, market_id: mk,
          suggested_market: r?.new_market_name ?? null, relevance: r?.relevant ? 1 : 0, action_id: validAction,
          status: !r?.relevant ? "dismissed" : validAction ? "actioned" : r.new_action ? "new" : "info",
        }).select("id").single();

        if (r?.relevant) {
          outcome = "info";
          if (validAction && r.update_text && !history) {
            const when = new Date(m.received || m.created).toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit", timeZone: "Australia/Melbourne" });
            await db.from("comments").insert({
              action_id: validAction, author_text: `Email from ${m.from}`,
              body: `**${m.subject}**\n\n${r.update_text}\n\n_Email received ${when}._`,
            });
            stats.updates++;
            outcome = "update";
          }
          let newActionId: string | null = null;
          if (r.new_action && item) {
            const owner = people?.find((p) => p.email.toLowerCase() === (r.new_action!.owner_email ?? "").toLowerCase());
            const due = /^\d{4}-\d{2}-\d{2}$/.test(r.new_action.due_date ?? "") ? r.new_action.due_date : null;
            const stream = ["setup", "agreements", "tax", "accounting", "statutory", "commercial"].includes(r.new_action.stream ?? "") ? r.new_action.stream : null;
            const priority = ["low", "normal", "high", "urgent"].includes(r.new_action.priority) ? r.new_action.priority : "normal";
            // a request from Janine becomes an action straight away; other requests wait in the Email inbox
            if (JANINE.test(m.from) && !history) {
              const { data: a } = await db.from("actions").insert({
                title: r.new_action.title, description: `${r.new_action.description}\n\nFrom email: ${r.summary}`, market_id: mk, stream,
                assignee_id: owner?.id ?? null, due_date: due, priority, source: "email", source_ref: m.webLink || null, requested_by: "Janine", sync_dirty: true,
              }).select("id").single();
              newActionId = a?.id ?? null;
            }
            await db.from("proposals").insert({
              email_item_id: item.id, market_id: mk, stream, title: r.new_action.title, description: r.new_action.description,
              suggested_assignee_id: owner?.id ?? null, suggested_due: due, priority, reason: history ? `From email history (${(m.received || m.created).slice(0, 10)}): ${r.summary}` : r.summary,
              ...(newActionId ? { status: "approved", action_id: newActionId, decided_at: new Date().toISOString() } : {}),
            });
            if (newActionId && !validAction) await db.from("email_items").update({ action_id: newActionId, status: "actioned" }).eq("id", item.id);
            stats.suggestions++;
            outcome = outcome === "update" ? "update" : newActionId ? "action" : "suggestion";
          }
          if (item) {
            const linkTo = [validAction, newActionId].filter((x): x is string => !!x);
            const att = await registerAttachments(db, token, m, mk, linkTo).catch((e) => { console.error("attachments", m.subject, e); return []; });
            if (att.length) await db.from("email_items").update({ attachments: att }).eq("id", item.id);
          }
          if (r.new_market_name && !markets?.some((x) => x.name.toLowerCase().includes(r.new_market_name!.toLowerCase()))) {
            const slug = "NEW-" + r.new_market_name.toUpperCase().replace(/[^A-Z]/g, "").slice(0, 10);
            const { error } = await db.from("markets").insert({
              code: slug, name: r.new_market_name, stage: "pipeline", confirmed: false, sort: 900,
              summary: `Spotted in email from ${m.from}: ${r.summary}`,
            });
            if (!error) stats.markets++;
          }
          if (r.contact?.email && !/@yochi\.com\.au$/i.test(r.contact.email) && !knownContacts.has(r.contact.email.toLowerCase())) {
            await db.from("contacts").insert({
              full_name: r.contact.name, organisation: r.contact.organisation, email: r.contact.email.toLowerCase(),
              role_title: r.contact.role, approved: false, notes: `Suggested from email: ${m.subject}`,
              firm_id: firms?.find((f) => (f.email_domains ?? []).some((d: string) => r.contact!.email.toLowerCase().endsWith(`@${d.toLowerCase()}`)))?.id ?? null,
              last_contacted: (m.received || m.created).slice(0, 10),
            });
            knownContacts.add(r.contact.email.toLowerCase());
            stats.contacts++;
          }
        }
        if (outcome === "info") stats.info++;
        if (outcome === "ignored") stats.ignored++;
      } catch (e) {
        console.error("apply", m.subject, e);
        outcome = "error";
        stats.errors++;
      }
      await db.from("email_drop_files").insert({ file_id: m.fileId, file_name: m.fileName, created_at: m.created, outcome });
    }
  }
  return stats;
}

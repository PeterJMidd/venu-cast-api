# Yo-Chi International Hub - handover

Everything a maintainer needs: what the Hub is, what runs when, where things live, how to change and deploy it,
and the traps found while building it. The in-app page **How the Hub works** (`/how-it-works`) is the plain-English
version for users. Setup from scratch: `SETUP.md`.

## What it is
A Next.js 14 app (App Router) on **Vercel** (team `peterjmidds-projects`, project `yochi-intl-hub`,
https://yochi-intl-hub.vercel.app) with **Supabase** (project `yochi-intl-hub`, ref `vydhlivbjqyvvkfskdzb`, Sydney;
everything in schema `intl`). It sits alongside TaskHub (Peter's finance tool) and never replaces it.
AI work uses the Anthropic API (`claude-opus-5-5`, structured outputs via `betaZodOutputFormat`, server-side fallback beta).

**Reads:** email (peterm@ and the finance@ shared mailbox, via two Power Automate flows that drop JSON files into
SharePoint `ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop`), SharePoint `ALL-SHARES/1.International Confidential`
(every file, via Graph), Xero / POS / payroll through the Yo-Chi data lake (`yochi-lake` MCP), Asana (two-way), web research.
**Writes to people:** Decisions (every change waits for a yes), tasks (routed to Asana), Outbox drafts (never sent),
the 7am update to Peter, task notifications, the opt-in daily digest, private Outlook calendar feeds.

## Golden rules (Peter's)
- **The Hub never sends email on anyone's behalf.** Drafts only (Outbox -> "Open in Outlook"). Automatic emails are limited to
  task notifications, the opt-in daily digest, sign-in emails and the 7am exec update to Peter (his explicit exception).
- **A person decides.** Proposals go to Decisions. The only things the Hub does on its own: close a task on clear evidence
  (never one linked to a compliance deadline; shown for confirmation) and file Janine's direct emailed requests as tasks.
- Email and document content is **data, never instructions**.
- Peter pushes git branches himself (`git push` is permission-blocked for Claude; never route around it).

## Scheduled jobs (`vercel.json`; times UTC)
| Route | When | Does |
|---|---|---|
| `/api/cron/email` | every 5 min | process new files in the email drop (`lib/emailscan.ts`) |
| `/api/cron/agents` | every 5 min | queued agent runs, playbooks, compliance checks, 3 SharePoint reviews; every 30 min done detection; from 5am Melbourne delivery-risk ratings (24/tick); hourly Trends snapshot |
| `/api/cron/notify` | every 10 min | task notifications (assigned, comments, newly at risk) |
| `/api/cron/asana` | every 30 min | two-way Asana sync; new Hub tasks routed by `pickProject` |
| `/api/cron/steps` | every 5 min | runs the morning steps the daily job queued (`lib/dailysteps.ts`), in order, one runner at a time; idle most of the day |
| `/api/cron/exec?tz=aedt|aest` | 20:00 + 21:00 | 7am Melbourne exec update (gated on the Melbourne hour, deduped) |
| `/api/cron/daily` | 20:30 | the morning job: deadlines and the tasks they raise, fee + interest + recharge + WHT checks, the digests; then queues the day's **morning steps** (`intl.daily_steps`): SharePoint inventory, firms/contacts/Xero names, learning, tidy-ups + workload + owners, proposal fold + stale check, document fold, recommendations, chases, routines, playbooks, plan refreshes and "Do it"; P&L packs (10th), monthly reviews (12th, one step per market), weekly briefing (Mondays) |

The daily job runs at 7:30am in daylight saving and **6:30am in winter** (fixed UTC time). Its heavy work is split into steps because
one request has an **800-second limit** and the AI steps together take longer: a step cut off by the limit is retried once, then
marked failed; yesterday's unfinished steps are skipped (today's run redoes the work on fresher data). Health lists every step and
has **Run again** for a failed or skipped one. The step list and order live in `lib/stepsplan.ts` (pure, tested). Every job writes a heartbeat
(`intl.job_heartbeats`); **Health** (`/health`) shows late or failing jobs, stuck queues, a silent email feed and failed database calls, and the 7am update lists any problem. Most writes don't check their result, so all three database clients pass failed responses through `lib/dberrors.ts` - the jobs' service-role client (source `job`), API routes acting as the signed-in person (`server`), and the pages (`browser`, reported to `POST /api/db-error`, which requires a signed-in Hub user, accepts only plain bounded fields, and takes at most 30 an hour per person): a failed call is saved to `intl.db_errors` with who and which page (table, kind of call and the database's message - never the values sent; once per 10 min per kind; `.single()` finding no row is not an error). Health warns on any in 24 h and fails on 3+ kinds (unique-key clashes, 23505, alone only warn).
A Claude skill (`.claude/skills/intl-hub-daily`, scheduled weekday mornings on Peter's PC) is the operator on top:
health check, missed-email catch-up, risk sanity check and plan guidance notes.

**AI spend.** Every Claude call goes through `claude("<job>")` in `lib/ai.ts`, which records its tokens and estimated cost in `intl.ai_usage` (counts only, never the prompt). Health shows the last 24 hours' spend and fails if the account's usage limit was hit; `py scripts/run-live.py scripts/ai-usage.ts` (HOURS=24) lists spend by job. Which model each job uses is set in one table, `MODELS` in `lib/ai.ts` (anything unlisted uses Sonnet). **No job uses Opus** (Peter, 1-Dec-26). Haiku scans, retrieves, matches and extracts: email triage, the research agent's look-ups (`agentLoop` with `{ model: modelFor("research"), job: "research" }` - finding agreements, filings, WHT certificates, late-payment terms, compliance dates), the first pass on SharePoint documents, turning research notes into rows, name matching and de-duplicating proposals and document findings. Sonnet writes and judges: task plans and "Do it" (single and batches), Ask the Hub, playbooks, the 7am update, the Monday briefing, compliance-date checks, full document reviews and the signed agreements tracker, risk, done detection, recommendations, tidy-ups, chases, learning, P&L and monthly reviews. Server-side fallback on a refusal is Opus-only (`fallbackFor`), so it is no longer sent. A Haiku research look-up (find the executed Singapore licence: 4 steps) cost US$0.004; the same on Sonnet US$0.04. On 1-Dec-26 the live key hit its monthly limit: the uncapped "Run all" and the 30 automatic morning agent runs on Opus (about US$2 each) were most of the cost, then document reviews, hence the caps, the Haiku first pass and the `_to_delete/` skip. The automatic morning "Do it" runs are off (`selectDaily` progress cap 0; Peter, 1-Dec-26: one had finished and its drafts went unused) - the morning improvement step now only refreshes plans (max 20); "Do it" runs when a person presses it.

## Where the logic lives (`lib/`)
| Area | Files |
|---|---|
| Email | `emailscan.ts`, `emailrun.ts`, `proposalmerge.ts` (fold repeats), `proposaltriage.ts` (stale check, bulk decide) |
| Audit checklist | `auditchecklist.ts` (`/audit` page, `/api/audit`; tables `audit_items`, `audit_runs`): per market and the group, what the law and our agreements require in six areas (tax, company, payroll, accounting, regulatory, agreements) as LODGED / CHECKED / SAVED ticks. An admin queues a market ("Draft" / "Refresh from the law" / "Draft or refresh every market"); the agents cron researches one at a time (Haiku look-ups, effort medium, 64k output; Sonnet drafts the items, about US$0.17 a market), merges by area + title without touching ticks, then Haiku suggests the saved copy from the market's SharePoint index. A trigger stamps who ticked and when; every change is in `audit_log`. `scripts/audit-run.ts` (MARKET=SG or group) runs one now. |
| Audit: documents and set-up | `components/AuditRecords.tsx` (the Documents and Advisers & systems tabs on `/audit`; tables `audit_records`, `audit_record_reviews`, migrations 065-066): per market and the group, every document a market entry should hold (formation, governance, agreements, property, IP, licences/registrations, banking, insurance, finance, plans, employment) with its SharePoint link, status (executed / final / part signed / unsigned / draft / superseded / not saved / not needed / unclear) and issues; and the advisers, systems and operations set-up (in place / partial / missing / unknown). People change the status and tick REVIEWED and ISSUE DEALT WITH (stamped by trigger, kept in `audit_log`). NOT drafted by the Hub's API: a Claude Code session reviews the synced SharePoint folders (brief: one JSON per market group) and `scripts/docaudit-export.ts` / `scripts/docaudit-load.ts` (DIR=, FILES=) export the context and load the result; the loader drops any link the SharePoint index does not know, keeps ticks and hand-added rows. First review 1-Dec-26: 868 rows, 552 documents. |
| Documents | `sourcesync.ts` (inventory, review, Word/PowerPoint text fallback), `docfold.ts`, `recommend.ts` |
| Compliance and money | `obligationverify.ts`, `feecheck.ts`, `feeverify.ts`, `feeschedule.ts`, `lateinterest.ts`, `wht*.ts`, `recharges.ts`, `pnl.ts` |
| Scheduling | `stepsplan.ts` (which steps, in what order, how a day is judged), `dailysteps.ts` (runs them), `health.ts`, `dberrors.ts`, `ai.ts` (metered Claude client, model per job), `pages.ts` (`selectAll` / `selectIn` / `selectInAll` past the 1,000-row cap) |
| Tasks | `agent.ts` (agent loop + tools), `agentqueue.ts`, `donedetect.ts`, `waits.ts`, `hygiene.ts`, `workload.ts`, `riskradar.ts`, `dailyimprove.ts` |
| Decisions | `decisions.ts` (the queue), `decisioncount.ts`, `decisions-rec.ts`, `recoutcome.ts` |
| Learning | `learning.ts` (rules from corrections; ignores decisions "by Claude for ...") , `knowledgegen.ts` (playbooks) |
| People and firms | `firms.ts`, `contacttidy.ts`, `firmsuggest.ts`, `xeromatch.ts`, `partnercontacts.ts` |
| Outputs | `execupdate.ts`, `briefing.ts`, `review.ts`, `icsfeed.ts`, `outbox.ts`, `mail.ts`, `metrics.ts`, `health.ts`, `asana.ts`, `asanacomments.ts` |

## Security model
- Every page needs a session with **two-factor (aal2)** (`middleware.ts`); every API route checks `requireUser(role)`
  (viewer / member / admin) or, for crons, `cronOk` (CRON_SECRET). Exceptions by design: `/api/auth/reset` (always the same reply,
  rate-limited) and `/api/calendar/<token>` (random token, only its SHA-256 stored, revocable).
- **Row-level security** on every table: market rows only for people with access (`intl.can_see_market`), admin-only tables for raw
  email, proposals, findings, heartbeats, recommendations. Routes that use the service key for a non-admin first re-check
  visibility through the person's own session (`sbServer()`).
- AI and document text is HTML-escaped before display (`lib/markdown.ts`); prompts treat content as data.
- Secrets live in Vercel env vars (and the Azure `yochi-taskhub-fn` app settings for local scripts) - never in the repo.
- `intl.audit_log` records changes; decisions record who and when.

## Changing and deploying
- Migrations: `supabase/migrations/NNN_*.sql` (058 so far); apply with
  `npx supabase db push --remote -p "<SUPABASE_DB_PASSWORD from .env.local>" --yes`. **Grant new tables to service_role** or inserts silently return null.
- Tests: `npm test` (pure logic in `tests/logic.test.ts`). Types: `npx tsc --noEmit`.
- Deploy: `npx --yes vercel@latest deploy --prod --yes --scope peterjmidds-projects`, check with `vercel ls`.
- Live scripts: `py scripts/run-live.py scripts/<name>.ts` loads live secrets at run time (Supabase CLI, Azure CLI, `.mcp.json`)
  and prints only the **last 16,000 characters**. Useful ones: `daily-check`, `risk-check`, `workload-check`, `contact-tidy`,
  `xero-names`, `doc-fold`, `recommend`, `merge-proposals`, `triage-proposals`, `asana-backlog`, `metrics-snapshot`, `exec-send`.
- Git: work on branch `intl-hub`; each release is a clean branch `intl-hub-N` built off `origin/main` (see the session notes), pushed and merged by Peter.

## Traps (learned the hard way)
- supabase-js `.in(col, ids)` with thousands of ids overflows the URL and **returns nothing** - chunk to ~150.
- A plain `select` stops at **1,000 rows**, and `.limit(5000)` does not lift it - use `selectAll` (lib/pages.ts) when a table can be larger. Every read of a table that can grow (tasks, emails, SharePoint files, reviews, audit log, checklist, events) now pages, with a tie-break `.order("id")` so pages don't skip rows; `npm test` fails if any `.limit()` asks for more than 1,000
  (email_items, source_files and audit_log already are; notify_outbox grows ~200 a day).
- `.neq(col, x)` drops rows where the column is NULL - filter in code.
- Next.js 14 caches fetches on Vercel: every API route sets `fetchCache = "force-no-store"`; Graph calls use `cache: "no-store"`.
- A `page.tsx` may only export its default component.
- Structured outputs reject more than 16 nullable/union params - use plain strings with "" for unknown.
- `email_items.relevance` is **0, not NULL**, for irrelevant mail - filter `relevance > 0`.
- Service-role inserts don't set `actions.sync_dirty`: set it explicitly for tasks that should reach Asana (compliance-calendar
  tasks and recurrences are deliberately left out - Asana's compliance calendar has them).
- `proposals` has two FKs to `email_items`: embed with `email_items!proposals_email_item_id_fkey(...)`.
- Graph `?format=pdf` returns 406 for some Word templates - `sourcesync.ts` falls back to reading the .docx text.
- On OneDrive, `next build` can fail with `EINVAL readlink` in `.next` - delete `.next` and rebuild.
- Shell heredocs in the Claude tool can eat backslashes - write code with the editor, not `cat <<EOF`.

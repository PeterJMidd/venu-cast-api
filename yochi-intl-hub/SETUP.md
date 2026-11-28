# Yo-Chi International Hub: setup

A separate, focused app for the international business. It runs alongside TaskHub and does not replace it.
It uses Next.js on Vercel, with all data in Supabase (schema `intl`).

## What Phase 1 contains
- **Login:** invite-only. Two-factor sign-in is required for every user (authenticator app). The database refuses all data to any session that hasn't passed two-factor.
- **Roles:** admin / member (can edit) / viewer (read-only). Market access is per person, or set to "all markets".
- **Pages:** Overview (markets by stage, overdue, due soon, Janine's asks, issues), Market page (end-to-end checklist across 6 workstreams, actions, calendar, issues, agreement fees, documents, contacts), Action log, Issues log, Calendar, Documents hub, Contacts, Knowledge/playbooks, Ask the Hub (saves questions; the answering engine comes in Phase 3), Email inbox (admin), Admin.
- **Asana two-way sync:** every 30 minutes (or the "Sync now" button). Marketing and launch projects are excluded. New monthly close projects are picked up automatically.
- **Emails:** an assignment and update email to the person, plus a 07:30 daily digest. Emails are only sent once `EMAIL_ENABLED=true`.
- **Audit log:** append-only, records who changed what.

Seed data: 18 markets (from the 1.International Confidential folder guide), a 39-item standard checklist per market, 28 recurring obligations generating about 236 dated calendar events, 14 agreement fee terms, 7 known issues, contacts, SharePoint folder links, starter playbooks and the Asana project map.
**Every date and fee rate is marked "to verify".**

## One-time setup
1. **Supabase:** create a new project for the Hub (keep it separate from TaskHub / Venu Cast). Then:
   - In the SQL editor, run `supabase/migrations/001`, `002` and `003`, in that order.
   - Settings → API → Exposed schemas: add `intl`.
   - Authentication → Sign In / Providers: turn **off** "Allow new users to sign up".
   - Authentication → Multi-Factor: TOTP **enabled**.
   - Authentication → URL configuration: set the Site URL to the Hub's address.
   - Authentication → Email templates. Point the links at the Hub:
     - Invite user: `{{ .SiteURL }}/auth/confirm?token_hash={{ .TokenHash }}&type=invite`
     - Reset password: `{{ .SiteURL }}/auth/confirm?token_hash={{ .TokenHash }}&type=recovery`
   - Optional (Pro plan): Auth → Sessions, set an inactivity timeout (e.g. 8 hours).
2. **Make Peter the first admin:** invite peterm@yochi.com.au from Authentication → Users → Invite, with user metadata `{"app":"intl-hub","role":"admin","all_markets":true}`. You can also run this once in the SQL editor after the user exists:
   `insert into intl.profiles(id,email,role,all_markets) select id,email,'admin',true from auth.users where email='peterm@yochi.com.au';`
3. **Vercel** (team `peterjmidds-projects`):
   - Run `npx vercel login` yourself, then `npx vercel link` and `npx vercel deploy --prod` from this folder.
   - Add the environment variables from `.env.example` in Vercel → Settings → Environment Variables. Never put a secret in a `NEXT_PUBLIC_` variable.
   - The cron schedules in `vercel.json` (every 30 min / 10 min) need a **Pro** plan. On Hobby, Vercel only allows daily crons, and Hobby is for non-commercial use only.
4. **Invite people** from Admin → People and access: Janine (j@etc-etc.com.au), Steph (stephr@), Hollie (holliew@), Steven (stevent@).

## Live email feed (built 28 Nov 2026)
- **Power Automate flow** "Intl Hub email drop - peterm inbox" (Yochi default environment, owner peterm@).
  - Trigger: Office 365 "When a new email arrives (V3)", Inbox, no attachments.
  - Action: SharePoint "Create file" in `Shared Documents/ALL-SHARES/Finance/SYSTEMS/Intl Hub Email Drop`.
    - Name: `concat('mail-', formatDateTime(utcNow(),'yyyyMMdd-HHmmss'), '-', guid(), '.json')`
    - Content: `string(triggerOutputs()?['body'])`
- **Hub:** `/api/cron/email` runs every 5 minutes, reading new files through Microsoft Graph (Sites.Read.All).
  - Claude triages each email. An update to an existing action is posted on that action; new work becomes a suggestion in the Email inbox; new countries and new external contacts are suggested.
  - Your own emails, no-reply senders, newsletters and anything about Glitter or UBS are skipped.
  - Every file processed is recorded in `intl.email_drop_files`. The Hub cannot delete files from the folder; clear it occasionally if it grows.
- **Nothing is ever sent by the Hub.** The task agent saves drafts only, and Open in Outlook opens a pre-filled message for a person to send.

## Still to build
- **Phase 2:** morning email scan of peterm@ + finance@ → suggested actions in the Email inbox, new-market detection, contact suggestions from signatures; documents uploaded in the Hub filed into the matching `1.International Confidential` folder.
- **Phase 3:** Ask the Hub research engine (Hub data + data lake + SharePoint index + email summaries + web), playbook auto-updates, and the monthly check of royalties, fees and recharges against Xero invoices.

## Local development
`npm install`, put real values in `.env.local`, then `npm run dev` (port 3200).
Security tests for the SQL run against an in-memory Postgres (see the session notes); 17/17 pass.

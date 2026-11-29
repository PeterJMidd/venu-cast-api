-- Stale-proposal check: proposals from older email (the history import goes back to May) are often already
-- dealt with. The Hub reads the later emails and tasks for the same market and flags each proposal
-- resolved / current / unclear with the evidence. A person then clears them in bulk.
-- 'resolved' is its own status - "already done", not a judgement on the proposal - so the learning loop
-- (which reads approved/dismissed only) is not taught that these were bad suggestions.
alter table intl.proposals drop constraint if exists proposals_status_check;
alter table intl.proposals add constraint proposals_status_check check (status in ('pending','approved','dismissed','merged','resolved'));
alter table intl.proposals add column if not exists triage text check (triage in ('resolved','current','unclear'));
alter table intl.proposals add column if not exists triage_note text;
alter table intl.proposals add column if not exists triage_email_id uuid references intl.email_items(id) on delete set null;
alter table intl.proposals add column if not exists triaged_at timestamptz;

-- Proposal de-duplication: the same piece of work is often raised in several emails (the six-month history
-- import produced 288 proposals, many repeats). Repeats fold into one proposal ("raised in N emails"), and a
-- proposal already covered by an existing task folds into that task. 'merged' is not a judgement on the
-- proposal - the learning loop only reads approved/dismissed - and any merge can be undone from the inbox.
alter table intl.proposals drop constraint if exists proposals_status_check;
alter table intl.proposals add constraint proposals_status_check check (status in ('pending','approved','dismissed','merged'));
alter table intl.proposals add column if not exists merged_into uuid references intl.proposals(id) on delete set null;  -- the proposal kept
alter table intl.proposals add column if not exists merge_reason text;
create index if not exists proposals_merged_into on intl.proposals(merged_into) where merged_into is not null;

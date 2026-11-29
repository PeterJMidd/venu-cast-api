-- Email proposals can now be decided from Decisions / review mode with the Hub's stale-check as the recommendation,
-- so their outcomes are logged alongside the other kinds.
alter table intl.rec_outcomes drop constraint if exists rec_outcomes_source_check;
alter table intl.rec_outcomes add constraint rec_outcomes_source_check check (source in ('document','compliance','urgent','fee','contact','proposal'));

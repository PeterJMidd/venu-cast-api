-- Plans drafted outside the Hub (e.g. prepared in bulk by Claude for review)
-- are loaded as placeholder versions; the agent treats them as the current plan.
alter table intl.action_plans drop constraint action_plans_source_check;
alter table intl.action_plans add constraint action_plans_source_check check (source in ('agent','edited','placeholder'));

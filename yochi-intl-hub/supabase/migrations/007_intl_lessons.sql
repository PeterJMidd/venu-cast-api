-- Self-updating playbooks: completed actions get a "lesson" run that writes
-- what was done into the knowledge base.
alter table intl.agent_runs drop constraint agent_runs_mode_check;
alter table intl.agent_runs add constraint agent_runs_mode_check
  check (mode in ('propose','research','execute','routine','lesson'));
alter table intl.actions add column learned_at timestamptz;

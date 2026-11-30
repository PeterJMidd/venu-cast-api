-- Tokens used by every Claude call the Hub makes (lib/ai.ts), so the API spend can be seen by job and model.
-- Nothing about the prompt or answer is kept - only counts, the estimated cost, and the error for a failed call.
create table intl.ai_usage (
  id          bigserial primary key,
  at          timestamptz not null default now(),
  job         text not null,          -- the Hub module that made the call (emailscan, riskradar, agent ...)
  model       text,
  input       int not null default 0,  -- uncached input tokens
  output      int not null default 0,  -- output tokens (thinking included)
  cache_read  int not null default 0,
  cache_write int not null default 0,
  cost_usd    numeric(12,5) not null default 0,
  ms          int,
  status      int,
  error       text
);
create index ai_usage_at on intl.ai_usage (at desc);
alter table intl.ai_usage enable row level security;
create policy aiu_read on intl.ai_usage for select using (intl.is_admin());
grant select on intl.ai_usage to authenticated;
grant all on intl.ai_usage to service_role;
grant usage, select on sequence intl.ai_usage_id_seq to service_role;

-- A master switch for the Hub's AI: while intl.app_flags 'ai_paused' is 'on', lib/ai.ts refuses every Claude call
-- (nothing is sent, nothing is charged). Jobs fail softly and retry once it is turned off (email stays queued).
create table if not exists intl.app_flags (
  key        text primary key,
  value      text not null,
  note       text,
  updated_at timestamptz not null default now()
);
alter table intl.app_flags enable row level security;
create policy flags_read on intl.app_flags for select using (intl.is_admin());
grant select on intl.app_flags to authenticated;
grant all on intl.app_flags to service_role;
insert into intl.app_flags (key, value, note) values ('ai_paused', 'on', 'Paused 1-Dec-26 by Peter to stop API spend')
on conflict (key) do update set value = excluded.value, note = excluded.note, updated_at = now();

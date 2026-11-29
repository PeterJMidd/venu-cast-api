-- Delivery-risk radar: each morning every open task due in the next three weeks (or already overdue) is read
-- against its recent updates, emails, waits and plan and rated on track / at risk / late, with the reason and
-- the next step that would unblock it. A task that newly turns at risk tells its owner (a task notification -
-- allowed under the "nothing sends except task notifications" rule) and appears in the 7am update.
alter table intl.actions add column if not exists risk text check (risk in ('on_track','at_risk','late'));
alter table intl.actions add column if not exists risk_note text;
alter table intl.actions add column if not exists risk_next_step text;
alter table intl.actions add column if not exists risk_checked_at timestamptz;
alter table intl.actions add column if not exists risk_since timestamptz;   -- when it last turned at risk / late
create index if not exists actions_risk on intl.actions(risk) where risk in ('at_risk','late');

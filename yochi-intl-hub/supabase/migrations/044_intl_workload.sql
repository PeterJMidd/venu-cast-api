-- Workload and rebalancing: each delivery-team member has a weekly capacity (tasks a week they can land).
-- When someone's next three weeks run over it, the Hub proposes moving tasks to a teammate with room (within the
-- team split) or pushing back a date that isn't a compliance deadline; tasks held under a placeholder owner
-- ("Finance", "In-market accountant") get a real owner proposed. All of it goes through Decisions (task tidy-ups).
alter table intl.profiles add column if not exists weekly_capacity int check (weekly_capacity between 0 and 50);  -- null = not on the delivery team

update intl.profiles set weekly_capacity = 6 where lower(email) in ('holliew@yochi.com.au','stevent@yochi.com.au','shannonb@yochi.com.au','kristal@yochi.com.au') and weekly_capacity is null;
update intl.profiles set weekly_capacity = 4 where lower(email) = 'peterm@yochi.com.au' and weekly_capacity is null;

alter table intl.hygiene_findings drop constraint if exists hygiene_findings_kind_check;
alter table intl.hygiene_findings add constraint hygiene_findings_kind_check
  check (kind in ('duplicate','wrong_market','no_due','no_stream','wrong_owner','no_owner','move_owner','move_date'));

-- Fix: deadlines anchored on a month end drifted (31 Jan -> 30 Apr -> 30 Jul -> 30 Oct)
-- because each step was added to the previous, already-clamped date. Each occurrence
-- is now counted from the anchor (31 Jan + 6 months = 31 Jul).
create or replace function intl.generate_events(p_months int default 15) returns int
language plpgsql security definer set search_path = intl, public as $$
declare o record; d date; step interval; k int; n int := 0; horizon date := current_date + (p_months || ' months')::interval;
begin
  for o in select * from intl.obligations where is_active loop
    step := case o.frequency when 'monthly' then interval '1 month'
                             when 'quarterly' then interval '3 months'
                             when 'annual' then interval '1 year' else null end;
    k := 0;
    d := o.first_due;
    -- skip forward to the first occurrence no more than 2 months in the past
    while step is not null and d < current_date - interval '2 months' loop k := k + 1; d := o.first_due + k * step; end loop;
    loop
      exit when d > horizon;
      insert into intl.events(market_id, title, kind, starts_on, obligation_id)
      values (o.market_id, o.title, case when o.title ilike '%P&L meeting%' then 'pnl_meeting' else 'deadline' end,
              d, o.id)
      on conflict (obligation_id, starts_on) do nothing;
      if found then n := n + 1; end if;
      exit when step is null;
      k := k + 1;
      d := o.first_due + k * step;
    end loop;
  end loop;
  return n;
end $$;

-- remove drifted future deadlines nobody has touched (no task, no copy, still open);
-- the generator then lays down the correct dates
with sched as (
  select o.id, (o.first_due + g * case o.frequency when 'monthly' then interval '1 month'
                                                    when 'quarterly' then interval '3 months'
                                                    else interval '1 year' end)::date as d
  from intl.obligations o, generate_series(0, 400) g
  where o.is_active and o.frequency in ('monthly','quarterly','annual')
)
delete from intl.events e
where e.obligation_id is not null and e.starts_on >= current_date and e.status = 'open'
  and e.action_id is null and e.document_id is null
  and exists (select 1 from intl.obligations o where o.id = e.obligation_id and o.is_active and o.frequency <> 'once')
  and not exists (select 1 from sched s where s.id = e.obligation_id and s.d = e.starts_on);

select intl.generate_events(15);

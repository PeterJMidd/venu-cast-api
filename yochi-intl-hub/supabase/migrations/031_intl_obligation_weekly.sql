-- Obligations can be weekly or half-yearly, and can be owed TO us by a partner
-- (reports and accounts under the licence) rather than lodged by us.
alter table intl.obligations drop constraint obligations_frequency_check;
alter table intl.obligations add constraint obligations_frequency_check
  check (frequency in ('once','weekly','monthly','quarterly','half_yearly','annual'));
alter table intl.obligations add column owed_by text not null default 'us' check (owed_by in ('us','partner'));

-- weekly items are laid down 3 months ahead only (a calendar, not 65 entries)
create or replace function intl.generate_events(p_months int default 15) returns int
language plpgsql security definer set search_path = intl, public as $$
declare o record; d date; step interval; k int; n int := 0; horizon date;
begin
  for o in select * from intl.obligations where is_active loop
    step := case o.frequency when 'weekly' then interval '7 days'
                             when 'monthly' then interval '1 month'
                             when 'quarterly' then interval '3 months'
                             when 'half_yearly' then interval '6 months'
                             when 'annual' then interval '1 year' else null end;
    horizon := current_date + (case when o.frequency = 'weekly' then least(p_months, 3) else p_months end || ' months')::interval;
    k := 0;
    d := o.first_due;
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

-- the existing contract items are owed to us by the partner
update intl.obligations set owed_by = 'partner'
where title ilike '%royalty received%' or title ilike '%royalty payment%' or title ilike '%activity report%';

-- keep the agent's full research beside the short summary, so findings can be re-extracted
alter table intl.obligation_verifications add column research text;

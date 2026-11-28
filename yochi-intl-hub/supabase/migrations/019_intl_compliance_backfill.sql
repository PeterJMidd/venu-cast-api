-- Past FY27 deadlines (from 1 Jul 2026) for recurring filings, so each one can
-- be confirmed as filed with a copy attached. Marked so they read as "confirm".
do $$
declare o record; d date; step interval;
begin
  for o in select * from intl.obligations where is_active and needs_copy and frequency in ('monthly','quarterly','annual') loop
    step := case o.frequency when 'monthly' then interval '1 month' when 'quarterly' then interval '3 months' else interval '1 year' end;
    d := (o.first_due - step)::date;
    while d >= date '2026-07-01' loop
      insert into intl.events(market_id, title, kind, starts_on, obligation_id, notes)
      values (o.market_id, o.title, 'deadline', d, o.id, 'Past deadline added for the compliance register: confirm it was filed and attach the copy, or mark not required.')
      on conflict (obligation_id, starts_on) do nothing;
      d := (d - step)::date;
    end loop;
  end loop;
end $$;

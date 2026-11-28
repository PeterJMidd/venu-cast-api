-- International share of each firm's fees, and ETC payments are not fees.
alter table intl.firms add column fees_intl numeric(16,2) not null default 0;
update intl.firms set xero_names = '{}' where name = 'ETC (Janine Allis)';

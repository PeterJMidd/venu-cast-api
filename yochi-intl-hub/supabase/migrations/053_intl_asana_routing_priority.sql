-- Routing keywords are checked in priority order (lower first), so an insurance item that mentions an agreement
-- still goes to Insurance. Contract words send unclassified signing / agreement work to the JV + MFA project.
alter table intl.asana_projects add column if not exists route_priority int not null default 100;
update intl.asana_projects set route_priority = 10 where name like '%Insurance, Risk + Regulatory%';
update intl.asana_projects set route_priority = 20,
  route_keywords = '{agreement,agreements,sha,mfa,mdfa,oa,mou,deed,licence,license,countersign,execute,signing,guarantor,guarantee,completion,lease,landlord}'
  where name like '%JV + Master Franchise Contracts%';

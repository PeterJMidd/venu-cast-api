-- New Hub tasks go to the right Asana project instead of all landing in one. Rules per project, checked in order:
-- keyword (whole word in the title) > market (code prefix, e.g. SEA covers SEA-TH) > stream; anything unmatched goes
-- to the push_new project. Edit the rules here (or in the table) as projects change.
alter table intl.asana_projects add column if not exists route_keywords text[] not null default '{}';   -- whole words, any case
alter table intl.asana_projects add column if not exists route_markets  text[] not null default '{}';
alter table intl.asana_projects add column if not exists route_streams  text[] not null default '{}';

update intl.asana_projects set route_markets = '{SEA}'                                   where name = 'SEA Compliance Project';
update intl.asana_projects set route_streams = '{agreements}'                            where name like '%JV + Master Franchise Contracts%';
update intl.asana_projects set route_keywords = '{insurance,insurer,d&o,policy,policies,cover,liability,sanctions,sanction}' where name like '%Insurance, Risk + Regulatory%';
update intl.asana_projects set route_streams = '{statutory,accounting,setup}'           where name like '%Foreign Entities%';

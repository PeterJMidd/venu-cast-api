-- The Hub's recommendation on a waiting decision (accept / set aside, confidence, one-line reason), so a person
-- can clear the clear-cut ones in bulk. Document findings carry theirs inside the finding (source_reviews.findings);
-- suggested contacts carry it here. A recommendation never changes anything by itself.
alter table intl.contacts add column if not exists rec jsonb;   -- {action: accept|keep, confidence: high|medium|low, reason, at}

// Fee-verification findings that are not decisions (shared by the Decisions page,
// the briefing and the digest):
//  - read from a draft: nothing can be verified until the executed copy is found
//  - contingent cost clauses with no amount or rate (audit costs, inspections,
//    training at hourly rates, tax gross-ups): nothing to bill or record
//  - late-payment interest: handled by the late-payment terms panel
type Terms = { rate_pct?: number | null; amount?: number | null; basis?: string | null } | null;
export type FeeFindingLike = { kind: string; decision: string | null; agreement?: Terms };

export function isFeeNoise(f: FeeFindingLike) {
  if (f.decision || f.kind === "match") return true;
  const a = f.agreement;
  if (f.kind === "new" && a && a.amount == null && a.rate_pct == null) return true;
  if (f.kind === "new" && /interest/i.test(a?.basis ?? "")) return true;
  return false;
}

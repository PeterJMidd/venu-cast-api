// The Hub's recommendation on an email proposal, from its stale check (client-safe, no server imports):
//  resolved with a cited later email -> set aside as already dealt with (high confidence; spot-checked 29 Nov 2026)
//  resolved without one -> set aside (medium); still open -> create the task (medium); unclear or unchecked -> none
export function proposalRec(p: { triage: string | null; triage_note: string | null; triage_email_id: string | null }) {
  if (p.triage === "resolved") return { action: "keep" as const, confidence: p.triage_email_id ? "high" : "medium", reason: `Already dealt with: ${p.triage_note ?? "later email shows it was done"}` };
  if (p.triage === "current") return { action: "accept" as const, confidence: "medium", reason: `Still open: ${p.triage_note ?? "no sign it was done"}` };
  return null;
}

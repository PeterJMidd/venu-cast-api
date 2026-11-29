"use client";

// Every decision waiting on a person, from every check in the Hub, in one list:
// compliance findings and urgent problems, fee findings, late-payment terms,
// suggested filing copies and WHT certificates, email proposals, suggested
// markets and contacts. Sorted by urgency.
import { useQuery } from "@tanstack/react-query";
import { proposalRec } from "./decisions-rec";
import { sb } from "@/lib/supabase/client";
import { must } from "@/lib/hooks";
import { isFeeNoise } from "@/lib/feenoise";

export type Decision = {
  key: string; type: string; group: string; title: string; detail: string | null; market_id: string | null;
  due: string | null; rank: number;   // lower = more urgent
  href: string; inline?: { api: string; run_id: string; finding_id: string; accept: string; keep: string };
  rec?: { action: "accept" | "keep"; confidence: string; reason: string } | null;   // the Hub's recommendation, if it has one
};

type Finding = { id: string; kind: string; title: string; decision: string | null; rec?: Decision["rec"]; hub: { next_due?: string | null } | null;
  official: { next_due?: string | null; note?: string | null; severity?: string; tracked?: string | null; frequency?: string | null } };
type FeeFinding = { id: string; fee_type: string; kind: string; decision: string | null; rec?: Decision["rec"]; clause: string | null; quote: string | null; agreement?: { rate_pct?: number | null; amount?: number | null; currency?: string | null; basis?: string | null } | null };

const latestPer = <T extends { market_id: string | null; created_at: string }>(rows: T[]) => {
  const seen = new Set<string>();
  return rows.sort((a, b) => b.created_at.localeCompare(a.created_at)).filter((r) => { const k = r.market_id ?? "GRP"; if (seen.has(k)) return false; seen.add(k); return true; });
};
const SEV: Record<string, number> = { critical: 0, high: 10, medium: 30 };

export function useDecisions(enabled = true) {
  return useQuery({
    queryKey: ["decisions"],
    enabled,
    queryFn: async (): Promise<Decision[]> => {
      const s = sb();
      const [ov, fv, lt, ev, wht, props, mk, ct, srcs, done, xnames, firmsugg, merges, tidy] = await Promise.all([
        must(s.from("obligation_verifications").select("id,market_id,created_at,status,findings").eq("status", "done")),
        must(s.from("fee_verifications").select("id,market_id,created_at,status,findings,document_title,executed").eq("status", "done")),
        must(s.from("late_payment_terms").select("market_id,rate_basis,rate_pct,clause_ref").eq("status", "proposed")),
        must(s.from("events").select("id,market_id,title,starts_on,suggestion").not("suggestion", "is", null).is("document_id", null).limit(200)),
        must(s.from("wht_items").select("org,credit_note,market_id,suggestion,certificate_status").not("suggestion", "is", null).neq("certificate_status", "received").limit(200)),
        must(s.from("proposals").select("id,market_id,title,reason,suggested_due,priority,triage,triage_note,triage_email_id").eq("status", "pending").limit(600)),
        must(s.from("markets").select("id,name").eq("confirmed", false)),
        must(s.from("contacts").select("id,full_name,organisation,email,role_title,notes,rec,contact_markets(market_id)").eq("approved", false).limit(300)),
        must(s.from("source_reviews").select("id,market_id,file_name,findings,created_at").order("created_at", { ascending: false }).limit(500)),
        // tasks the evidence says are finished: waiting for a yes, or closed by the Hub in the last 3 days (to glance at / reopen)
        must(s.from("completion_checks").select("id,status,confidence,evidence,evidence_url,evidence_date,created_at,actions(id,title,market_id,due_date)")
          .or(`status.eq.pending,and(status.eq.auto_closed,created_at.gte.${new Date(Date.now() - 3 * 86400_000).toISOString()})`).limit(200)),
        must(s.from("xero_name_suggestions").select("id,xero_name,spend,invoices,entities,reason,firms(name)").eq("status", "pending").limit(300)),
        must(s.from("firm_suggestions").select("id,domain,kind,name,category,country,handles,people,reason").eq("status", "pending").limit(200)),
        must(s.from("contact_merges").select("id,reason,keep:keep_id(full_name,organisation,email),drop:drop_id(full_name,organisation,email)").eq("status", "pending").limit(200)),
        must(s.from("hygiene_findings").select("id,kind,reason,due_date,stream,action_id,actions:action_id(title,market_id,due_date),keep:other_action_id(title),markets(name),profiles:assignee_id(full_name)").eq("status", "pending").limit(200)),
      ]);
      const out: Decision[] = [];
      for (const r of latestPer(ov as { id: string; market_id: string | null; created_at: string; findings: Finding[] }[])) {
        for (const f of r.findings ?? []) {
          if (f.decision || ["match", "internal"].includes(f.kind)) continue;
          const o = f.official ?? {};
          if (f.kind === "urgent") {
            if (o.tracked) continue;
            out.push({ key: `ov:${f.id}`, type: "urgent", group: "Urgent problems", title: f.title, detail: o.note ?? null, market_id: r.market_id, due: o.next_due ?? null,
              rank: SEV[o.severity ?? "high"] ?? 10, href: "/registers#verify", inline: { api: "/api/admin/compliance-verify/decide", run_id: r.id, finding_id: f.id, accept: "Raise as an issue", keep: "Dismiss" }, rec: f.rec ?? null });
          } else {
            const label = { difference: "Wrong date", new: "Missing obligation", not_applicable: "Doesn't apply", uncertain: "Could not confirm" }[f.kind] ?? f.kind;
            const canAccept = f.kind === "not_applicable" || (f.kind !== "uncertain" && !!o.next_due && !!o.frequency);
            out.push({ key: `ov:${f.id}`, type: f.kind, group: "Compliance dates", title: `${label}: ${f.title}`,
              detail: f.kind === "difference" ? `Hub ${f.hub?.next_due ?? "—"} → verified ${o.next_due ?? "—"}. ${o.note ?? ""}` : o.note ?? null,
              market_id: r.market_id, due: o.next_due ?? f.hub?.next_due ?? null, rank: f.kind === "difference" ? 20 : f.kind === "not_applicable" ? 40 : f.kind === "new" ? 50 : 60,
              href: "/registers#verify", rec: f.rec ?? null, ...(canAccept ? { inline: { api: "/api/admin/compliance-verify/decide", run_id: r.id, finding_id: f.id,
                accept: { difference: "Use verified date", new: "Add it", not_applicable: "Retire it" }[f.kind] ?? "Accept", keep: "Keep the Hub's" } } : {}) });
          }
        }
      }
      for (const r of latestPer(fv as { id: string; market_id: string; created_at: string; findings: FeeFinding[]; document_title: string | null; executed: boolean | null }[])) {
        if (r.executed === false) {   // only a draft was found: one item, not one per clause
          if ((r.findings ?? []).some((f) => !f.decision && f.kind !== "match"))
            out.push({ key: `fvd:${r.id}`, type: "fee", group: "Fee terms vs agreements", title: "Only a draft agreement found - fee terms can't be verified",
              detail: `${r.document_title ?? "Draft"}. Confirm whether the agreement has been signed, then run the fee check again on the executed copy.`, market_id: r.market_id, due: null, rank: 45, href: "/fees" });
          continue;
        }
        for (const f of r.findings ?? []) {
          if (isFeeNoise(f)) continue;
          const a = f.agreement;
          const amt = a ? [a.rate_pct != null ? `${a.rate_pct}%` : null, a.amount != null ? `${a.currency ?? ""} ${Number(a.amount).toLocaleString()}`.trim() : null, a.basis].filter(Boolean).join(" · ") : "";
          out.push({ key: `fv:${f.id}`, type: "fee", group: "Fee terms vs agreements", title: `${{ difference: "Fee differs from the agreement", new: "Fee in agreement, not in Hub", missing: "Fee in Hub, not found in agreement" }[f.kind] ?? f.kind}: ${f.fee_type.replace("_", " ")}`,
            detail: [amt, f.clause, r.document_title && `(${r.document_title})`].filter(Boolean).join(" · ") || null, market_id: r.market_id, due: null, rank: 45, href: "/fees", rec: f.rec ?? null,
            ...(f.kind !== "missing" ? { inline: { api: "/api/admin/fee-verify/decide", run_id: r.id, finding_id: f.id, accept: "Use the agreement's", keep: "Keep the Hub's" } } : {}) });
        }
      }
      for (const t of lt as { market_id: string; rate_basis: string | null; rate_pct: number | null; clause_ref: string | null }[])
        out.push({ key: `lt:${t.market_id}`, type: "terms", group: "Late-payment terms", title: "Confirm the late-payment interest terms", detail: [t.rate_pct ? `${t.rate_pct}% a year` : t.rate_basis, t.clause_ref].filter(Boolean).join(" · "),
          market_id: t.market_id, due: null, rank: 35, href: "/fees" });
      for (const e of ev as { id: string; market_id: string | null; title: string; starts_on: string; suggestion: { title?: string; confidence?: string } }[])
        out.push({ key: `ev:${e.id}`, type: "copy", group: "Filing copies found", title: `Copy found for: ${e.title} (${e.starts_on})`, detail: `${e.suggestion.title ?? ""} (${e.suggestion.confidence ?? "?"} confidence)`,
          market_id: e.market_id, due: null, rank: 70, href: "/registers#filings" });
      for (const w of wht as { org: number; credit_note: string; market_id: string | null; suggestion: { title?: string; confidence?: string } }[])
        out.push({ key: `wht:${w.org}:${w.credit_note}`, type: "wht", group: "WHT certificates found", title: `Possible WHT certificate: ${w.suggestion.title ?? ""}`, detail: `${w.suggestion.confidence ?? "?"} confidence`,
          market_id: w.market_id, due: null, rank: 65, href: "/fees" });
      for (const p of props as { id: string; market_id: string | null; title: string; reason: string | null; suggested_due: string | null; priority: string; triage: string | null; triage_note: string | null; triage_email_id: string | null }[])
        out.push({ key: `pr:${p.id}`, type: "proposal", group: "Tasks proposed from email", title: p.title, detail: p.reason, market_id: p.market_id, due: p.suggested_due,
          rank: p.priority === "high" || p.priority === "urgent" ? 25 : 55, href: "/inbox", rec: proposalRec(p),
          inline: { api: "/api/admin/proposals/decide", run_id: "", finding_id: p.id, accept: "Create task", keep: p.triage === "resolved" ? "Already dealt with" : "Dismiss" } });
      for (const m of mk as { id: string; name: string }[])
        out.push({ key: `mk:${m.id}`, type: "market", group: "Suggested markets", title: `New market mentioned in email: ${m.name}`, detail: null, market_id: null, due: null, rank: 80, href: "/admin" });
      for (const c of ct as { id: string; full_name: string; organisation: string | null; email: string | null; role_title: string | null; notes: string | null; rec: Decision["rec"]; contact_markets: { market_id: string }[] }[])
        out.push({ key: `ct:${c.id}`, type: "contact", group: "Suggested contacts", title: `${c.full_name}${c.organisation ? `, ${c.organisation}` : ""}${c.email ? ` <${c.email}>` : ""}`,
          detail: [c.role_title, c.notes].filter(Boolean).join(" · ") || "From an email signature", market_id: c.contact_markets?.[0]?.market_id ?? null, due: null, rank: 90, href: "/contacts",
          inline: { api: "/api/admin/contacts/decide", run_id: "", finding_id: c.id, accept: "Approve", keep: "Not relevant" }, rec: c.rec ?? null });
      const KIND_LABEL: Record<string, string> = { obligation: "Add deadline", action: "Create task", issue: "Raise issue", fee_check: "Re-check fees", market: "Update market", contact: "Add contact", knowledge: "Add to knowledge" };
      type SrcRow = { id: string; market_id: string | null; file_name: string; findings: { id: string; kind: string; title: string; detail: string; due: string; severity: string; decision: string | null; fold?: { into?: string } | null; rec?: Decision["rec"] }[] };
      // how many other documents raised the same change (folded into this one)
      const raised = new Map<string, number>();
      for (const r of srcs as SrcRow[]) for (const f of r.findings ?? []) if (f.fold?.into) raised.set(f.fold.into, (raised.get(f.fold.into) ?? 0) + 1);
      for (const r of srcs as SrcRow[])
        for (const f of r.findings ?? []) {
          if (f.decision) continue;
          const also = raised.get(`${r.id}:${f.id}`) ?? 0;
          out.push({ key: `src:${f.id}`, type: "source", group: "From documents", title: `${KIND_LABEL[f.kind] ?? f.kind}: ${f.title}`, detail: `${f.detail} (${r.file_name}${also ? `; also raised in ${also} other document${also === 1 ? "" : "s"}` : ""})`,
            market_id: r.market_id, due: /^\d{4}-\d{2}-\d{2}$/.test(f.due) ? f.due : null,
            rank: f.severity === "critical" ? 5 : f.severity === "high" ? 30 : f.severity === "low" ? 85 : 55, href: "/documents",
            inline: { api: "/api/admin/source/decide", run_id: r.id, finding_id: f.id, accept: KIND_LABEL[f.kind] ?? "Accept", keep: "Set aside" }, rec: f.rec ?? null });
        }
      for (const c of done as { id: string; status: string; confidence: string; evidence: string; evidence_date: string | null; actions: { id: string; title: string; market_id: string | null; due_date: string | null } | null }[]) {
        if (!c.actions) continue;
        const closed = c.status === "auto_closed";
        out.push({ key: `done:${c.id}`, type: "done", group: closed ? "Closed by the Hub" : "Tasks that look done", title: `${closed ? "Closed" : "Looks done"}: ${c.actions.title}`,
          detail: `${c.evidence}${c.evidence_date ? ` (${c.evidence_date})` : ""}${closed ? "" : ` - ${c.confidence} confidence`}`, market_id: c.actions.market_id, due: c.actions.due_date,
          rank: closed ? 95 : 15, href: `/actions?action=${c.actions.id}`,
          inline: { api: "/api/admin/done/decide", run_id: "", finding_id: c.id, accept: closed ? "Confirm" : "Mark done", keep: closed ? "Reopen" : "Not done yet" } });
      }
      type Tidy = { id: string; kind: string; reason: string; due_date: string | null; stream: string | null; action_id: string; actions: { title: string; market_id: string | null; due_date: string | null } | null;
        keep: { title: string } | null; markets: { name: string } | null; profiles: { full_name: string | null } | null };
      for (const t of tidy as unknown as Tidy[]) {
        if (!t.actions) continue;
        const what = t.kind === "duplicate" ? [`Duplicate: ${t.actions.title}`, `Merge into "${t.keep?.title ?? "?"}"`, "Merge"]
          : t.kind === "wrong_market" ? [`Wrong market: ${t.actions.title}`, `Re-file under ${t.markets?.name ?? "Group"}`, "Re-file"]
          : t.kind === "no_stream" ? [`No stream: ${t.actions.title}`, `Set stream to ${t.stream}`, "Set stream"]
          : t.kind === "no_due" ? [`No due date: ${t.actions.title}`, `Set due ${t.due_date}`, "Set date"]
          : t.kind === "move_date" ? [`Workload: ${t.actions.title}`, `Move due ${t.actions.due_date ?? "-"} to ${t.due_date}`, "Move date"]
          : t.kind === "move_owner" ? [`Workload: ${t.actions.title}`, `Hand to ${t.profiles?.full_name ?? "?"}`, "Hand over"]
          : t.kind === "no_owner" ? [`No owner: ${t.actions.title}`, `Give it to ${t.profiles?.full_name ?? "?"}`, "Set owner"]
          : [`Owner: ${t.actions.title}`, `Give it to ${t.profiles?.full_name ?? "?"}`, "Change owner"];
        out.push({ key: `tidy:${t.id}`, type: "tidy", group: ["move_owner", "move_date"].includes(t.kind) ? "Workload" : "Task tidy-ups", title: what[0], detail: `${what[1]}. ${t.reason}`, market_id: t.actions.market_id, due: t.actions.due_date,
          rank: 75, href: `/decisions?action=${t.action_id}`, inline: { api: "/api/admin/tidy/decide", run_id: "", finding_id: t.id, accept: what[2], keep: "Leave it" } });
      }
      type P = { full_name: string; organisation: string | null; email: string | null } | null;
      const who = (p: P) => (p ? `${p.full_name}${p.organisation ? `, ${p.organisation}` : ""}${p.email ? ` <${p.email}>` : ""}` : "?");
      for (const x of xnames as unknown as { id: string; xero_name: string; spend: number | null; invoices: number | null; entities: string | null; reason: string | null; firms: { name: string } | null }[])
        out.push({ key: `xn:${x.id}`, type: "xero_name", group: "Xero supplier names", title: `${x.firms?.name ?? "?"}: bill as "${x.xero_name}"?`,
          detail: [`${x.invoices ?? 0} invoices, AUD ${Math.round(Number(x.spend ?? 0)).toLocaleString()} since Jan 2025 (${x.entities ?? ""})`, x.reason].filter(Boolean).join(". "),
          market_id: null, due: null, rank: 87, href: "/contacts",
          inline: { api: "/api/admin/firms/xero", run_id: "", finding_id: x.id, accept: "Same firm", keep: "Not the same" } });
      for (const f of firmsugg as { id: string; domain: string; kind: string; name: string; category: string; country: string | null; handles: string | null; people: number; reason: string | null }[])
        out.push({ key: `fs:${f.id}`, type: "firm", group: "Suggested firms",
          title: f.kind === "add_domain" ? `Add ${f.domain} to ${f.name}` : `New firm: ${f.name} (${f.category}${f.country ? `, ${f.country}` : ""})`,
          detail: [`${f.people} contact${f.people === 1 ? "" : "s"} at ${f.domain}`, f.handles, f.reason].filter(Boolean).join(". "), market_id: null, due: null, rank: 86, href: "/contacts",
          inline: { api: "/api/admin/firms/decide", run_id: "", finding_id: f.id, accept: f.kind === "add_domain" ? "Add domain" : "Add firm", keep: "Leave out" } });
      for (const m of merges as unknown as { id: string; reason: string; keep: P; drop: P }[]) {
        if (!m.keep || !m.drop) continue;
        out.push({ key: `cm:${m.id}`, type: "contact_merge", group: "Duplicate contacts", title: `Same person? ${m.drop.full_name} / ${m.keep.full_name}`,
          detail: `Keep ${who(m.keep)}; merge in ${who(m.drop)} (${m.reason}).`, market_id: null, due: null, rank: 88, href: "/contacts",
          inline: { api: "/api/admin/contacts/merge", run_id: "", finding_id: m.id, accept: "Merge", keep: "Different people" } });
      }
      return out.sort((a, b) => a.rank - b.rank || (a.due ?? "9999").localeCompare(b.due ?? "9999"));
    },
  });
}

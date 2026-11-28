// Agreement fee register (server only, no AI): every up-front / milestone fee in
// each market's executed agreement (from the latest fee verification), or the
// Hub's fee terms where no agreement has been read, matched to Yochi IP's Xero
// invoices captured by the fee check. Admin decisions (linked invoices, "not due
// yet", "waived", "not applicable") survive each refresh.
import type { sbAdmin } from "./supabase/server";

type Db = ReturnType<typeof sbAdmin>;
const ONE_OFF = ["initial_fee", "franchise_fee", "territory_fee", "design_fee", "other"];
const COUNTRIES = ["malaysia", "thailand", "indonesia", "philippines", "vietnam", "singapore", "hong kong", "florida", "texas", "new york", "uk", "spain", "portugal"];

type Fee = { fee_type: string; label: string; amount: number; currency: string | null; due_rule: string | null; clause: string | null; source: "agreement" | "hub"; document_url: string | null };
type Invoice = { invoice_number: string; market_id: string; invoice_date: string; currency: string | null; subtotal: number; paid: number; outstanding: number; status: string; kind: string; description: string | null };

export function patternOf(f: { label: string; due_rule: string | null }) {
  const t = `${f.label} ${f.due_rule ?? ""}`.toLowerCase();
  if (/^\s*(total|aggregate)\b/.test(f.label.toLowerCase()) || /\(aggregate of/.test(t)) return "total";
  if (/renewal|on request|if requested/.test(t)) return "conditional";
  if (/per (new )?(store|yo-?chi business)|each (new )?yo-?chi business|per new|for each of the first|before (the )?opening|prior to the opening/.test(t)) return "per_store";
  return "one_off";
}
const near = (a: number, b: number) => Math.abs(a - b) <= Math.max(1, 0.01 * Math.abs(b));
const sameCcy = (fee: Fee, inv: Invoice) => !fee.currency || !inv.currency || fee.currency.toUpperCase() === inv.currency.toUpperCase();
const words = (s: string) => COUNTRIES.filter((c) => s.toLowerCase().includes(c));

export async function refreshSchedule(db: Db) {
  const [{ data: markets }, { data: runs }, { data: terms }, { data: invoices }, { data: existing }] = await Promise.all([
    db.from("markets").select("id,code,name"),
    db.from("fee_verifications").select("market_id,findings,executed,document_url,created_at").eq("status", "done").order("created_at", { ascending: false }),
    db.from("fee_terms").select("market_id,fee_type,amount,currency,basis,due_rule,clause_ref"),
    db.from("fee_invoices").select("invoice_number,market_id,invoice_date,currency,subtotal,paid,outstanding,status,kind,description"),
    db.from("fee_schedule").select("id,key,market_id,linked,state"),
  ]);
  const now = new Date().toISOString();
  const firstInvoice = (invoices ?? []).reduce((a, i) => (!a || i.invoice_date < a ? i.invoice_date : a), "");
  let n = 0;
  for (const m of markets ?? []) {
    const run = runs?.find((r) => r.market_id === m.id);
    const fees: Fee[] = [];
    if (run) {
      for (const f of (run.findings ?? []) as { fee_type: string; agreement: { amount?: number | null; currency?: string | null; basis?: string | null; due_rule?: string | null } | null; clause: string | null }[]) {
        const a = f.agreement;
        if (!a?.amount || Number(a.amount) <= 0 || !ONE_OFF.includes(f.fee_type)) continue;
        fees.push({ fee_type: f.fee_type, label: a.basis || f.fee_type.replace("_", " "), amount: Number(a.amount), currency: a.currency ?? null,
          due_rule: a.due_rule ?? null, clause: f.clause, source: "agreement", document_url: run.document_url ?? null });
      }
    } else {
      for (const t of (terms ?? []).filter((x) => x.market_id === m.id && x.amount && ONE_OFF.includes(x.fee_type))) {
        fees.push({ fee_type: t.fee_type, label: t.basis || t.fee_type.replace("_", " "), amount: Number(t.amount), currency: t.currency,
          due_rule: t.due_rule, clause: t.clause_ref ?? null, source: "hub", document_url: null });
      }
    }
    if (!fees.length) {
      await db.from("fee_schedule").update({ is_current: false }).eq("market_id", m.id);
      continue;
    }

    const inv = ((invoices ?? []) as Invoice[]).filter((i) => i.market_id === m.id && i.kind !== "credit" && Number(i.subtotal) > 0);
    const taken = new Set<string>();
    const rows = fees.map((f) => {
      const key = `${m.code}:${f.fee_type}:${f.amount}:${(f.currency ?? "").toUpperCase()}:${(f.clause ?? "").toLowerCase().replace(/\s+/g, "")}:${f.label.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 40)}`.slice(0, 300);
      return { f, key, pattern: patternOf(f), prior: existing?.find((e) => e.key === key), matched: [] as string[] };
    });
    // manual links first, then exact amounts (one-off fees first), then a shared country name
    for (const r of rows) for (const x of r.prior?.linked ?? []) taken.add(x);
    for (const pass of ["one_off", "per_store", "conditional"]) {
      for (const r of rows.filter((x) => x.pattern === pass)) {
        for (const i of inv) {
          if (taken.has(i.invoice_number) || !sameCcy(r.f, i) || !near(Number(i.subtotal), r.f.amount)) continue;
          r.matched.push(i.invoice_number);
          taken.add(i.invoice_number);
          if (pass === "one_off") break;
        }
      }
    }
    // instalments the agreement spells out ("10% (£15,050) prior to execution; 40% on execution ...")
    for (const r of rows.filter((x) => x.pattern === "one_off" && !x.matched.length)) {
      const pcts = [...(r.f.due_rule ?? "").matchAll(/(\d{1,2})\s*%/g)].map((x) => Number(x[1]) / 100);
      for (const p of pcts) {
        const i = inv.find((x) => !taken.has(x.invoice_number) && sameCcy(r.f, x) && near(Number(x.subtotal), r.f.amount * p));
        if (i) { r.matched.push(i.invoice_number); taken.add(i.invoice_number); }
      }
    }
    for (const r of rows.filter((x) => x.pattern === "one_off" && !x.matched.length)) {
      const c = words(r.f.label);
      if (!c.length) continue;
      const i = inv.find((x) => !taken.has(x.invoice_number) && sameCcy(r.f, x) && x.kind !== "header_only" && words(x.description ?? "").some((w) => c.includes(w)));
      if (i) { r.matched.push(i.invoice_number); taken.add(i.invoice_number); }
    }

    const keys: string[] = [];
    for (const r of rows) {
      const all = [...new Set([...r.matched, ...(r.prior?.linked ?? [])])];
      const hits = inv.filter((i) => all.includes(i.invoice_number));
      const billed = hits.reduce((s, i) => s + Number(i.subtotal), 0);
      const status = r.pattern === "total" ? "info"
        : r.pattern === "one_off" ? (billed >= 0.99 * r.f.amount ? "billed" : billed > 0 ? "part" : "not_found")
        : billed > 0 ? "billed" : "info";
      const row = {
        market_id: m.id, key: r.key, fee_type: r.f.fee_type, label: r.f.label.slice(0, 300), amount: r.f.amount, currency: r.f.currency,
        due_rule: r.f.due_rule, clause: r.f.clause, pattern: r.pattern, source: r.f.source, document_url: r.f.document_url,
        matched: r.matched, billed, paid: hits.reduce((s, i) => s + Number(i.paid), 0), outstanding: hits.reduce((s, i) => s + Number(i.outstanding), 0),
        status, is_current: true, refreshed_at: now,
      };
      await db.from("fee_schedule").upsert(row, { onConflict: "key" });
      keys.push(r.key);
      n++;

      // fees due on signing of an executed agreement with nothing billed: raise it
      const ref = `fee:${m.code}:upfront:${r.key}`;
      const rule = r.f.due_rule ?? "";
      const dueOnSigning = /execution|signing|signature/i.test(rule) && !/lease|open/i.test(rule.split(/[;.]/)[0]);
      if (r.pattern === "one_off" && (status === "not_found" || status === "part") && dueOnSigning && run?.executed && !r.prior?.state) {
        const { data: open } = await db.from("issues").select("id,status").eq("source_ref", ref).maybeSingle();
        const text = { title: `${m.name}: ${r.f.label.slice(0, 80)} - ${status === "part" ? "only part invoiced" : "no invoice found"}`,
          description: `The executed agreement (${r.f.clause ?? "fee schedule"}) sets ${r.f.currency ?? ""} ${r.f.amount.toLocaleString()} payable "${rule.slice(0, 200)}". ` +
            (status === "part" ? `Invoices found total ${r.f.currency ?? ""} ${billed.toLocaleString()}. ` : "No matching Yochi IP invoice was found in Xero. ") +
            `Yochi IP invoices in the lake go back to ${firstInvoice || "Oct 2025"}, so anything billed earlier will not show. Link the invoice on the Fees page, or mark it not due yet / waived.`,
          severity: "medium" };
        if (!open) await db.from("issues").insert({ source_ref: ref, market_id: m.id, stream: "commercial", raised_by: "Fee check", ...text });
        else if (open.status !== "resolved") await db.from("issues").update(text).eq("id", open.id);
      } else {
        await db.from("issues").update({ status: "resolved", resolved_at: now.slice(0, 10), resolution: "Billed, or marked on the Fees page." })
          .eq("source_ref", ref).neq("status", "resolved");
      }
    }
    const stale = (existing ?? []).filter((e) => e.market_id === m.id && !keys.includes(e.key)).map((e) => e.id);
    if (stale.length) await db.from("fee_schedule").update({ is_current: false }).in("id", stale);
  }
  return n;
}

// Admin decision on one register line.
export async function decideSchedule(db: Db, id: string, change: { linked?: string[]; state?: string | null; note?: string | null }, who: string) {
  const patch: Record<string, unknown> = { decided_by: who };
  if (change.linked) patch.linked = change.linked.map(String).slice(0, 20);
  if (change.state !== undefined) {
    if (change.state !== null && !["not_due", "waived", "n_a"].includes(change.state)) throw new Error("Bad state");
    patch.state = change.state;
  }
  if (change.note !== undefined) patch.note = change.note ? String(change.note).slice(0, 1000) : null;
  const { error } = await db.from("fee_schedule").update(patch).eq("id", id);
  if (error) throw new Error(error.message);
  await refreshSchedule(db);
}

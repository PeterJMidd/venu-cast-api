"use client";

// Health: is the Hub's unattended work running? Every scheduled job against its cadence, the queues that should
// drain, the morning outputs that should exist and the email feed. Problems also appear in the 7am update.
import { useQuery } from "@tanstack/react-query";
import { useMe } from "@/lib/hooks";
import { Empty, Section } from "@/components/ui";

type Check = { area: string; name: string; status: "ok" | "warn" | "fail"; detail: string };
const DOT: Record<string, string> = { ok: "bg-emerald-500", warn: "bg-amber-500", fail: "bg-red-600" };
const WORD: Record<string, string> = { ok: "OK", warn: "Check", fail: "Problem" };

export default function HealthPage() {
  const { data: me } = useMe();
  const { data, isLoading, refetch, isFetching } = useQuery({
    queryKey: ["health"],
    enabled: me?.role === "admin",
    refetchInterval: 60_000,
    queryFn: async () => { const r = await fetch("/api/admin/health"); if (!r.ok) throw new Error(`Error ${r.status}`); return (await r.json()).checks as Check[]; },
  });
  if (me && me.role !== "admin") return <Empty>Health is for Hub admins.</Empty>;
  const checks = data ?? [];
  const bad = checks.filter((c) => c.status !== "ok");
  const areas = [...new Set(checks.map((c) => c.area))];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Health</h1>
          <p className="mt-1 max-w-3xl text-sm text-gray-600">Whether the Hub&apos;s unattended work is running: each scheduled job against how often it should run, queues that should drain, the morning outputs and the email feed. Anything amber or red is also in the 7am update.</p>
        </div>
        <button onClick={() => refetch()} disabled={isFetching} className="btn-ghost">{isFetching ? "Checking…" : "Check again"}</button>
      </div>
      {isLoading ? <p className="text-sm text-gray-500">Checking…</p> : (
        <>
          <p className={`rounded border px-3 py-2 text-sm ${bad.some((c) => c.status === "fail") ? "border-red-200 bg-red-50 text-red-900" : bad.length ? "border-amber-200 bg-amber-50 text-amber-900" : "border-emerald-200 bg-emerald-50 text-emerald-900"}`}>
            {bad.length ? `${bad.length} thing${bad.length === 1 ? "" : "s"} to look at: ${bad.map((c) => c.name).join(", ")}.` : "Everything is running."}
          </p>
          {areas.map((a) => (
            <Section key={a} title={a}>
              <ul className="divide-y divide-gray-100 text-sm">
                {checks.filter((c) => c.area === a).map((c) => (
                  <li key={c.name} className="flex flex-wrap items-baseline gap-2 py-1.5">
                    <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${DOT[c.status]}`} aria-hidden />
                    <span className="w-16 shrink-0 text-xs font-medium text-gray-600">{WORD[c.status]}</span>
                    <span className="min-w-0 flex-1 font-medium">{c.name}</span>
                    <span className="text-xs text-gray-600">{c.detail}</span>
                  </li>
                ))}
              </ul>
            </Section>
          ))}
        </>
      )}
    </div>
  );
}

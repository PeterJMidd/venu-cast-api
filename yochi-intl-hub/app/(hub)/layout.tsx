"use client";

import { Suspense, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { sb } from "@/lib/supabase/client";
import { useMe } from "@/lib/hooks";
import ActionDrawer from "@/components/ActionDrawer";
import { useDecisions } from "@/lib/decisions";
import { useQuery } from "@tanstack/react-query";

const NAV = [
  { href: "/me", label: "My work" },
  { href: "/", label: "Overview" },
  { href: "/briefing", label: "Briefing" },
  { href: "/board", label: "Board report" },
  { href: "/reviews", label: "Reviews" },
  { href: "/actions", label: "Action log" },
  { href: "/execute", label: "Execution" },
  { href: "/outbox", label: "Outbox" },
  { href: "/issues", label: "Issues" },
  { href: "/waiting", label: "Waiting on others" },
  { href: "/risk", label: "At risk" },
  { href: "/workload", label: "Workload" },
  { href: "/trends", label: "Trends" },
  { href: "/registers", label: "Registers" },
  { href: "/audit", label: "Audit checklist" },
  { href: "/calendar", label: "Calendar" },
  { href: "/fees", label: "Fees" },
  { href: "/recharges", label: "Recharges" },
  { href: "/pnl", label: "P&L meetings" },
  { href: "/documents", label: "Documents" },
  { href: "/contacts", label: "Contacts" },
  { href: "/knowledge", label: "Knowledge" },
  { href: "/ask", label: "Ask the Hub" },
];
const ADMIN_NAV = [
  { href: "/decisions", label: "Decisions" },
  { href: "/inbox", label: "Email inbox" },
  { href: "/learning", label: "Learning" },
  { href: "/health", label: "Health" },
  { href: "/ai", label: "AI spend" },
  { href: "/admin", label: "Admin" },
];
// shown in the desktop bar; everything else sits under "More" (the full menu did not fit a laptop screen)
const PRIMARY = ["/decisions", "/me", "/", "/actions", "/execute", "/outbox", "/registers", "/fees"];

export default function HubLayout({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { data: me } = useMe();
  const [open, setOpen] = useState(false);
  const [more, setMore] = useState(false);
  // "How the Hub works" closes the menu for everyone
  const nav = [...(me?.role === "admin" ? [...NAV, ...ADMIN_NAV] : NAV), { href: "/how-it-works", label: "How the Hub works" }];
  const primary = PRIMARY.map((h) => nav.find((n) => n.href === h)).filter((n): n is (typeof nav)[number] => !!n);
  const rest = nav.filter((n) => !PRIMARY.includes(n.href));
  const { data: decisions = [] } = useDecisions(me?.role === "admin");
  // drafts ready to send (RLS limits the count to tasks this person can see)
  const { data: drafts = 0 } = useQuery({
    queryKey: ["email_drafts", "count"], enabled: !!me,
    queryFn: async () => (await sb().from("email_drafts").select("id", { count: "exact", head: true }).eq("status", "draft")).count ?? 0,
  });
  const badge = (href: string) => href === "/decisions" && decisions.length > 0
    ? <span className="ml-1 rounded-full bg-red-600 px-1.5 text-[10px] font-semibold text-white">{decisions.length}</span>
    : href === "/outbox" && drafts > 0 ? <span className="ml-1 rounded-full bg-amber-500 px-1.5 text-[10px] font-semibold text-white">{drafts}</span> : null;
  const active = (href: string) => (href === "/" ? pathname === "/" || pathname.startsWith("/markets") : pathname.startsWith(href));

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-gray-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-4 px-4 py-2.5">
          <button className="md:hidden" onClick={() => setOpen(!open)} aria-label="Menu">☰</button>
          <Link href="/" className="whitespace-nowrap font-bold text-brand-700">Yo-Chi International</Link>
          <nav className="hidden flex-1 items-center gap-1 md:flex">
            {primary.map((n) => (
              <Link key={n.href} href={n.href}
                className={`whitespace-nowrap rounded-md px-2.5 py-1.5 text-sm ${active(n.href) ? "bg-brand-50 font-semibold text-brand-700" : "text-gray-600 hover:bg-gray-100"}`}>
                {n.label}{badge(n.href)}
              </Link>
            ))}
            <div className="relative">
              {(() => { const cur = rest.find((n) => active(n.href)); return (
                <button onClick={() => setMore(!more)} aria-expanded={more} aria-haspopup="menu"
                  className={`whitespace-nowrap rounded-md px-2.5 py-1.5 text-sm ${cur ? "bg-brand-50 font-semibold text-brand-700" : "text-gray-600 hover:bg-gray-100"}`}>
                  {cur ? cur.label : "More"} ▾
                </button>); })()}
              {more && <>
                <div className="fixed inset-0 z-30" onClick={() => setMore(false)} aria-hidden />
                <div role="menu" className="absolute left-0 z-40 mt-1 grid w-64 grid-cols-2 gap-0.5 rounded-lg border border-gray-200 bg-white p-1.5 shadow-lg">
                  {rest.map((n) => (
                    <Link key={n.href} href={n.href} role="menuitem" onClick={() => setMore(false)}
                      className={`whitespace-nowrap rounded px-2 py-1.5 text-sm ${active(n.href) ? "bg-brand-50 font-semibold text-brand-700" : "text-gray-700 hover:bg-gray-100"}`}>{n.label}</Link>
                  ))}
                </div>
              </>}
            </div>
          </nav>
          <form className="ml-auto hidden md:block" onSubmit={(e) => { e.preventDefault(); const q = (new FormData(e.currentTarget).get("q") as string ?? "").trim(); if (q) router.push(`/search?q=${encodeURIComponent(q)}`); }}>
            <input name="q" placeholder="Search…" aria-label="Search the Hub" className="w-40 rounded-md border border-gray-300 px-2 py-1 text-sm focus:w-56 focus:border-brand-500 focus:outline-none" />
          </form>
          <div className="flex items-center gap-3 text-xs text-gray-500">
            <span className="hidden xl:inline">{me?.full_name ?? me?.email}</span>
            <button onClick={async () => { await sb().auth.signOut(); router.replace("/login"); }}
              className="rounded border border-gray-300 px-2 py-1 hover:bg-gray-50">Sign out</button>
          </div>
        </div>
        {open && (
          <nav className="flex flex-col border-t border-gray-100 px-4 py-2 md:hidden">
            {nav.map((n) => (
              <Link key={n.href} href={n.href} onClick={() => setOpen(false)}
                className={`rounded px-2 py-2 text-sm ${active(n.href) ? "font-semibold text-brand-700" : "text-gray-700"}`}>{n.label}{badge(n.href)}</Link>
            ))}
          </nav>
        )}
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6"><Suspense>{children}</Suspense></main>
      <Suspense><ActionDrawer /></Suspense>
    </div>
  );
}

"use client";
import { createBrowserClient } from "@supabase/ssr";
import { failureOf } from "../dberrors";

// Browser client. Every query is still filtered by row-level security in
// the database, so this key is safe to ship to the browser.
let _client: ReturnType<typeof createBrowserClient> | null = null;

export function sb() {
  if (!_client) {
    _client = createBrowserClient(
      process.env.NEXT_PUBLIC_SUPABASE_URL!,
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
      {
        db: { schema: "intl" },
        // a failed call on a page is reported to /api/db-error (which checks the sign-in), so Health sees it
        global: {
          fetch: async (input, init) => {
            const res = await fetch(input, init);
            if (!res.ok) {
              const f = await failureOf(String(input instanceof Request ? input.url : input), init?.method ?? "GET", res);
              if (f) fetch("/api/db-error", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...f, page: location.pathname }) }).catch(() => {});
            }
            return res;
          },
        },
      },
    );
  }
  return _client;
}

import { cookies } from "next/headers";
import { createServerClient } from "@supabase/ssr";
import { createClient } from "@supabase/supabase-js";
import { jwtSub, recordIfFailed } from "../dberrors";

// Server client acting AS the signed-in user (RLS applies).
export function sbServer() {
  const store = cookies();
  return createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
    {
      db: { schema: "intl" },
      // record failed calls made for a signed-in person (RLS refusals, bad columns) - lib/dberrors.ts
      global: {
        fetch: async (input, init) => {
          const res = await fetch(input, init);
          const key = process.env.SUPABASE_SERVICE_ROLE_KEY;
          if (!res.ok && key) {
            const auth = new Headers(init?.headers).get("authorization");
            await recordIfFailed(String(input instanceof Request ? input.url : input), init?.method ?? "GET", res, process.env.NEXT_PUBLIC_SUPABASE_URL!, key, { source: "server", user_id: jwtSub(auth) });
          }
          return res;
        },
      },
      cookies: {
        getAll: () => store.getAll(),
        setAll: (list) => {
          try {
            list.forEach(({ name, value, options }) => store.set(name, value, options));
          } catch {
            /* called from a server component - middleware refreshes instead */
          }
        },
      },
    },
  );
}

// Service-role client: bypasses RLS. Server-only (cron jobs, admin invites).
export function sbAdmin() {
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!key) throw new Error("SUPABASE_SERVICE_ROLE_KEY is not set");
  return createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, key, {
    db: { schema: "intl" },
    auth: { persistSession: false, autoRefreshToken: false },
    // never let Next.js cache database reads made by jobs; record any failed call (most writes don't check their result)
    global: {
      fetch: async (input, init) => {
        const res = await fetch(input, { ...init, cache: "no-store" });
        if (!res.ok) await recordIfFailed(String(input instanceof Request ? input.url : input), init?.method ?? "GET", res, process.env.NEXT_PUBLIC_SUPABASE_URL!, key);
        return res;
      },
    },
  });
}

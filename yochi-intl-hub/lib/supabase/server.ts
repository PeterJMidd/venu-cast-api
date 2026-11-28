import { cookies } from "next/headers";
import { createServerClient } from "@supabase/ssr";
import { createClient } from "@supabase/supabase-js";

// Server client acting AS the signed-in user (RLS applies).
export function sbServer() {
  const store = cookies();
  return createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
    {
      db: { schema: "intl" },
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
    // never let Next.js cache database reads made by jobs
    global: { fetch: (input, init) => fetch(input, { ...init, cache: "no-store" }) },
  });
}

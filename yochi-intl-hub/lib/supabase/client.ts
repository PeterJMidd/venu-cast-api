"use client";
import { createBrowserClient } from "@supabase/ssr";

// Browser client. Every query is still filtered by row-level security in
// the database, so this key is safe to ship to the browser.
let _client: ReturnType<typeof createBrowserClient> | null = null;

export function sb() {
  if (!_client) {
    _client = createBrowserClient(
      process.env.NEXT_PUBLIC_SUPABASE_URL!,
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!,
      { db: { schema: "intl" } },
    );
  }
  return _client;
}

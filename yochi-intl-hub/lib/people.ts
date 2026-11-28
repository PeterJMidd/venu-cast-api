import type { sbAdmin } from "./supabase/server";

// Ids of people who have signed in at least once. Task emails (assignments,
// updates, digests) only go to them, so someone set up in advance does not
// get emails for a Hub they cannot open yet.
export async function signedInIds(db: ReturnType<typeof sbAdmin>) {
  const ids = new Set<string>();
  for (let page = 1; page < 20; page++) {
    const { data } = await db.auth.admin.listUsers({ page, perPage: 200 });
    for (const u of data?.users ?? []) if (u.last_sign_in_at) ids.add(u.id);
    if (!data || data.users.length < 200) break;
  }
  return ids;
}

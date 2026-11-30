// Lists Hub accounts (auth users + profiles) and Yo-Chi internal contacts, for invite planning. Read-only.
import { sbAdmin } from "../lib/supabase/server";
async function main() {
  const db = sbAdmin();
  const { data: list } = await db.auth.admin.listUsers({ page: 1, perPage: 1000 });
  const { data: profs } = await db.from("profiles").select("id,email,full_name,role,is_active");
  console.log("ACCOUNTS");
  for (const u of list?.users ?? []) { const p = profs?.find((x) => x.id === u.id); console.log(u.email, "|", p?.full_name, "|", p?.role, "| active", p?.is_active, "| last sign-in", u.last_sign_in_at ?? "never"); }
  const { data: c } = await db.from("contacts").select("name,email,organisation,notes").ilike("email", "%@yochi.com.au");
  console.log("YOCHI CONTACTS"); for (const x of c ?? []) console.log(x.name, "|", x.email, "|", x.notes);
}
main().catch((e) => { console.error(e); process.exit(1); });

import { createClient } from "@supabase/supabase-js";
const db = createClient(process.env.NEXT_PUBLIC_SUPABASE_URL!, process.env.SUPABASE_SERVICE_ROLE_KEY!, { db: { schema: "intl" } });
(async () => {
  const { data: f } = await db.from("firms").select("name,country,category,email_domains");
  const { data: c } = await db.from("contacts").select("email").not("email", "is", null);
  const doms = new Set<string>();
  for (const x of f ?? []) for (const d of x.email_domains ?? []) doms.add(String(d).toLowerCase());
  for (const x of c ?? []) { const d = String(x.email).toLowerCase().split("@")[1]; if (d) doms.add(d); }
  const out = [...doms].filter((d) => !/yochi\.com\.au$|gmail|outlook|hotmail/.test(d)).sort();
  console.log(out.length, out.join(" "));
})();

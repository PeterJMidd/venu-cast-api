// Task comments with @mentions, posted to the linked Asana task straight away (server only).
// Asana turns <a data-asana-gid="..."/> in a story's html_text into a real mention and
// notifies that person. The Hub keeps the plain text ("@Name") and the mention list.
import type { sbAdmin } from "./supabase/server";
import { asana, paged } from "./asana";

type Db = ReturnType<typeof sbAdmin>;
export type Mention = { gid: string; name: string };

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// "[Hub] Author: text with @Name" -> Asana rich text with each tagged @Name as a mention
export function commentHtml(author: string, body: string, mentions: Mention[]) {
  let html = esc(body);
  // longest names first, so "@Ann Lee" is not split by a shorter "@Ann"
  for (const m of [...mentions].sort((a, b) => b.name.length - a.name.length)) {
    if (!/^\d+$/.test(m.gid)) continue;
    html = html.split(`@${esc(m.name)}`).join(`<a data-asana-gid="${m.gid}"/>`);
  }
  return `<body><strong>[Hub] ${esc(author)}:</strong> ${html}</body>`;
}

// everyone in the Asana workspace who can be tagged; refreshed at most daily
export async function refreshAsanaUsers(db: Db, force = false) {
  const { data: last } = await db.from("asana_users").select("refreshed_at").order("refreshed_at", { ascending: false }).limit(1);
  if (!force && last?.[0] && Date.now() - Date.parse(last[0].refreshed_at) < 86400_000) return 0;
  const ws = process.env.ASANA_WORKSPACE ?? "1180506962903903";
  const users = await paged<{ gid: string; name: string; email?: string }>(`/workspaces/${ws}/users?opt_fields=name,email&limit=100`);
  const now = new Date().toISOString();
  for (let i = 0; i < users.length; i += 200)
    await db.from("asana_users").upsert(users.slice(i, i + 200).map((u) => ({ gid: u.gid, name: u.name, email: u.email?.toLowerCase() ?? null, refreshed_at: now })));
  // Hub people get their Asana id, so they can be tagged by name
  const { data: people } = await db.from("profiles").select("id,email,asana_user_gid");
  for (const p of people ?? []) {
    const u = users.find((x) => x.email && x.email.toLowerCase() === p.email.toLowerCase());
    if (u && u.gid !== p.asana_user_gid) await db.from("profiles").update({ asana_user_gid: u.gid }).eq("id", p.id);
  }
  return users.length;
}

// post one comment to its Asana task (no-op if the task is not linked or it was already posted)
export async function pushComment(db: Db, commentId: string) {
  const { data: c } = await db.from("comments").select("id,body,mentions,author_id,asana_story_gid,actions!inner(asana_gid)").eq("id", commentId).single();
  const taskGid = (c?.actions as unknown as { asana_gid: string | null } | null)?.asana_gid;
  if (!c || c.asana_story_gid || !taskGid) return null;
  const { data: who } = c.author_id   // the Hub's own comments have no author
    ? await db.from("profiles").select("full_name,email").eq("id", c.author_id).maybeSingle() : { data: null };
  try {
    const res = await asana<{ data: { gid: string } }>(`/tasks/${taskGid}/stories`, {
      method: "POST", body: JSON.stringify({ data: { html_text: commentHtml(who?.full_name ?? who?.email ?? "Hub user", c.body, (c.mentions ?? []) as Mention[]) } }),
    });
    await db.from("comments").update({ asana_story_gid: res.data.gid, asana_error: null }).eq("id", c.id);
    return res.data.gid;
  } catch (e) {
    await db.from("comments").update({ asana_error: (e instanceof Error ? e.message : String(e)).slice(0, 300) }).eq("id", c.id);
    throw e;
  }
}

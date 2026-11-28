"use client";

import { sb } from "@/lib/supabase/client";

export default function DocLink({ doc }: { doc: { kind: string; url: string | null; storage_path: string | null; title: string; sharepoint_status?: string } }) {
  // once an upload has been filed into SharePoint, open the SharePoint copy
  if (doc.kind === "file" && doc.sharepoint_status === "filed" && doc.url) {
    return <a href={doc.url} target="_blank" rel="noreferrer" className="flex-1 truncate text-brand-700 hover:underline">{doc.title}</a>;
  }
  async function openFile() {
    const { data } = await sb().storage.from("intl-docs").createSignedUrl(doc.storage_path!, 300);
    if (data?.signedUrl) window.open(data.signedUrl, "_blank", "noopener");
  }
  return doc.kind === "link" ? (
    <a href={doc.url!} target="_blank" rel="noreferrer" className="flex-1 truncate text-brand-700 hover:underline">{doc.title}</a>
  ) : (
    <button onClick={openFile} className="flex-1 truncate text-left text-brand-700 hover:underline">{doc.title}</button>
  );
}


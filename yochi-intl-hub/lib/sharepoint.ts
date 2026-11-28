import type { Market } from "./types";

// where a new file belongs inside the market's SharePoint folder
export function sharepointTarget(m: Market | undefined, docType: string, version: string) {
  if (!m?.sharepoint_folder) return "00. To file - drop new docs here";
  const sub =
    docType === "agreement" ? (version === "executed" ? "1 Signed agreements" : "2 Drafts and unsigned")
    : ["corporate", "filing", "certificate", "declaration", "bank", "board", "approval"].includes(docType) ? "3 Corporate and company docs"
    : docType === "plan" ? "6 Business plans and other"
    : docType === "due_diligence" ? "0 Executive summary"
    : "6 Business plans and other";
  return `${m.sharepoint_folder}/${sub}`;
}


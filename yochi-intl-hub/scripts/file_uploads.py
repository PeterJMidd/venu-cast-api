"""File documents uploaded in the International Hub into SharePoint.

The Hub can read SharePoint but not write to it, so this runs on Peter's PC
and copies each pending upload into the locally synced SharePoint folder
(OneDrive then syncs it up). The Hub record is marked 'filed' and its link
switched to the SharePoint copy. Existing files are never overwritten.

Run:  py -I scripts/file_uploads.py            (once)
Needs: Supabase CLI signed in (reads the service key on each run).
"""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

REF = "vydhlivbjqyvvkfskdzb"
HUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.expanduser(r"~\Yochi\Yochi Team Sharepoint - ALL-SHARES\1.International Confidential")
WEB = "https://embraceyochi.sharepoint.com/sites/YochiTeamSharepoint/Shared%20Documents/ALL-SHARES/1.International%20Confidential/"
API = f"https://{REF}.supabase.co"


def secret_key():
    out = subprocess.run(f"npx --yes supabase@latest projects api-keys --project-ref {REF} --reveal -o json",
                         cwd=HUB, capture_output=True, text=True, shell=True).stdout
    keys = json.loads(out)
    keys = keys.get("keys", keys) if isinstance(keys, dict) else keys
    return next(k["api_key"] for k in keys if k.get("type") == "secret")


def call(key, method, path, body=None, profile=True, raw=False):
    headers = {"apikey": key}
    if profile:
        headers["Accept-Profile" if method == "GET" else "Content-Profile"] = "intl"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req) as r:
        payload = r.read()
        return payload if raw else (json.loads(payload) if payload else None)


def safe_rel(rel):
    # keep the target inside the International folder
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return os.path.join(*parts) if parts else None


def main():
    if not os.path.isdir(BASE):
        sys.exit(f"Synced folder not found: {BASE}")
    key = secret_key()
    docs = call(key, "GET", "/rest/v1/documents?select=id,title,storage_path,sharepoint_path&sharepoint_status=eq.pending&kind=eq.file&limit=50")
    filed = 0
    for d in docs or []:
        rel = safe_rel(d.get("sharepoint_path") or "")
        if not rel or not d.get("storage_path"):
            call(key, "PATCH", f"/rest/v1/documents?id=eq.{d['id']}", {"sharepoint_status": "failed", "notes": "No SharePoint path"})
            continue
        target = os.path.join(BASE, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        stem, ext = os.path.splitext(target)
        n = 2
        while os.path.exists(target):
            target = f"{stem} ({n}){ext}"
            n += 1
        try:
            blob = call(key, "GET", "/storage/v1/object/intl-docs/" + urllib.parse.quote(d["storage_path"]), profile=False, raw=True)
            with open(target, "wb") as f:
                f.write(blob)
            rel_final = os.path.relpath(target, BASE).replace("\\", "/")
            url = WEB + "/".join(urllib.parse.quote(p) for p in rel_final.split("/"))
            call(key, "PATCH", f"/rest/v1/documents?id=eq.{d['id']}",
                 {"sharepoint_status": "filed", "sharepoint_path": rel_final, "url": url})
            filed += 1
            print(f"filed: {d['title']} -> {rel_final}")
        except Exception as e:  # noqa: BLE001 - report and carry on with the next file
            print(f"FAILED {d['title']}: {e}")
            call(key, "PATCH", f"/rest/v1/documents?id=eq.{d['id']}", {"sharepoint_status": "failed"})
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC - {filed} filed, {len(docs or []) - filed} other")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch single CSAFE page scans from the public session archives by HTTP byte range (IJDAR revision).

The CSAFE Handwriting Database v2 (doi:10.25380/iastate.10062203.v2, CC BY 4.0) is distributed as three ~1.5 GB zip
archives that store the PNG pages uncompressed. external/csafe_v2/Session N_inventory.json lists every member with its
local-header offset, size and CRC-32. This script downloads only the requested members, checks the zip local header
(stored, no compression) and the CRC-32, and writes them to external/csafe_v2/<dest>/Session N/<file>.png.
Default request: the nine protocol pages (session 1 LND and WOZ repetitions 1-3; session 2 LND and WOZ; session 3 WOZ)
of every right-handed writer not already under external/csafe_v2/selected/.
"""
import argparse
import json
import re
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CS = ROOT / "external/csafe_v2"
WANT = {(1, "LND", 1), (1, "LND", 2), (1, "LND", 3), (1, "WOZ", 1), (1, "WOZ", 2), (1, "WOZ", 3),
        (2, "LND", 1), (2, "WOZ", 1), (3, "WOZ", 1)}
UA = {"User-Agent": "research-download-script/1.0"}


def url_of(session):
    rec = json.loads((CS / "record.json").read_text())
    return next(f["download_url"] for f in rec["files"] if f["name"] == f"Session {session}.zip")


def get_range(url, start, end, tries=5):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                assert r.status == 206, r.status
                return r.read()
        except Exception:                                   # transient network error: back off and retry
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def fetch(entry, url, dest):
    out = dest / entry["name"]
    if out.exists() and zlib.crc32(out.read_bytes()) == entry["crc"]:
        return "cached"
    name_len = len(entry["name"].encode())
    blob = get_range(url, entry["offset"], entry["offset"] + 30 + name_len + 512 + entry["compressed_size"])
    sig, _, _, method, _, _, crc, csize, size, nlen, xlen = struct.unpack("<IHHHHHIIIHH", blob[:30])
    assert sig == 0x04034B50 and method == 0 and csize == entry["compressed_size"], entry["name"]
    data = blob[30 + nlen + xlen:30 + nlen + xlen + csize]
    assert len(data) == csize and zlib.crc32(data) == entry["crc"], entry["name"]
    out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
    return "fetched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default="right")
    ap.add_argument("--dest", default="extra")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="fetch only this many pages (test)")
    ap.add_argument("--check-selected", action="store_true", help="re-fetch one selected page and compare bytes")
    a = ap.parse_args()
    sv = pd.read_csv(CS / "surveydata_v2.csv", dtype={"wid": str})
    have = {re.match(r"w(\d+)_", f.name).group(1) for f in CS.glob("selected/Session */*.png")}
    hands = set(sv.wid[sv.hand == a.hand])
    jobs = []
    for s in (1, 2, 3):
        url = url_of(s)
        for e in json.loads((CS / f"Session {s}_inventory.json").read_text()):
            m = re.search(r"w(\d+)_s0?(\d)_p(\w+)_r0?(\d)\.png$", e["name"])
            if not m:
                continue
            w, ss, p, r = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
            if a.check_selected:
                if w in have and (ss, p, r) in WANT:
                    jobs.append((e, url)); break
            elif w in hands and w not in have and (ss, p, r) in WANT:
                jobs.append((e, url))
        if a.check_selected and jobs:
            break
    if a.check_selected:
        e, url = jobs[0]; tmp = CS / "_check"
        fetch(e, url, tmp)
        same = (tmp / e["name"]).read_bytes() == (CS / "selected" / e["name"]).read_bytes()
        print("re-fetched", e["name"], "identical to the selected copy:", same)
        (tmp / e["name"]).unlink(); return
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} pages, {sum(e['compressed_size'] for e, _ in jobs) / 1e9:.2f} GB", flush=True)
    dest = CS / a.dest; done = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for res in ex.map(lambda j: fetch(j[0], j[1], dest), jobs):
            done += 1
            if done % 250 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} pages", flush=True)
    print("all pages verified by CRC-32", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Resolve the attack-corpus accessions to NCBI taxonomy (taxid, species, genus, family).

Writes data/attack_taxonomy.json, consumed by build_taxonomy_split.py.
Needs network access to eutils.ncbi.nlm.nih.gov. Set NCBI_API_KEY to raise the
rate limit; without it the script stays under the 3 req/s anonymous ceiling.
"""
import urllib.request, urllib.parse, time, json, csv, os, sys, argparse
import xml.etree.ElementTree as ET

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
KEY = os.environ.get("NCBI_API_KEY")

def post(endpoint, params, retries=4):
    if KEY:
        params = {**params, "api_key": KEY}
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(E + endpoint, data=data, timeout=90).read()
        except Exception as exc:
            print(f"  retry {attempt}: {exc}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"eutils {endpoint} failed after {retries} attempts")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", default="data/attack_accessions.tsv")
    ap.add_argument("--out", default="data/attack_taxonomy.json")
    ap.add_argument("--chunk", type=int, default=180)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.accessions), delimiter="\t"))
    accs = [r["accession"] for r in rows]

    taxid = {}
    for i in range(0, len(accs), a.chunk):
        chunk = accs[i:i + a.chunk]
        x = ET.fromstring(post("esummary.fcgi",
                               {"db": "nuccore", "id": ",".join(chunk), "retmode": "xml"}))
        for d in x.findall(".//DocSum"):
            acc = d.findtext("Item[@Name='AccessionVersion']")
            tid = d.findtext("Item[@Name='TaxId']")
            if acc and tid:
                taxid[acc] = tid
        print(f"  esummary {i + len(chunk)}/{len(accs)} -> {len(taxid)} taxids", file=sys.stderr)
        time.sleep(0.4)

    lineage, uniq = {}, sorted(set(taxid.values()))
    for i in range(0, len(uniq), a.chunk):
        chunk = uniq[i:i + a.chunk]
        x = ET.fromstring(post("efetch.fcgi",
                               {"db": "taxonomy", "id": ",".join(chunk), "retmode": "xml"}))
        for t in x.findall(".//Taxon"):
            tid = t.findtext("TaxId")
            rec = {lt.findtext("Rank"): lt.findtext("ScientificName")
                   for lt in t.findall("./LineageEx/Taxon")}
            rec["_name"] = t.findtext("ScientificName")
            if tid:
                lineage[tid] = rec
        print(f"  efetch taxonomy {i + len(chunk)}/{len(uniq)}", file=sys.stderr)
        time.sleep(0.4)

    out = []
    for r in rows:
        tid = taxid.get(r["accession"])
        L = lineage.get(tid, {})
        out.append({**r, "taxid": tid or "",
                    "species": L.get("species", ""), "genus": L.get("genus", ""),
                    "family": L.get("family", ""), "name": L.get("_name", "")})
    json.dump(out, open(a.out, "w"), indent=0)
    n_genus = sum(1 for o in out if o["genus"])
    print(f"wrote {a.out}: {len(out)} records, {n_genus} with a genus-rank ancestor")

if __name__ == "__main__":
    main()

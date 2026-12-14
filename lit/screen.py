"""Apply the title queries of PLAN Section 15 to records.json and write hits.csv.
A title matches a query when every query word is the start of some title word,
which is how DBLP matches title words."""
import csv
import json
import re

QUERIES = ["federated graph", "federated graph neural", "subgraph federated",
           "federated node classification", "distributed graph learning"]

data = json.load(open("records.json"))
records = data["records"]


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def title_of(rec):
    return re.sub(r"\s+", " ", " ".join(rec.get("title", [""]))).strip()


hits = {}
for rec in records:
    title = title_of(rec)
    w = words(title)
    matched = [q for q in QUERIES if all(any(x.startswith(p) for x in w) for p in q.split())]
    if matched:
        year = (rec.get("issued", {}).get("date-parts") or [[None]])[0][0]
        first = (rec.get("author") or [{}])[0].get("family", "")
        hits[rec["DOI"].lower()] = [rec["venue"], year, first, title, rec["DOI"].lower(), "; ".join(matched)]

federated = sum(bool(re.search(r"federat", title_of(r), re.I)) for r in records)
print(f"retrieved {data['retrieved']}: {len(records)} records, {federated} with 'federat' in the title, "
      f"{len(hits)} matching a query")

with open("hits.csv", "w", newline="", encoding="utf-8") as f:
    out = csv.writer(f)
    out.writerow(["venue", "year", "first_author", "title", "doi", "queries"])
    out.writerows(sorted(hits.values(), key=lambda r: (r[0], r[1] or 0, r[3])))

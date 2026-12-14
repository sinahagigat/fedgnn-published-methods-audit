"""Fetch every Crossref record of TKDE, TKDD and KAIS (2022-2026) and of the ICDM and
ICDMW proceedings (2022-2026), and save them to records.json for screen.py."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

JOURNALS = {"TKDE": "1041-4347", "TKDD": "1556-4681", "KAIS": "0219-1377"}
FIELDS = "DOI,title,container-title,issued,type,author"


def get(params):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "e4-lit-search/1.0"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["message"]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("Crossref kept answering 429")


def fetch_all(filt):
    items, cursor = [], "*"
    while True:
        msg = get({"filter": filt, "rows": "1000", "cursor": cursor, "select": FIELDS})
        items += msg["items"]
        if len(msg["items"]) < 1000:
            return items
        cursor = msg["next-cursor"]
        time.sleep(2)


records = []
for venue, issn in JOURNALS.items():
    items = fetch_all(f"issn:{issn},from-pub-date:2022-01-01,until-pub-date:2026-12-31")
    records += [dict(i, venue=venue) for i in items]
    print(venue, len(items))
    time.sleep(3)

for year in range(2022, 2027):
    for venue, name in [("ICDM", "Data Mining (ICDM)"), ("ICDMW", "Data Mining Workshops (ICDMW)")]:
        title = f"{year} IEEE International Conference on {name}"
        items = fetch_all(f"container-title:{title}")
        records += [dict(i, venue=venue) for i in items]
        print(title, len(items))
        time.sleep(3)

json.dump({"retrieved": time.strftime("%Y-%m-%d"), "records": records}, open("records.json", "w"))

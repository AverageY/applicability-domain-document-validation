#!/usr/bin/env python3
"""Check every entry in the paper's reference list against public records.

For each DOI: does it resolve (doi.org handle service), and do the title, authors,
year, volume and first page in our entry match the Crossref or DataCite record?
Entries without a DOI are checked against their arXiv abstract page, or against
the publisher's own metadata file (NeurIPS) or BibTeX file (JMLR).
It sends only the cited works' public identifiers. Needs the network. Changes nothing.

Usage: python scripts/check_references.py [paper.md] [report.json]
"""
import html, json, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request

ARXIV = {8: "2512.20924", 9: "1906.02530", 10: "2302.03679"}
NEURIPS = {35: "https://papers.nips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Metadata.json"}
JMLR = {36: "https://jmlr.org/papers/v12/pedregosa11a.bib"}


def get(url, as_json=True):
    req = urllib.request.Request(url, headers={"User-Agent": "reference-checker/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode("utf-8", "replace")
    return json.loads(body) if as_json else body


def norm(s):
    s = re.sub(r"<[^>]+>", " ", html.unescape(s or ""))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s.lower() if c.isalnum() and ord(c) < 128)


def neurips_record(url):
    m = get(url)
    names = [a["family_name"] for a in m["authors"]]
    return {"source": "NeurIPS metadata", "title": m["title"], "first": names[0], "authors": names,
            "year": "", "volume": None, "page": str(m["page_first"])}


def jmlr_record(url):
    bib = get(url, as_json=False)
    field = lambda k: re.search(rf"^\s*{k}\s*=\s*\{{(.*)\}},?\s*$", bib, re.M).group(1)
    plain = lambda s: re.sub(r"\\.|[{}\"']", "", s)
    names = [plain(a).split()[-1] for a in field("author").split(" and ")]
    return {"source": "JMLR BibTeX", "title": field("title"), "first": names[0], "authors": names,
            "year": field("year"), "volume": field("volume"), "page": field("pages").split("-")[0]}


def record(doi):
    try:
        m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
        a = m.get("author") or [{}]
        return {"source": "Crossref", "title": (m.get("title") or [""])[0],
                "first": a[0].get("family") or a[0].get("name") or "",
                "authors": [x.get("family") or x.get("name") or "" for x in a],
                "year": str((m.get("issued", {}).get("date-parts") or [[""]])[0][0]),
                "volume": m.get("volume"), "page": (m.get("page") or m.get("article-number") or "").split("-")[0]}
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    m = get("https://api.datacite.org/dois/" + urllib.parse.quote(doi))["data"]["attributes"]
    return {"source": "DataCite", "title": m["titles"][0]["title"],
            "first": m["creators"][0]["name"].split(",")[0],
            "authors": [c["name"].split(",")[0] for c in m["creators"]], "year": str(m.get("publicationYear")),
            "volume": None, "page": ""}


def main():
    paper = sys.argv[1] if len(sys.argv) > 1 else "_local/manuscript_src/manuscript_v6.md"
    text = open(paper, encoding="utf-8").read().split("\n## References")[1]
    refs = {int(n): e.strip() for n, e in re.findall(r"^(\d+)\. (.+)$", text, re.M)}
    out, problems = {}, 0
    for n, entry in sorted(refs.items()):
        found = re.search(r"\b(10\.\d{4,9}/\S+)", entry)
        r = {"issues": []}
        try:
            if found:
                doi = found.group(1)
                doi = re.sub(r"[.,;]+$", "", doi)
                h = get("https://doi.org/api/handles/" + urllib.parse.quote(doi))
                urls = [v["data"]["value"] for v in h.get("values", []) if v.get("type") == "URL"]
                r.update(id=doi, resolves=h.get("responseCode") == 1 and bool(urls), target=urls[:1])
                if not r["resolves"]:
                    r["issues"].append("DOI does not resolve")
                m = record(doi)
            elif n in NEURIPS or n in JMLR:
                url = NEURIPS.get(n) or JMLR[n]
                m = neurips_record(url) if n in NEURIPS else jmlr_record(url)
                r.update(id=url, resolves=True)
            else:
                aid = ARXIV[n]
                page = get("https://arxiv.org/abs/" + aid, as_json=False)
                meta = lambda k: [html.unescape(x) for x in re.findall(rf'<meta name="{k}" content="(.*?)"\s*/?>', page, re.S)]
                r.update(id="arXiv:" + aid, resolves=True)
                m = {"source": "arXiv", "title": meta("citation_title")[0],
                     "first": meta("citation_author")[0].split(",")[0],
                     "authors": [a.split(",")[0] for a in meta("citation_author")], "year": meta("citation_date")[0][:4],
                     "volume": None, "page": ""}
            r["record"] = m
            e = norm(entry)
            if norm(m["title"]) not in e:
                r["issues"].append("title differs: " + " ".join(re.sub(r"<[^>]+>", " ", m["title"]).split()))
            if norm(m["first"]) and not e.startswith(norm(m["first"])):
                r["issues"].append("first author differs: " + m["first"])
            missing = [a for a in m.get("authors", []) if norm(a) and norm(a) not in e]
            if missing:
                r["issues"].append("authors in the record but not in our entry: " + ", ".join(missing))
            ours = len(re.findall(r"(?:^|; )[^;,]+, (?:[A-ZÀ-ÖØ-Þ]|C\.-)", entry))
            r["author_count"] = {"record": len(m.get("authors", [])), "ours": ours}
            if m.get("authors") and ours and ours != len(m["authors"]):
                r["issues"].append(f"author count: record {len(m['authors'])}, our entry {ours}")
            if m["year"] and f"**{m['year']}**" not in entry:
                r["issues"].append("record year is " + m["year"])
            if m["volume"] and not re.search(rf"\*{re.escape(str(m['volume']))}\*", entry):
                r["issues"].append("record volume is " + str(m["volume"]))
            if m["page"] and m["page"] not in entry:
                r["issues"].append("record first page or article number is " + m["page"])
        except Exception as exc:  # report and carry on
            r["issues"].append(f"could not check: {type(exc).__name__} {str(exc)[:90]}")
        problems += bool(r["issues"])
        out[n] = r
        print(f"[{n}] {'OK  ' if not r['issues'] else 'LOOK'} {r.get('id','?')} "
              f"resolves={r.get('resolves','?')} {r.get('record',{}).get('source','')}", flush=True)
        for i in r["issues"]:
            print("       - " + i, flush=True)
        time.sleep(0.5)
    print(f"\n{len(refs)} references, {len(refs) - problems} match, {problems} to look at")
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

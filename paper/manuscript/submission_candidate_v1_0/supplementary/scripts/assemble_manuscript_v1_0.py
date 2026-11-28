#!/usr/bin/env python
"""Assemble manuscript_v1_0.md from the template, generated tables and bibliography; write references_v1_0.bib.

- {{TABLE:file|caption}} -> caption paragraph + the generated table (tables/<file>), verbatim.
- {{REFERENCES}} -> author-year reference list rendered from the cited BibTeX entries.
- references_v1_0.bib = exactly the cited entries (raw BibTeX text preserved) from references_v0_5.bib + new_references_v1_0.bib.
- Fails if any in-text citation lacks an entry, or if any selected entry is uncited.
"""
import re
import sys
from pathlib import Path

PKG = Path("paper/manuscript/submission_candidate_v1_0")
TPL = (PKG / "supplementary/manuscript_v1_0_template.md").read_text(encoding="utf-8")
BIBS = [Path("paper/manuscript/references_v0_5.bib"), PKG / "supplementary/new_references_v1_0.bib"]


def strip_comments(t):
    return "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("%"))


def entries(text):
    out = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        i, d = m.end(), 1
        while d:
            d += {"{": 1, "}": -1}.get(text[i], 0); i += 1
        body = text[m.end():i - 1]
        f = {}
        for fm in re.finditer(r'(\w+)\s*=\s*', body):
            k, j = fm.group(1).lower(), fm.end()
            if body[j] == "{":
                d, s = 1, j + 1; j += 1
                while d:
                    d += {"{": 1, "}": -1}.get(body[j], 0); j += 1
                v = body[s:j - 1]
            elif body[j] == '"':
                s = j + 1; j += 1; d = 0
                while not (body[j] == '"' and d == 0):
                    d += {"{": 1, "}": -1}.get(body[j], 0); j += 1
                v = body[s:j]
            else:
                v = re.match(r"[^,\n]+", body[j:]).group(0)
            f.setdefault(k, v.strip())
        out.append({"type": m.group(1).lower(), "key": m.group(2), "f": f, "raw": text[m.start():i]})
    return out


ACC = {"'": dict(zip("aeiouAEIOU", "áéíóúÁÉÍÓÚ")), '"': dict(zip("aouAOU", "äöüÄÖÜ")), "~": {"n": "ñ", "N": "Ñ"}}


def delatex(s):
    s = re.sub(r"\{\\(['\"~])\{?([A-Za-z])\}?\}", lambda m: ACC[m.group(1)].get(m.group(2), m.group(2)), s)
    s = re.sub(r"\\(['\"~])\{?([A-Za-z])\}?", lambda m: ACC[m.group(1)].get(m.group(2), m.group(2)), s)
    s = s.replace("{\\texttwosuperior}", "²").replace("\\&", "&").replace("--", "–")
    return re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()


def names(a):
    res = []
    for n in re.split(r"\s+and\s+", delatex(a)):
        last, first = ([x.strip() for x in n.split(",", 1)] if "," in n else (n.split()[-1], " ".join(n.split()[:-1])))
        ini = " ".join("-".join(p[0] + "." for p in w.split("-")) for w in first.split())
        res.append((last, ini))
    return res


E = []
for b in BIBS:
    E += entries(strip_comments(b.read_text(encoding="utf-8")))
for e in E:
    e["ns"] = names(e["f"]["author"]); e["year"] = re.sub(r"\D", "", e["f"]["year"])
    e["title"] = delatex(e["f"]["title"])

body = TPL.split("## References")[0]
flat = re.sub(r"\s+", " ", body)
# In-text citations: "Surname et al., 2024a" / "Surname and Other, 2020" / "Surname, 1979" / "Surname et al. (2025b)"
cites = set(re.findall(r"([A-Z][\w\-áéíóúñäöü]+(?: [A-Z][\w\-áéíóúñ]+)?)(?: et al\.| and [A-Z][\w\-áéíóúñ]+(?: [A-Z][\w]+)?)?,? \(?((?:19|20)\d\d[ab]?)\)?", flat))
cites = {(a, y) for a, y in cites if a not in {"Table", "Figure", "Supplementary", "Holm-adjusted", "SD", "Gate"}}

# assign a/b suffixes among entries sharing first surname + year
groups = {}
for e in E:
    groups.setdefault((e["ns"][0][0], e["year"]), []).append(e)
for g in groups.values():
    g.sort(key=lambda e: e["title"].lower())
    for i, e in enumerate(g):
        e["cy"] = e["year"] + ("ab"[i] if len(g) > 1 else "")


def matches(c, e):
    a, y = c
    return e["cy"] == y and (a == e["ns"][0][0] or a.endswith(" " + e["ns"][0][0]) or a.split()[-1] == e["ns"][0][0].split()[-1])


selected = [e for e in E if any(matches(c, e) for c in cites)]
missing = sorted(c for c in cites if not any(matches(c, e) for e in E))
noise = {("Semantic", "2026"), ("TREC", "2024")}
missing = [c for c in missing if c not in noise]
if missing:
    sys.exit(f"in-text citations without a bibliography entry: {missing}")
selected.sort(key=lambda e: (e["ns"][0][0].lower(), e["cy"]))
# recompute suffixes among selected only
groups = {}
for e in selected:
    groups.setdefault((e["ns"][0][0], e["year"]), []).append(e)
for g in groups.values():
    g.sort(key=lambda e: e["title"].lower())
    for i, e in enumerate(g):
        e["cy"] = e["year"] + ("ab"[i] if len(g) > 1 else "")


def authors(ns):
    fmt = [f"{l}, {i}" for l, i in ns]
    if len(fmt) == 1: return fmt[0]
    if len(fmt) > 20: return ", ".join(fmt[:19]) + ", … " + fmt[-1]
    return ", ".join(fmt[:-1]) + ", and " + fmt[-1]


def render(e):
    f = {k: delatex(v) for k, v in e["f"].items()}
    t = e["title"]
    r = f"{authors(e['ns'])} ({e['cy']}). "
    r += f"*{t}*. " if e["type"] == "book" else t + ("" if t[-1] in "?.!" else ".") + " "
    if e["type"] == "article":
        r += f"*{f['journal']}*" + (f", *{f['volume']}*" if "volume" in f else "") + (f"({f['number']})" if "number" in f else "") + (f", {f['pages']}" if "pages" in f else "") + ". "
    elif e["type"] == "inproceedings":
        r += f"In *{f['booktitle']}*" + (f", pp. {f['pages']}" if "pages" in f else "") + ". " + (f"{f['publisher']}. " if "publisher" in f else "")
    elif e["type"] == "book":
        r += (f"{f['address']}: " if "address" in f else "") + f"{f.get('publisher', '')}. "
    if e["type"] == "misc" and "eprint" in f:
        r += f"*arXiv preprint* arXiv:{f['eprint']}. "
    elif "eprint" in f:
        r += f"arXiv:{f['eprint']}. "
    if "note" in f: r += f["note"].rstrip(".") + ". "
    if "doi" in f: r += f"https://doi.org/{f['doi']}"
    elif "url" in f and "eprint" not in f: r += f["url"]
    return r.strip()


refs = "\n\n".join(render(e) for e in selected)
md = TPL.replace("{{REFERENCES}}", refs)


def table(m):
    name, cap = m.group(1).split("|", 1)
    return cap.strip() + "\n\n" + (PKG / "tables" / name.strip()).read_text(encoding="utf-8").strip()


md = re.sub(r"\{\{TABLE:(.+?)\}\}", table, md, flags=re.S)
assert "{{" not in md
(PKG / "manuscript_v1_0.md").write_text(md, encoding="utf-8", newline="\n")
hdr = "% references_v1_0.bib: exactly the entries cited in manuscript_v1_0.md (raw text preserved from references_v0_5.bib and new_references_v1_0.bib).\n\n"
(PKG / "references_v1_0.bib").write_text(hdr + "\n\n".join(e["raw"].strip() for e in selected) + "\n", encoding="utf-8", newline="\n")
uncited_v05 = sorted(e["key"] for e in E if e not in selected)
print(f"citations found: {len(cites)}; references selected: {len(selected)}")
print("not carried over (uncited in v1.0):", uncited_v05)
print("suffixed:", [(e["ns"][0][0], e["cy"]) for e in selected if e["cy"][-1] in "ab"])

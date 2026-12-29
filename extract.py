"""Turns the project's benchmark.html into benchmark.json (FLEURS and Common Voice 17 WER per language and model)."""
import json, re, sys
from html.parser import HTMLParser
rows = []; cur = cell = None
class P(HTMLParser):
    def handle_starttag(s, tag, a):
        global cur, cell
        if tag == "tr": cur = []
        elif tag in ("td", "th") and cur is not None: cell = []
    def handle_endtag(s, tag):
        global cur, cell
        if tag in ("td", "th") and cell is not None: cur.append(" ".join(" ".join(cell).split())); cell = None
        elif tag == "tr" and cur is not None: rows.append(cur); cur = None
    def handle_data(s, d):
        if cell is not None: cell.append(d)
P().feed(open(sys.argv[1], encoding="utf8").read())
names = next(r for r in rows if "Whisper Large v3" in r)
assert len(names) == 25
meta = {r[0]: r[1:] for r in rows if len(r) == 26}
num = lambda c: float(m.group()) if (m := re.match(r"[\d.]+", c)) else None
langs = []
for r in rows:
    if len(r) == 27: langs.append({"name": r[0], "sets": {}})
    if len(r) in (26, 27) and langs and r[-26] not in ("Parameters", "Download Size", "Average") and not r[-26].startswith("Speed"):
        langs[-1]["sets"].setdefault(r[-26], [num(c) for c in r[-25:]])
json.dump({"models": names, "size": meta["Download Size"], "params": meta["Parameters"], "speedMac": meta["Speed (macOS)"], "langs": langs}, open(sys.argv[2], "w"), ensure_ascii=False, separators=(",", ":"))
print(len(langs), names); print([l["name"] for l in langs]); print({k for l in langs for k in l["sets"]})

"""Regenerate assets/data.js from the experiment's results/*.csv files.

    python tools/build_data.py --results ../results --out assets/data.js

Only the standard library is used, so it runs anywhere.
"""
import argparse
import csv
import json
from pathlib import Path

# Static facts taken from the README (language, script, category, domain).
LANGS = [
    ("as",   "Assamese",  "Bengali",      "I",  "mixed (Bible, agriculture, news)", True),
    ("njz",  "Nyishi",    "Latin",        "I",  "short everyday sentences + dictionary", False),
    ("lus",  "Mizo",      "Latin",        "I",  "Bible, stories, chat", True),
    ("kha",  "Khasi",     "Latin",        "I",  "Bible", False),
    ("mni",  "Manipuri",  "Bengali",      "I",  "government press releases", True),
    ("mtei", "Meitei",    "Meitei Mayek", "I",  "news, health", False),
    ("brx",  "Bodo",      "Devanagari",   "II", "history, sports, news", False),
    ("tgj",  "Tagin",     "Latin",        "II", "short phrases, culture", False),
    ("trp",  "Kokborok",  "Latin",        "II", "Bible", False),
    ("nag",  "Nagamese",  "Latin",        "II", "history, sports, news", False),
    ("mjw",  "Karbi",     "Latin",        "II", "news headlines", False),
]


def num(x):
    return None if x in ("", None) else float(x)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = Path(a.results)

    stats = {r[""]: r for r in read(res / "data_stats.csv")}
    tok = {r["lang"]: r for r in read(res / "tokenizer_stats.csv")}

    langs = []
    for code, name, script, cat, domain, known in LANGS:
        s = stats[code]
        t = tok.get(code, {})
        langs.append({
            "code": code, "name": name, "script": script, "category": cat, "domain": domain,
            "nllbKnows": known, "rawRows": int(s["raw_rows"]), "cleanPairs": int(s["script_ok"]),
            "train": int(s["train"]), "dev": int(s["dev"]), "test": int(s["test"]),
            "unkPct": num(t.get("xx_unk_pct")), "fertility": num(t.get("xx_fertility")),
        })

    metrics = []
    for r in read(res / "metrics.csv"):
        if r["system"] not in ("m1", "m2", "m3", "m4"):
            continue
        metrics.append({
            "system": r["system"], "lang": r["lang"], "dir": r["direction"], "n": int(r["n"]),
            "chrf": num(r["chrF++"]), "lo": num(r["chrF++_lo"]), "hi": num(r["chrF++_hi"]),
            "spbleu": num(r["spBLEU"]), "ter": num(r["TER"]), "comet": num(r["COMET"]),
        })

    sig = [{"a": r["a"], "b": r["b"], "lang": r["lang"], "dir": r["direction"],
            "delta": num(r["delta_chrF++"]), "lo": num(r["ci_lo"]), "hi": num(r["ci_hi"]),
            "p": num(r["p_value"])} for r in read(res / "significance.csv")]

    data = {"langs": langs, "metrics": metrics, "significance": sig}
    Path(a.out).write_text("window.NMT_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"wrote {a.out}: {len(langs)} languages, {len(metrics)} metric rows, {len(sig)} significance rows")


if __name__ == "__main__":
    main()

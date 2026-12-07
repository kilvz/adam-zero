"""Fetch a from-scratch-budget Bible corpus.

English: public-domain translations from eBible.org (KJV, ASV, WEB, WEBBE).
Indonesian: Terjemahan Baru (TB) JSON mirror.

TB is (c) Lembaga Alkitab Indonesia. Keep it local, never redistribute it and
never commit the raw text or memorizing weights to a public repo — the .gitignore
covers data/ and models/ for exactly this reason.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import tarfile
import urllib.request
import zipfile

ENGLISH = {
    "kjv": ("eng-kjv", "KJV"),
    "asv": ("eng-asv", "ASV"),
    "web": ("eng-web", "WEB"),
    "webbe": ("eng-webbe", "WEBBE"),
    "rv": ("eng-rv", "RV"),
}

BOOKS = {
    "GEN": "Genesis", "EXO": "Exodus", "LEV": "Leviticus", "NUM": "Numbers",
    "DEU": "Deuteronomy", "JOS": "Joshua", "JDG": "Judges", "RUT": "Ruth",
    "1SA": "1 Samuel", "2SA": "2 Samuel", "1KI": "1 Kings", "2KI": "2 Kings",
    "1CH": "1 Chronicles", "2CH": "2 Chronicles", "EZR": "Ezra", "NEH": "Nehemiah",
    "EST": "Esther", "JOB": "Job", "PSA": "Psalms", "PRO": "Proverbs",
    "ECC": "Ecclesiastes", "SNG": "Song of Solomon", "ISA": "Isaiah",
    "JER": "Jeremiah", "LAM": "Lamentations", "EZK": "Ezekiel", "DAN": "Daniel",
    "HOS": "Hosea", "JOL": "Joel", "AMO": "Amos", "OBA": "Obadiah",
    "JON": "Jonah", "MIC": "Micah", "NAM": "Nahum", "HAB": "Habakkuk",
    "ZEP": "Zephaniah", "HAG": "Haggai", "ZEC": "Zechariah", "MAL": "Malachi",
    "MAT": "Matthew", "MRK": "Mark", "LUK": "Luke", "JHN": "John", "ACT": "Acts",
    "ROM": "Romans", "1CO": "1 Corinthians", "2CO": "2 Corinthians",
    "GAL": "Galatians", "EPH": "Ephesians", "PHP": "Philippians",
    "COL": "Colossians", "1TH": "1 Thessalonians", "2TH": "2 Thessalonians",
    "1TI": "1 Timothy", "2TI": "2 Timothy", "TIT": "Titus", "PHM": "Philemon",
    "HEB": "Hebrews", "JAS": "James", "1PE": "1 Peter", "2PE": "2 Peter",
    "1JN": "1 John", "2JN": "2 John", "3JN": "3 John", "JUD": "Jude",
    "REV": "Revelation",
    # Apocrypha / deuterocanon (present in the eBible KJV readaloud edition)
    "TOB": "Tobit", "JDT": "Judith", "ESG": "Esther (Greek)",
    "WIS": "Wisdom of Solomon", "SIR": "Sirach", "BAR": "Baruch",
    "1MA": "1 Maccabees", "2MA": "2 Maccabees", "1ES": "1 Esdras",
    "2ES": "2 Esdras", "MAN": "Prayer of Manasseh",
    "BEL": "Bel and the Dragon", "SUS": "Susanna",
    "S3Y": "Song of the Three Young Men",
}

# Held-out books never seen in training: a real generalization check.
VAL_BOOKS_EN = {"HAB", "NAM", "ZEP", "HAG", "MAL", "OBA", "JON", "PHM",
                "2JN", "3JN", "JUD", "REV"}

TB_ORDER = [
    "kejadian", "keluaran", "imamat", "bilangan", "ulangan", "yosua",
    "hakim_hakim", "rut", "1_samuel", "2_samuel", "1_raja_raja", "2_raja_raja",
    "1_tawarikh", "2_tawarikh", "ezra", "nehemia", "ester", "ayub", "mazmur",
    "amsal", "pengkotbah", "kidung_agung", "yesaya", "yeremia", "ratapan",
    "yehezkiel", "daniel", "hosea", "yoel", "amos", "obaja", "yunus", "mikha",
    "nahum", "habakuk", "zefanya", "hagai", "zakaria", "maleakhi",
    "matius", "markus", "lukas", "yohanes", "kisah_para_rasul", "roma",
    "1_korintus", "2_korintus", "galatia", "efesus", "filipi", "kolose",
    "1_tesalonika", "2_tesalonika", "1_timotius", "2_timotius", "titus",
    "filemon", "ibrani", "yakobus", "1_petrus", "2_petrus", "1_yohanes",
    "2_yohanes", "3_yohanes", "yudas", "wahyu",
]
TB_VAL_BOOKS = {"habakuk", "nahum", "zefanya", "hagai", "maleakhi", "obaja",
                "filemon", "2_yohanes", "3_yohanes", "yudas", "wahyu"}

TB_LABELS = {
    "kejadian": "Kejadian", "keluaran": "Keluaran", "imamat": "Imamat",
    "bilangan": "Bilangan", "ulangan": "Ulangan", "yosua": "Yosua",
    "hakim_hakim": "Hakim-hakim", "rut": "Rut", "1_samuel": "1 Samuel",
    "2_samuel": "2 Samuel", "1_raja_raja": "1 Raja-raja",
    "2_raja_raja": "2 Raja-raja", "1_tawarikh": "1 Tawarikh",
    "2_tawarikh": "2 Tawarikh", "ezra": "Ezra", "nehemia": "Nehemia",
    "ester": "Ester", "ayub": "Ayub", "mazmur": "Mazmur", "amsal": "Amsal",
    "pengkotbah": "Pengkotbah", "kidung_agung": "Kidung Agung",
    "yesaya": "Yesaya", "yeremia": "Yeremia", "ratapan": "Ratapan",
    "yehezkiel": "Yehezkiel", "daniel": "Daniel", "hosea": "Hosea",
    "yoel": "Yoel", "amos": "Amos", "obaja": "Obaja", "yunus": "Yunus",
    "mikha": "Mikha", "nahum": "Nahum", "habakuk": "Habakuk",
    "zefanya": "Zefanya", "hagai": "Hagai", "zakaria": "Zakaria",
    "maleakhi": "Maleakhi", "matius": "Matius", "markus": "Markus",
    "lukas": "Lukas", "yohanes": "Yohanes", "kisah_para_rasul": "Kisah Para Rasul",
    "roma": "Roma", "1_korintus": "1 Korintus", "2_korintus": "2 Korintus",
    "galatia": "Galatia", "efesus": "Efesus", "filipi": "Filipi",
    "kolose": "Kolose", "1_tesalonika": "1 Tesalonika",
    "2_tesalonika": "2 Tesalonika", "1_timotius": "1 Timotius",
    "2_timotius": "2 Timotius", "titus": "Titus", "filemon": "Filemon",
    "ibrani": "Ibrani", "yakobus": "Yakobus", "1_petrus": "1 Petrus",
    "2_petrus": "2 Petrus", "1_yohanes": "1 Yohanes", "2_yohanes": "2 Yohanes",
    "3_yohanes": "3 Yohanes", "yudas": "Yudas", "wahyu": "Wahyu",
}


def _download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (adam-zero corpus fetcher)"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)
    return dst


def english_books(raw_dir: str, tid: str, label: str) -> dict[str, list[tuple[int, list[str]]]]:
    zip_path = _download(f"https://ebible.org/Scriptures/{tid}_readaloud.zip",
                         os.path.join(raw_dir, "zips", f"{tid}.zip"))
    out = os.path.join(raw_dir, "en", tid)
    if not os.path.isdir(out):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(out)

    books: dict[str, dict[int, list[str]]] = {}
    pattern = re.compile(r"_(\d{3})_([A-Z0-9]{3})_(\d{2,3})_read\.txt$")
    for name in sorted(os.listdir(out)):
        m = pattern.search(name)
        if not m:
            continue
        code, chapter = m.group(2), int(m.group(3))
        if code == "000":
            continue
        with open(os.path.join(out, name), encoding="utf-8-sig", errors="replace") as f:
            lines = [ln.strip() for ln in f.read().splitlines()]
        body = []
        for ln in lines:
            if not ln:
                continue
            if re.match(r"^Chapter \d+\.$", ln):
                continue
            if ln.startswith("¶"):
                ln = ln.lstrip("¶ ").strip()
                if not ln:
                    continue
            body.append(ln)
        if len(body) >= 1 and body[0].endswith(".") and (
                body[0].startswith("The ") or "Book" in body[0]):
            body = body[1:]  # drop the book-title line
        if not body:
            continue
        books.setdefault(code, {})[chapter] = body

    result = {}
    for code, chapters in books.items():
        result[code] = [(ch, chapters[ch]) for ch in sorted(chapters)]
    # Keep the label for the writer.
    result["__label__"] = label  # type: ignore[assignment]
    return result


def write_english(raw_dir: str, out_train, out_val):
    stats = {}
    for tid, (efid, label) in ENGLISH.items():
        print(f"[{label}]")
        try:
            books = english_books(raw_dir, efid, label)
        except Exception as e:
            print(f"  skipped: {e}")
            continue
        count = 0
        for code, chapters in books.items():
            if code == "__label__":
                continue
            target = out_val if code in VAL_BOOKS_EN else out_train
            target.write(f"\n### {BOOKS.get(code, code)} ({label})\n")
            for ch, lines in chapters:
                target.write(f"\n**{BOOKS.get(code, code)} {ch} ({label})**\n")
                target.write("\n".join(lines) + "\n")
                count += len(lines)
        stats[label] = count
        print(f"  {count:,} verses")
    return stats


def fetch_tb(raw_dir: str) -> str:
    tar_path = _download(
        "https://codeload.github.com/tobiasagyasta/alkitab-api/tar.gz/refs/heads/main",
        os.path.join(raw_dir, "zips", "alkitab-api.tar.gz"))
    out = os.path.join(raw_dir, "tb")
    if os.path.isdir(out):
        return out
    os.makedirs(out, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            if "/lib/" not in member.name or not member.name.endswith(".json"):
                continue
            rel = member.name.split("/lib/", 1)[1]
            path = os.path.join(out, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(tar.extractfile(member).read())
    return out


def write_tb(raw_dir: str, out_train, out_val) -> int:
    print("[TB]")
    root = fetch_tb(raw_dir)
    count = 0
    for book in TB_ORDER:
        candidates = [os.path.join(root, "pl", f"{book}.json"),
                      os.path.join(root, "pb", f"{book}.json")]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            print(f"  missing {book}")
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        target = out_val if book in TB_VAL_BOOKS else out_train
        label = TB_LABELS.get(book, book.title())
        target.write(f"\n### {label} (TB)\n")
        for ch in sorted(data.get("chapters", {}), key=lambda x: int(x)):
            target.write(f"\n**{label} {ch} (TB)**\n")
            verses = data["chapters"][ch]
            if isinstance(verses, dict):
                verses = list(verses.values())
            verses = sorted(verses, key=lambda v: v.get("verse", 0))
            for v in verses:
                text = (v.get("text") or "").strip()
                if text:
                    target.write(text + "\n")
                    count += 1
    print(f"  {count:,} verses")
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/corpus")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--skip-english", action="store_true")
    p.add_argument("--skip-tb", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.raw, exist_ok=True)
    train_path = os.path.join(args.out, "train.txt")
    val_path = os.path.join(args.out, "val.txt")

    with open(train_path, "w", encoding="utf-8") as tr, open(val_path, "w", encoding="utf-8") as va:
        if not args.skip_english:
            write_english(args.raw, tr, va)
        if not args.skip_tb:
            write_tb(args.raw, tr, va)

    for name in (train_path, val_path):
        size = os.path.getsize(name)
        print(f"{name}: {size/1e6:.1f} MB")
        if size == 0:
            raise SystemExit(f"{name} is empty — nothing downloaded")


if __name__ == "__main__":
    main()

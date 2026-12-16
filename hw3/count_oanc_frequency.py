#!/usr/bin/env python3
"""Count OANC text files containing each exact normalized expression."""

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return WORD.findall(text)


def count_documents(archive, expressions):
    by_first_word = defaultdict(list)
    for item_id, expression in expressions.items():
        tokens = words(expression)
        if not tokens:
            raise ValueError(f"Expression is empty after normalization: {item_id}")
        by_first_word[tokens[0]].append((item_id, tokens))

    counts = Counter()
    documents = 0
    for member in archive.infolist():
        if not member.filename.startswith("OANC/data/") or not member.filename.lower().endswith(".txt"):
            continue
        tokens = words(archive.read(member).decode("utf-8-sig"))
        found = set()
        for index, token in enumerate(tokens):
            for item_id, phrase in by_first_word.get(token, ()):
                if item_id not in found and tokens[index : index + len(phrase)] == phrase:
                    found.add(item_id)
        counts.update(found)
        documents += 1
    if not documents:
        raise ValueError("No .txt documents found in the OANC archive.")
    return counts, documents


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--input", type=Path, default=folder / "real_expansion_wikipedia_counts.csv")
    parser.add_argument("--output", type=Path, default=folder / "real_expansion_oanc_counts.csv")
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    expressions = {row["item_id"]: row["text"] for row in rows}
    if not rows or len(expressions) != len(rows):
        raise ValueError("Expected nonempty data with unique item_id values.")

    with ZipFile(args.archive) as archive:
        counts, documents = count_documents(archive, expressions)

    fields = ["item_id", "text", "cohort", "wikipedia_search_totalhits", "oanc_document_count"]
    with args.output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {field: row[field] for field in fields[:-1]}
            writer.writerow({**values, "oanc_document_count": counts[row["item_id"]]})
    print(f"Counted {documents} OANC documents for {len(rows)} expressions.")


if __name__ == "__main__":
    main()

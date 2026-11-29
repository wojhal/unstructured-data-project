"""Unit tests for src/eda_full.py"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.eda_full import ALL_LABEL, UNKNOWN_YEAR, aggregate_counts, field_of, stream_records, write_counts


def _doc(created, categories, abstract="A long enough abstract about learning."):
    versions = [{"version": "v1", "created": created}] if created else []
    return {"id": "x", "categories": categories, "abstract": abstract, "versions": versions}


DOCS = [
    _doc("Mon, 2 Apr 2018 10:00:00 GMT", "cs.LG stat.ML"),
    _doc("Tue, 3 Apr 2018 10:00:00 GMT", "cs.CV cs.LG"),
    _doc("Fri, 1 Mar 2019 10:00:00 GMT", "cs.LG", abstract="  short "),
    _doc("Sat, 5 Jan 2008 10:00:00 GMT", "hep-th"),
    _doc(None, "cs.LG"),  # missing date
    _doc("Mon, 2 Apr 2018 10:00:00 GMT", "cs.LG cs.LG"),  # duplicated tag counts once
]


class TestEdaFull(unittest.TestCase):
    def setUp(self):
        self.counts = aggregate_counts(DOCS)

    def test_totals_per_year(self):
        self.assertEqual(self.counts[(2018, ALL_LABEL)][0], 3)
        self.assertEqual(self.counts[(2019, ALL_LABEL)][0], 1)
        self.assertEqual(self.counts[(2008, ALL_LABEL)][0], 1)
        self.assertEqual(self.counts[(UNKNOWN_YEAR, ALL_LABEL)][0], 1)

    def test_tagged_vs_primary(self):
        tagged, primary, _ = self.counts[(2018, "cs.LG")]
        self.assertEqual(tagged, 3)   # cs.LG anywhere in the tags (duplicate tag counted once)
        self.assertEqual(primary, 2)  # first tag in two papers
        tagged, primary, _ = self.counts[(2018, "cs.CV")]
        self.assertEqual((tagged, primary), (1, 1))
        tagged, primary, _ = self.counts[(2018, "stat.ML")]
        self.assertEqual((tagged, primary), (1, 0))

    def test_empty_abstract_counted(self):
        self.assertEqual(self.counts[(2019, "cs.LG")][2], 1)
        self.assertEqual(self.counts[(2019, ALL_LABEL)][2], 1)
        self.assertEqual(self.counts[(2018, ALL_LABEL)][2], 0)

    def test_field_of(self):
        self.assertEqual(field_of("cs.LG"), "cs")
        self.assertEqual(field_of("hep-th"), "hep-th")
        self.assertEqual(field_of("math.OC"), "math")

    def test_stream_and_write_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "snapshot.json"
            raw.write_text("\n".join(json.dumps(d) for d in DOCS) + "\n\n", encoding="utf-8")
            counts = aggregate_counts(stream_records(raw))
            out = write_counts(counts, Path(tmp) / "out" / "counts.csv")
            with out.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(
            list(rows[0].keys()),
            ["year", "category", "field", "n_tagged", "n_primary", "n_empty_abstract"],
        )
        row = next(r for r in rows if r["year"] == "2018" and r["category"] == "cs.LG")
        self.assertEqual((row["field"], row["n_tagged"], row["n_primary"]), ("cs", "3", "2"))
        all_row = next(r for r in rows if r["year"] == "2018" and r["category"] == ALL_LABEL)
        self.assertEqual(all_row["field"], ALL_LABEL)


if __name__ == "__main__":
    unittest.main()
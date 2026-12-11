import csv

from vib import claims
from vib.demo import run_demo


def _brief(text, **card):
    return {"source": {"url": "https://example.com/v"}, "provenance": {"sha256": "abc"},
            "cards": [{"speaker": "Speaker 1", "claims": [{"start": 65.4, "text": text}], **card}]}


def test_claim_rows_flag_why_and_start_unverified():
    rows = claims.claim_rows(_brief("We found 40 cracks on Monday.", name="Oren Kestle"))
    assert len(rows) == 1
    row = rows[0]
    assert row["claim_id"] == "C001" and row["time"] == "00:01:05" and row["seconds"] == 65.4
    assert row["speaker_name"] == "Oren Kestle" and row["status"] == "unverified"
    assert row["flagged_as"] == "figure; date or schedule; first-hand account"
    assert "official or primary source" in row["suggested_check"]
    assert row["source_url"] == "https://example.com/v" and row["source_sha256"] == "abc"


def test_unflagged_claim_still_gets_a_check():
    assert claims.classify("The bridge is closed.") == ("statement", "Find a second, independent source.")


def test_csv_neutralises_formula_quotes():
    text = claims.claims_csv(_brief('=HYPERLINK("http://x","click") we have 2'))
    row = next(csv.DictReader(text.splitlines()))
    assert row["quote"].startswith("'=HYPERLINK")
    assert list(row) == claims.HEADERS


def test_empty_brief_writes_headers_only():
    assert claims.claims_csv({"cards": []}).strip() == ",".join(claims.HEADERS)


def test_demo_writes_claims_csv(tmp_path):
    run_demo(tmp_path)
    with open(tmp_path / "claims.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(row["status"] == "unverified" for row in rows)
    assert {row["speaker_name"] for row in rows} <= {"Ilsa Vardane", "Oren Kestle"}
    assert any("forty extra buses" in row["quote"] and "figure" in row["flagged_as"] for row in rows)
    assert all(len(row["source_sha256"]) == 64 for row in rows)
    assert "exported to claims.csv" in (tmp_path / "brief.html").read_text(encoding="utf-8")

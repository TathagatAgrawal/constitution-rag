"""Golden tests on the built corpus database.

These run against data/build/corpus-<edition>.sqlite and are skipped when it has
not been built (``uv run constitution-rag ingest``). They pin the behaviour on the
provisions that were hardest to parse.
"""

from pathlib import Path

import pytest

from constitution_rag import store
from constitution_rag.cli import DEFAULT_DB

pytestmark = pytest.mark.skipif(not DEFAULT_DB.exists(), reason="corpus not built; run `constitution-rag ingest`")


@pytest.fixture(scope="module")
def db():
    """Open the built corpus database."""
    return store.connect(Path(DEFAULT_DB))


def row(db, pid):
    """Fetch one provision row by id."""
    r = db.execute("SELECT * FROM provisions WHERE id = ?", (pid,)).fetchone()
    assert r is not None, pid
    return r


def events_for(db, pid):
    """Return events linked to a provision or its descendants."""
    return db.execute(
        """SELECT DISTINCT e.* FROM events e JOIN provision_events pe ON pe.event_id = e.id
           WHERE pe.provision_id = ? OR pe.provision_id LIKE ?""",
        (pid, pid + ":%"),
    ).fetchall()


def test_edition_metadata(db):
    """The database records which edition and amendment it is current to."""
    meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
    assert meta["edition"] == "2026-09-10"
    assert meta["latest_amendment"] == "106"


def test_article_21a_inserted_by_86th(db):
    """Article 21A text and its insertion by the 86th Amendment w.e.f. 1 April 2010."""
    r = row(db, "art:21A")
    assert r["heading"] == "Right to education"
    assert "free and compulsory education to all children of the age of six to fourteen years" in r["text"]
    ev = events_for(db, "art:21A")
    assert any(e["amendment_no"] == 86 and e["action"] == "inserted" and e["wef"] == "2010-04-01" for e in ev)


def test_article_22_pending_44th_amendment(db):
    """Article 22(4) carries the 44th Amendment substitution that is not yet in force."""
    assert row(db, "art:22:cl:4")["has_pending"] == 1
    assert row(db, "art:22:cl:4:sub:a:prov:1")["display_ref"] == "proviso to Article 22(4)(a)"
    assert "three months" in row(db, "art:22:cl:4")["text"]


def test_omitted_articles(db):
    """Omitted Articles are kept, labelled, and carry the omitting Act."""
    assert row(db, "art:31")["status"] == "omitted"
    assert any(e["amendment_no"] == 44 for e in events_for(db, "art:31"))
    assert row(db, "art:238")["status"] == "omitted"  # whole Part VII omitted; stub from contents


def test_hyphenated_article_numbers(db):
    """Articles printed as 371-I and 243Z-I are stored under normalised ids."""
    assert "Goa" in row(db, "art:371I")["heading"]
    assert row(db, "art:243ZI")["kind"] == "article"


def test_106th_amendment_in_force(db):
    """The 106th Amendment's insertions are dated 16 April 2026, including repaired footnotes."""
    ev = events_for(db, "art:330A") + events_for(db, "art:239AA")
    assert ev and all(e["wef"] == "2026-04-16" for e in ev if e["amendment_no"] == 106)
    assert any(e["garbled"] for e in events_for(db, "art:239AA"))


def test_keralam_rename(db):
    """The Kerala (Alteration of Name) Act, 2026 change appears in the text and history."""
    count = db.execute(
        "SELECT count(*) FROM events WHERE instrument LIKE 'Kerala (Alteration of Name) Act, 2026%'"
    ).fetchone()[0]
    assert count >= 4
    assert db.execute("SELECT count(*) FROM provisions WHERE text LIKE '%Keralam%'").fetchone()[0] >= 1


def test_seventh_schedule_police(db):
    """Police is entry 2 of the State List."""
    r = row(db, "sch:7:list:II:entry:2")
    assert r["display_ref"] == "Seventh Schedule, List II, Entry 2"
    assert "Police" in r["text"]


def test_schedule_entry_counts(db):
    """Entry counts for list-like Schedules match the official text."""

    def count(parent):
        """Count entries directly under parent."""
        return db.execute(
            "SELECT count(*) FROM provisions WHERE parent_id = ? AND kind = 'entry'", (parent,)
        ).fetchone()[0]

    assert count("sch:8") == 22
    assert count("sch:11") == 29
    assert count("sch:12") == 18


def test_no_amendment_above_edition(db):
    """No footnote cites an amendment newer than the edition's stated latest (106th)."""
    assert db.execute("SELECT max(amendment_no) FROM events").fetchone()[0] == 106


def test_preamble_42nd_amendment(db):
    """The Preamble's 'SOCIALIST SECULAR' substitution by the 42nd Amendment is recorded."""
    assert "SOVEREIGN SOCIALIST SECULAR DEMOCRATIC REPUBLIC" in row(db, "preamble")["text"]
    assert any(e["amendment_no"] == 42 for e in events_for(db, "preamble"))

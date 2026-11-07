"""Unit tests for footnote interpretation."""

import pytest

from constitution_rag.ingest.footnotes import deinterleave_overlay, interpret, ordinal_to_int


@pytest.mark.parametrize(
    ("words", "number"),
    [
        ("First", 1),
        ("Forty-fourth", 44),
        ("Seventy-first", 71),
        ("One Hundred and Sixth", 106),
        ("One-hundred and Sixth", 106),
        ("Hundred and First", 101),
        ("One Hundredth", 100),
        ("Eighty-sixth", 86),
    ],
)
def test_ordinal_to_int(words, number):
    """Amendment ordinals in every spelling the edition uses convert to integers."""
    assert ordinal_to_int(words) == number


def test_ordinal_to_int_rejects_non_ordinals():
    """Text that is not an ordinal yields None rather than a wrong number."""
    assert ordinal_to_int("Seventh Schedule") is None


@pytest.mark.parametrize(
    ("garbled", "section"),
    [
        (
            "Ins. by the Constitution (One-hundred and Sixth Amendment) Act, 2023(,d as.t e2 y et (two .bee.f .n 1o6ti-f4ie-d2)0.2 6).",
            "2",
        ),
        (
            "Ins. by the Constitution (One Hundred and Sixth Amendment) Act, 202(3d,a tes .3y e t to be (nwo.teif.ife. d1)6. -4-2026).",
            "3",
        ),
    ],
)
def test_deinterleave_overlay_recovers_footnote(garbled, section):
    """Footnotes overprinted with "(date yet to be notified)" are recovered exactly."""
    fixed = deinterleave_overlay(garbled)
    assert fixed is not None
    assert fixed.endswith(f"Act, 2023, s. {section} (w.e.f. 16-4-2026).")


def test_interpret_substitution():
    """A standard substitution footnote yields action, Act, number, section and date."""
    ev = interpret(
        "40.1",
        "footnote",
        40,
        "Subs. by the Constitution (Forty-second Amendment) Act, 1976, s. 57, for certain words (w.e.f. 3-1-1977).",
        "",
    )
    assert ev.action == "substituted"
    assert ev.amendment_no == 42
    assert ev.section == "s. 57"
    assert ev.wef == "1977-01-03"
    assert ev.effect == "in_force"
    assert ev.replaced == "certain words"


def test_interpret_ibid_uses_previous_instrument():
    """An "ibid." resolves to the last instrument named in an earlier footnote."""
    prev = "Constitution (Seventh Amendment) Act, 1956"
    ev = interpret("1.2", "footnote", 1, "Subs. by s. 29 and Sch., ibid. (w.e.f. 1-11-1956).", prev)
    assert ev.instrument == prev
    assert ev.amendment_no == 7


def test_interpret_non_amendment_act():
    """Changes made by ordinary Acts (Articles 3 and 4 laws) are recorded too."""
    ev = interpret(
        "41.5",
        "footnote",
        41,
        "Subs. by the Kerala (Alteration of Name) Act, 2026 (18 of 2026), s. 4, for “Kerala” (w.e.f. 25-8-2026).",
        "",
    )
    assert ev.instrument == "Kerala (Alteration of Name) Act, 2026 (18 of 2026)"
    assert ev.instrument_kind == "act"
    assert ev.amendment_no is None
    assert ev.wef == "2026-08-25"


def test_interpret_first_action_wins():
    """'Subs. ... which was inserted by ...' is a substitution, not an insertion."""
    ev = interpret(
        "1.8",
        "footnote",
        1,
        "Subs. by the Mysore State (Alteration of Name) Act, 1973 (31 of 1973), s. 4, for “Mysore” (w.e.f. 1-11-1973), "
        "which was inserted by the Constitution (Seventh Amendment) Act, 1956, s. 8(1) (w.e.f. 1-11-1956).",
        "",
    )
    assert ev.action == "substituted"


def test_interpret_pending_change():
    """'shall stand substituted ... (date yet to be notified)' is a pending change not in force."""
    ev = interpret(
        "42.*",
        "note",
        42,
        "Cl. (4) shall stand substituted by the Constitution (Forty-fourth Amendment) Act, 1978, s. 3 "
        "(date yet to be notified) as—",
        "",
    )
    assert ev.action == "pending_substituted"
    assert ev.effect == "not_in_force"
    assert ev.amendment_no == 44

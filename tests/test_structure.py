"""Unit tests for the structure parser on synthetic lines."""

from constitution_rag.ingest.extract import Line, Page
from constitution_rag.ingest.structure import parse
from constitution_rag.refs import display_ref

MARGIN = 79.7


def line(text, x0=MARGIN, bold="", page=40, top=0.0):
    """Build a body Line; `bold` is the bold leading text of a heading line."""
    return Line(
        page=page, top=top, x0=x0, text=text, size=14.0, bold_chars=len(bold.replace(" ", "")), bold_prefix=bold
    )


def build(lines):
    """Parse lines placed on one page inside Part III."""
    body = [line("PART III", x0=277), line("FUNDAMENTAL RIGHTS", x0=225), *lines]
    page = Page(index=40, body_size=14.0, body=body)
    return parse([page], first_page=40)


def test_article_with_clauses_and_subclauses():
    """Headings split at the dash; clauses and sub-clauses nest under the Article."""
    nodes = build(
        [
            line(
                "19. Protection of certain rights.—(1) All citizens shall have the right—",
                117,
                "19. Protection of certain rights.—",
            ),
            line("(a) to freedom of speech and expression;", 136),
            line("(b) to assemble peaceably and without arms;", 136),
            line("(2) Nothing in sub-clause (a) of clause (1) shall affect", 117),
        ]
    )
    assert nodes["art:19"].heading == "Protection of certain rights"
    assert nodes["art:19:cl:1"].children == ["art:19:cl:1:sub:a", "art:19:cl:1:sub:b"]
    assert "art:19:cl:2" in nodes["art:19"].children
    assert display_ref("art:19:cl:1:sub:a", nodes) == "Article 19(1)(a)"


def test_wrapped_line_starting_with_parenthesis_is_not_a_new_subclause():
    """'... under sub-clause / (a) of clause (7)' continues the previous text."""
    nodes = build(
        [
            line(
                "22. Protection against arrest.—(1) Text that refers to sub-clause",
                117,
                "22. Protection against arrest.—",
            ),
            line("(a) of clause (7) and continues here.", MARGIN),
        ]
    )
    assert "art:22:cl:1:sub:a" not in nodes
    assert "(a) of clause (7)" in nodes["art:22:cl:1"].text


def test_proviso_attaches_by_indentation():
    """A proviso indented like sub-clause (a) qualifies (a); (b) is then (a)'s sibling."""
    nodes = build(
        [
            line("22. Protection.—(4) No law shall authorise detention unless—", 117, "22. Protection.—"),
            line("(a) an Advisory Board has reported:", 136),
            line("Provided that nothing in this sub-clause shall authorise; or", 136),
            line("(b) such person is detained under clause (7).", 136),
        ]
    )
    assert nodes["art:22:cl:4:sub:a"].children == ["art:22:cl:4:sub:a:prov:1"]
    assert nodes["art:22:cl:4:sub:b"].parent_id == "art:22:cl:4"
    assert display_ref("art:22:cl:4:sub:a:prov:1", nodes) == "proviso to Article 22(4)(a)"


def test_roman_items_versus_letters():
    """'(i)' after '(h)' is a letter; '(i)' starting a list is a roman item."""
    letters = [line(f"({c}) item {c};", 136) for c in "abcdefgh"]
    nodes = build(
        [
            line("15. Prohibition.—(1) The State may make law on—", 117, "15. Prohibition.—"),
            *letters,
            line("(i) the ninth thing;", 136),
            line("(2) Nothing shall prevent—", 117),
            line("(i) the first item;", 136),
            line("(ii) the second item.", 136),
        ]
    )
    assert "art:15:cl:1:sub:i" in nodes
    assert nodes["art:15:cl:2:item:ii"].kind == "item"


def test_clause_and_subclause_on_one_line_are_split():
    """'(2)(a) There shall be ...' opens clause (2) and sub-clause (a)."""
    nodes = build(
        [
            line("239AA. Special provisions.—(1) First clause.", 117, "239AA. Special provisions.—"),
            line("(2)(a) There shall be a Legislative Assembly.", 117),
            line("(b) The total number of seats shall be regulated.", 136),
        ]
    )
    assert nodes["art:239AA:cl:2:sub:a"].text.startswith("(a) There shall be")
    assert "art:239AA:cl:2:sub:b" in nodes


def test_omitted_article_and_hyphenated_number():
    """'371-I.' normalises to 371I; an inline 'Omitted by' heading marks the Article omitted."""
    nodes = build(
        [
            line("31. [Compulsory acquisition of property.].—Omitted by the Constitution", 117, "31."),
            line("(Forty-fourth Amendment) Act, 1978, s. 6 (w.e.f. 20-6-1979).", MARGIN),
            line(
                "371-I. Special provision with respect to the State of Goa.—Notwithstanding",
                117,
                "371-I. Special provision with respect to the State of Goa.—",
            ),
        ]
    )
    assert nodes["art:31"].status == "omitted"
    assert nodes["art:31"].heading == "[Compulsory acquisition of property"
    assert "art:371I" in nodes


def test_markers_are_globalised():
    """Page-local {^2} markers become edition-global {^page.2} ids."""
    nodes = build([line("{^2}[21A. Right to education.—The State shall provide.]", 117, "21A. Right to education.—")])
    assert nodes["art:21A"].markers() == ["40.2"]

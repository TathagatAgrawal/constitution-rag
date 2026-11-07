"""Command-line interface: build the corpus and browse provisions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from constitution_rag import store
from constitution_rag.ingest.sources import PRIMARY

DEFAULT_DB = Path("data/build") / f"corpus-{PRIMARY.edition_date}.sqlite"


def cmd_ingest(args: argparse.Namespace) -> int:
    """Build the corpus database from the pinned official PDF."""
    from constitution_rag.ingest.build import build

    report = build(pdf=Path(args.pdf) if args.pdf else None, out_dir=Path(args.out))
    print(f"Database: {report['database']}")
    print(f"Provisions: {sum(report['counts'].values())}  ({report['counts'].get('article', 0)} Articles)")
    print(f"Validation: {'PASS' if report['passed'] else 'FAIL'}")
    for name, items in report["checks"].items():
        if items:
            print(f"  {name}: {len(items)} {items[:8]}")
    return 0 if report["passed"] else 1


def cmd_show(args: argparse.Namespace) -> int:
    """Print a provision with its subtree text, status and amendment history."""
    con = store.connect(Path(args.db))
    row = con.execute("SELECT * FROM provisions WHERE id = ?", (args.id,)).fetchone()
    if row is None:
        print(f"No provision with id {args.id!r}", file=sys.stderr)
        return 1
    print(f"{row['display_ref']} — {row['heading']}".rstrip(" —"))
    print(f"  {row['breadcrumb']}")
    status = row["status"] + (" (has an enacted change not yet in force)" if row["has_pending"] else "")
    print(f"  Status: {status}   Pages: {row['page_start']}-{row['page_end']}")
    print()
    print(row["full_text"])
    events = con.execute(
        """SELECT DISTINCT e.* FROM events e JOIN provision_events pe ON pe.event_id = e.id
           JOIN provisions p ON p.id = pe.provision_id
           WHERE p.id = ? OR p.id LIKE ? ORDER BY e.page, e.id""",
        (args.id, args.id + ":%"),
    ).fetchall()
    if events:
        print("\nAmendment history:")
        for e in events:
            when = e["wef"] or e["effect"]
            print(f"  - [{e['action']}] {e['instrument'] or '—'} {e['section']} ({when})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``constitution-rag`` command."""
    parser = argparse.ArgumentParser(prog="constitution-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="build the corpus database from the official PDF")
    ing.add_argument("--pdf", help="path to an already-downloaded PDF (default: fetch and verify)")
    ing.add_argument("--out", default="data/build", help="output directory")
    ing.set_defaults(func=cmd_ingest)
    show = sub.add_parser("show", help="show a provision by id, e.g. art:21A or sch:7:list:II:entry:2")
    show.add_argument("id")
    show.add_argument("--db", default=str(DEFAULT_DB))
    show.set_defaults(func=cmd_show)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

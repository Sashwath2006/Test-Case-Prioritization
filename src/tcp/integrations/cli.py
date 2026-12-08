"""Command line: `tcp rank --build <id>` prints a job's ranked tests with one reason each (Phase 4)."""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(prog="tcp")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank", help="rank tests for a job (not implemented yet)")
    r.add_argument("--build", required=True)
    args = p.parse_args()
    raise SystemExit(f"'{args.cmd}' is planned for Phase 4 (docs/PLAN.md)")


if __name__ == "__main__":
    main()

"""CLI entry point.

    python main.py analyze             dataset information, cleaning and split summary
    python main.py analyze --figures   same, and regenerate the EDA figures

Other commands (train, tune, evaluate, cluster, predict) are added by their task owners
as new sub-commands below.
"""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="CSE382 City Hotel (H2) ML project")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="show dataset information and analysis results")
    analyze.add_argument("--figures", action="store_true", help="also regenerate the EDA figures")

    args = parser.parse_args()

    if args.command == "analyze":
        from src.data.analyze import run
        run(make_figures=args.figures)


if __name__ == "__main__":
    main()

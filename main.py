"""Run the whole pipeline with one command:  python main.py"""
import argparse
import sys

from src.load import write_monthly_report
from src.pipeline import run
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description="Banking transaction monitoring pipeline")
    parser.add_argument("--force", action="store_true", help="reprocess every day")
    parser.add_argument("--monthly-report", metavar="YYYY-MM", help="also write a monthly report")
    args = parser.parse_args()
    config = load_config()
    try:
        run(config, force=args.force)
        if args.monthly_report:
            print("Monthly report:", write_monthly_report(config["paths"]["reports"], args.monthly_report))
    except Exception as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

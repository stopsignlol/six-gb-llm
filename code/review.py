"""Command-line entry point for the TRACE_OPT benchmark review tools."""
import argparse
from bench_review import register

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    register(parser.add_subparsers(dest='cmd', required=True))
    args = parser.parse_args()
    raise SystemExit(args.fn(args))

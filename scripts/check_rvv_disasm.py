#!/usr/bin/env python3

import argparse
import re
from pathlib import Path


REQUIRED_PATTERNS = {
    "vsetvli": re.compile(r"\bvsetvli\b"),
    "vector_load_store": re.compile(r"\bv(?:le|se)\d"),
    "vector_arith": re.compile(r"\bv(?:f?macc|f?mul|f?add|f?sub|fmv)\b"),
    "vector_reduce": re.compile(r"\bvfred|\bvred"),
}


def main():
    parser = argparse.ArgumentParser(description="Check RVV hotspot evidence in a disassembly file.")
    parser.add_argument("--input", required=True, help="Path to disassembly text")
    parser.add_argument(
        "--symbol",
        action="append",
        default=[],
        help="Hotspot symbol name. If omitted, the whole file is checked.",
    )
    args = parser.parse_args()

    text = Path(args.input).read_text()
    sections = [text]
    if args.symbol:
        sections = []
        for symbol in args.symbol:
            match = re.search(rf"^[0-9a-f]+ <{re.escape(symbol)}>:\n(?P<body>.*?)(?=^[0-9a-f]+ <|\Z)", text, re.M | re.S)
            if match:
                sections.append(match.group("body"))
        if not sections:
            raise SystemExit(f"No requested hotspot symbols found in {args.input}: {args.symbol}")

    combined = "\n".join(sections)
    missing = [name for name, pattern in REQUIRED_PATTERNS.items() if not pattern.search(combined)]
    if missing:
        raise SystemExit(f"Missing RVV evidence in {args.input}: {', '.join(missing)}")

    print("RVV disassembly checks passed")


if __name__ == "__main__":
    main()

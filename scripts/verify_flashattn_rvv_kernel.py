#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path


SYMBOL_NAME = "_fwd_kernel"
SETUP_RE = re.compile(r"\bvset(?:i)?vli\b")
LOAD_STORE_RE = re.compile(r"\b(?:vle\d+\.v|vse\d+\.v|vl\d+r\.v|vs\d+r\.v)\b")
ARITH_RE = re.compile(
    r"\b(?:vfadd|vfsub|vfmul|vfdiv|vfmax|vfmin|vfmacc|vfnmacc|vfwmacc|vfwadd|vfwsub)\.[a-z0-9]+\b"
)
EXPLICIT_REDUCTION_RE = re.compile(r"\b(?:vfred\w+|vfwred\w+)\b")
SLIDE_REDUCTION_RE = re.compile(r"\b(?:vslidedown\.vi|vslideup\.vi)\b")
REDUCTION_SUPPORT_RE = re.compile(
    r"\b(?:"
    r"vfadd|vfsub|vfmax|vfmin|vfmul|"
    r"vmf(?:le|ge|lt|gt|eq|ne)\.vv|"
    r"vmerge\.vvm|vmerge\.vim"
    r")\b"
)
SCALAR_HELPER_RE = re.compile(
    r"\b(?:"
    r"call\s+(?:expf|__extendhfsf2|__truncsfhf2)|"
    r"vfslide1down\.vf|"
    r"f(?:add|sub|mul|div)\.s|"
    r"vfmv\.f\.s|vfmv\.s\.f|vfmv\.v\.f"
    r")\b"
)
SLIDE_CLUSTER_GAP = 6
SLIDE_CLUSTER_MIN_MATCHES = 3
REDUCTION_CONTEXT_RADIUS = 48


def resolve_artifact_dir(path_str: str) -> Path:
    path = Path(path_str).resolve()
    if path.is_file():
        return path.parent
    if not path.is_dir():
        raise SystemExit(f"missing artifact path: {path}")
    if (path / "kernel.s").is_file():
        return path
    candidates = sorted(
        child for child in path.iterdir() if child.is_dir() and (child / "kernel.s").is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(f"no leaf artifact directory with kernel.s found under {path}")
    raise SystemExit(
        f"ambiguous artifact root {path}; pass a leaf directory or a case directory with exactly one hash child"
    )


def find_symbol_bounds(lines: list[str], symbol: str) -> tuple[int, int]:
    start = None
    end = None
    start_marker = f"{symbol}:"
    end_re = re.compile(rf"^\s*\.size\s+{re.escape(symbol)},")
    for idx, line in enumerate(lines):
        if start is None and line.startswith(start_marker):
            start = idx
            continue
        if start is not None and end_re.search(line):
            end = idx
            break
    if start is None or end is None or end <= start:
        raise RuntimeError(f"could not find symbol bounds for {symbol} in kernel.s")
    return start, end


def collect_matches(lines: list[str], pattern: re.Pattern[str], start_line: int = 1) -> list[dict]:
    matches = []
    for idx, line in enumerate(lines, start_line):
        if pattern.search(line):
            matches.append({"line": idx, "text": line.strip()})
    return matches


def line_window(lines: list[str], center_start: int, center_end: int, radius: int) -> tuple[int, int, list[str]]:
    start = max(0, center_start - radius)
    end = min(len(lines), center_end + radius + 1)
    return start, end, lines[start:end]


def cluster_slide_matches(slide_matches: list[dict]) -> list[list[dict]]:
    if not slide_matches:
        return []
    clusters = [[slide_matches[0]]]
    for match in slide_matches[1:]:
        if match["line"] - clusters[-1][-1]["line"] <= SLIDE_CLUSTER_GAP:
            clusters[-1].append(match)
        else:
            clusters.append([match])
    return [cluster for cluster in clusters if len(cluster) >= SLIDE_CLUSTER_MIN_MATCHES]


def classify_reduction_matches(lines: list[str]) -> tuple[list[dict], list[dict]]:
    explicit = collect_matches(lines, EXPLICIT_REDUCTION_RE)
    accepted = [{"kind": "explicit", **match} for match in explicit]
    rejected = []

    slide_matches = collect_matches(lines, SLIDE_REDUCTION_RE)
    for cluster in cluster_slide_matches(slide_matches):
        cluster_start = cluster[0]["line"] - 1
        cluster_end = cluster[-1]["line"] - 1
        window_start, window_end, window_lines = line_window(
            lines, cluster_start, cluster_end, REDUCTION_CONTEXT_RADIUS
        )
        support_hits = collect_matches(window_lines, REDUCTION_SUPPORT_RE, window_start + 1)
        helper_hits = collect_matches(window_lines, SCALAR_HELPER_RE, window_start + 1)
        candidate = {
            "kind": "slide-cluster",
            "line": cluster[0]["line"],
            "cluster_end_line": cluster[-1]["line"],
            "slide_matches": cluster,
            "support_matches": support_hits[:8],
            "helper_matches": helper_hits[:8],
            "context_start_line": window_start + 1,
            "context_end_line": window_end,
        }
        if not support_hits:
            candidate["reason"] = "missing vector max/add-style support ops near slide cluster"
            rejected.append(candidate)
            continue
        if helper_hits:
            candidate["reason"] = "slide cluster is adjacent to scalar helper marshaling or scalar FP fallback"
            rejected.append(candidate)
            continue
        accepted.append(candidate)

    return accepted, rejected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify symbol-scoped RVV hotspot evidence inside an official FlashAttention kernel artifact."
    )
    parser.add_argument(
        "--artifact-dir",
        required=True,
        help="Leaf artifact directory, kernel.s path, or case directory with exactly one hash child",
    )
    parser.add_argument(
        "--symbol",
        default=SYMBOL_NAME,
        help="Kernel symbol to inspect inside kernel.s",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional explicit output path; defaults to <artifact-dir>/rvv-proof.json",
    )
    args = parser.parse_args()

    artifact_dir = resolve_artifact_dir(args.artifact_dir)
    metadata_path = artifact_dir / "metadata.json"
    kernel_s = artifact_dir / "kernel.s"
    for path in (metadata_path, kernel_s):
        if not path.is_file():
            raise SystemExit(f"missing required artifact file: {path}")

    metadata = json.loads(metadata_path.read_text())
    target_features = str(metadata.get("target_features", ""))
    lines = kernel_s.read_text().splitlines()
    start, end = find_symbol_bounds(lines, args.symbol)
    symbol_lines = lines[start : end + 1]

    setup_matches = collect_matches(symbol_lines, SETUP_RE)
    load_store_matches = collect_matches(symbol_lines, LOAD_STORE_RE)
    arithmetic_matches = collect_matches(symbol_lines, ARITH_RE)
    reduction_matches, reduction_rejections = classify_reduction_matches(symbol_lines)

    verdict = {
        "has_vector_target_feature": "+v" in target_features.split(","),
        "has_setup": bool(setup_matches),
        "has_load_store": bool(load_store_matches),
        "has_arithmetic": bool(arithmetic_matches),
        "has_reduction": bool(reduction_matches),
    }
    verdict["pass"] = all(verdict.values())

    result = {
        "artifact_dir": str(artifact_dir),
        "symbol": args.symbol,
        "target_features": target_features,
        "symbol_start_line": start + 1,
        "symbol_end_line": end + 1,
        "setup_matches": setup_matches[:16],
        "load_store_matches": load_store_matches[:16],
        "arithmetic_matches": arithmetic_matches[:16],
        "reduction_matches": reduction_matches[:16],
        "reduction_rejections": reduction_rejections[:16],
        "setup_match_count": len(setup_matches),
        "load_store_match_count": len(load_store_matches),
        "arithmetic_match_count": len(arithmetic_matches),
        "reduction_match_count": len(reduction_matches),
        "reduction_rejection_count": len(reduction_rejections),
        "verdict": verdict,
    }

    output_path = Path(args.output_json).resolve() if args.output_json else artifact_dir / "rvv-proof.json"
    output_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    if not verdict["pass"]:
        missing = [name for name, ok in verdict.items() if name != "pass" and not ok]
        raise SystemExit(f"RVV proof check failed for {artifact_dir}: missing {', '.join(missing)}")


if __name__ == "__main__":
    main()

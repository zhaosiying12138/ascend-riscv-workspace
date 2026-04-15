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
DOWNWARD_SLIDE_RE = re.compile(r"\bvslidedown\.vi\b")
REDUCTION_SUPPORT_RE = re.compile(
    r"\b(?:"
    r"vfadd|vfsub|vfmax|vfmin|vfmul|"
    r"vmf(?:le|ge|lt|gt|eq|ne)\.vv|"
    r"vmerge\.vvm|vmerge\.vim"
    r")\b"
)
ACCUMULATION_RE = re.compile(r"\b(?:vfadd|vfmax|vfmin|vfwadd|vfwsub|vmerge\.vvm|vmerge\.vim)\.[a-z0-9]+\b")
SCALAR_HELPER_RE = re.compile(
    r"\b(?:"
    r"call\s+(?:expf|__extendhfsf2|__truncsfhf2)|"
    r"vfslide1down\.vf|"
    r"f(?:add|sub|mul|div)\.s|"
    r"vfmv\.f\.s|vfmv\.s\.f|vfmv\.v\.f"
    r")\b"
)
VECTOR_STORE_OP_RE = re.compile(r"\b(?:vse\d+\.v|vs\d+r\.v)\b")
VECTOR_STORE_RE = re.compile(r"\bvse\d+\.v\b")
VECTOR_REG_RE = re.compile(r"\bv\d+\b")
REDUCTION_EVENT_GAP = 10
SLIDE_CLUSTER_MIN_MATCHES = 3
POST_SUPPORT_SCALARIZE_RADIUS = 32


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


def parse_instruction(text: str) -> dict | None:
    code = text.split("#", 1)[0].strip()
    if not code or code.endswith(":"):
        return None
    parts = code.split(None, 1)
    opcode = parts[0]
    operands_text = parts[1] if len(parts) > 1 else ""
    operands = [operand.strip() for operand in operands_text.split(",") if operand.strip()]
    vector_regs = VECTOR_REG_RE.findall(operands_text)
    is_vector_store = bool(VECTOR_STORE_OP_RE.search(opcode))
    written_reg = ""
    stored_reg = ""
    if vector_regs:
        if is_vector_store:
            stored_reg = vector_regs[0]
        elif operands and VECTOR_REG_RE.fullmatch(operands[0]):
            written_reg = operands[0]
    read_regs = vector_regs if is_vector_store else vector_regs[1:] if written_reg else vector_regs
    return {
        "opcode": opcode,
        "operands": operands,
        "written_reg": written_reg,
        "stored_reg": stored_reg,
        "read_regs": read_regs,
        "vector_regs": vector_regs,
    }


def cluster_event_matches(event_matches: list[dict]) -> list[list[dict]]:
    if not event_matches:
        return []
    clusters = [[event_matches[0]]]
    for match in event_matches[1:]:
        if match["line"] - clusters[-1][-1]["line"] <= REDUCTION_EVENT_GAP:
            clusters[-1].append(match)
        else:
            clusters.append([match])
    return clusters


def collect_instructions(
    lines: list[str], base_start_line: int, start_line: int, end_line: int
) -> list[dict]:
    instructions = []
    for absolute_line in range(start_line, end_line + 1):
        parsed = parse_instruction(lines[absolute_line - base_start_line])
        if not parsed:
            continue
        instructions.append(
            {"line": absolute_line, "text": lines[absolute_line - base_start_line].strip(), **parsed}
        )
    return instructions


def classify_reduction_matches(lines: list[str], start_line: int) -> tuple[list[dict], list[dict]]:
    explicit = collect_matches(lines, EXPLICIT_REDUCTION_RE, start_line)
    accepted = [{"kind": "explicit", **match} for match in explicit]
    rejected = []

    slide_matches = collect_matches(lines, SLIDE_REDUCTION_RE, start_line)
    support_matches = collect_matches(lines, REDUCTION_SUPPORT_RE, start_line)
    candidate_events = sorted(
        [{"event_kind": "slide", **match} for match in slide_matches]
        + [{"event_kind": "support", **match} for match in support_matches],
        key=lambda match: match["line"],
    )
    for cluster in cluster_event_matches(candidate_events):
        cluster_slides = [match for match in cluster if match["event_kind"] == "slide"]
        cluster_supports = [match for match in cluster if match["event_kind"] == "support"]
        if len(cluster_slides) < SLIDE_CLUSTER_MIN_MATCHES:
            continue
        downward_slides = [match for match in cluster_slides if DOWNWARD_SLIDE_RE.search(match["text"])]
        accumulation_hits = [match for match in cluster_supports if ACCUMULATION_RE.search(match["text"])]
        cluster_start_line = cluster[0]["line"]
        cluster_end_line = cluster[-1]["line"]
        last_support_line = cluster_supports[-1]["line"] if cluster_supports else cluster_end_line
        context_end_line = min(last_support_line + POST_SUPPORT_SCALARIZE_RADIUS, start_line + len(lines) - 1)
        context_instructions = collect_instructions(lines, start_line, cluster_start_line, context_end_line)
        last_vector_defs = {}
        reduction_links = []
        for instruction in context_instructions:
            if not ACCUMULATION_RE.search(instruction["opcode"]):
                if instruction["written_reg"]:
                    last_vector_defs[instruction["written_reg"]] = {
                        "line": instruction["line"],
                        "kind": "downward-slide"
                        if DOWNWARD_SLIDE_RE.search(instruction["opcode"])
                        else "other",
                        "opcode": instruction["opcode"],
                    }
                continue
            consumed = []
            for source_reg in instruction["read_regs"]:
                last_def = last_vector_defs.get(source_reg)
                if not last_def:
                    continue
                if last_def["kind"] != "downward-slide":
                    continue
                if last_def["line"] >= instruction["line"]:
                    continue
                consumed.append(
                    {
                        "reg": source_reg,
                        "slide_lines": [last_def["line"]],
                        "last_def_opcode": last_def["opcode"],
                    }
                )
            if consumed:
                reduction_links.append(
                    {
                        "line": instruction["line"],
                        "text": instruction["text"],
                        "consumed_slide_values": consumed,
                    }
                )
            if instruction["written_reg"]:
                last_vector_defs[instruction["written_reg"]] = {
                    "line": instruction["line"],
                    "kind": "downward-slide"
                    if DOWNWARD_SLIDE_RE.search(instruction["opcode"])
                    else "other",
                    "opcode": instruction["opcode"],
                }
        first_reduction_link_line = reduction_links[0]["line"] if reduction_links else last_support_line
        helper_local_start = max(0, last_support_line - start_line + 1)
        helper_local_end = min(len(lines), helper_local_start + POST_SUPPORT_SCALARIZE_RADIUS)
        helper_hits = collect_matches(
            lines[helper_local_start:helper_local_end],
            SCALAR_HELPER_RE,
            last_support_line + 1,
        )
        post_reduction_instructions = [
            instruction for instruction in context_instructions if instruction["line"] > first_reduction_link_line
        ]
        vector_store_hits = [
            {"line": instruction["line"], "text": instruction["text"], "stored_reg": instruction["stored_reg"]}
            for instruction in post_reduction_instructions
            if VECTOR_STORE_RE.search(instruction["opcode"]) and instruction["stored_reg"]
        ]
        candidate = {
            "kind": "slide-cluster",
            "line": cluster_start_line,
            "cluster_end_line": cluster_end_line,
            "slide_matches": cluster_slides,
            "support_matches": cluster_supports[:8],
            "accumulation_matches": accumulation_hits[:8],
            "reduction_links": reduction_links[:8],
            "post_support_scalarization": helper_hits[:8],
            "post_reduction_vector_stores": vector_store_hits[:8],
            "downward_slide_count": len(downward_slides),
            "context_start_line": cluster_start_line,
            "context_end_line": context_end_line,
        }
        if not cluster_supports:
            candidate["reason"] = "missing nearby vector support ops for slide candidate"
            rejected.append(candidate)
            continue
        if not downward_slides:
            candidate["reason"] = "candidate only packs lanes; no downward slide/recombine step"
            rejected.append(candidate)
            continue
        if len(accumulation_hits) < 1:
            candidate["reason"] = "candidate lacks vector add/max-style accumulation after slide tree"
            rejected.append(candidate)
            continue
        if not reduction_links:
            candidate["reason"] = "candidate never feeds a downward-slid value into a later accumulation op"
            rejected.append(candidate)
            continue
        if helper_hits:
            candidate["reason"] = "candidate scalarizes immediately after the last vector support op"
            rejected.append(candidate)
            continue
        if len({hit["stored_reg"] for hit in vector_store_hits}) > 1:
            candidate["reason"] = "candidate fans reduced lanes back out through multiple vector stores"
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
    symbol_start_line = start + 1
    symbol_lines = lines[start : end + 1]

    setup_matches = collect_matches(symbol_lines, SETUP_RE, symbol_start_line)
    load_store_matches = collect_matches(symbol_lines, LOAD_STORE_RE, symbol_start_line)
    arithmetic_matches = collect_matches(symbol_lines, ARITH_RE, symbol_start_line)
    reduction_matches, reduction_rejections = classify_reduction_matches(symbol_lines, symbol_start_line)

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

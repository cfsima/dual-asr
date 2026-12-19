"""Compare two or more ASR transcript outputs in a folder."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path


def norm_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def summarize_transcript(txt_path: Path, json_path: Path | None = None) -> tuple[dict, list[str]]:
    text = txt_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    words = norm_words(text)
    top_line, top_count = Counter(lines).most_common(1)[0] if lines else ("", 0)
    meta = {}
    if json_path and json_path.is_file():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    info = {
        "name": txt_path.stem,
        "model": meta.get("model", txt_path.stem),
        "runtime_s": meta.get("transcribe_seconds"),
        "rtfx": meta.get("rtfx"),
        "segments": meta.get("segment_count", len(lines)),
        "words": len(words),
        "unique_words": len(set(words)),
        "top_line": top_line[:80],
        "top_count": top_count,
    }
    return info, words


def compare_folder(folder: Path, files: list[Path] | None = None) -> str:
    if files:
        txts = [p for p in files if p.is_file()]
    else:
        txts = sorted(
            p
            for p in folder.glob("*.txt")
            if p.stem != "final_proofread" and (folder / f"{p.stem}.json").is_file()
        )
    if not txts:
        return f"No transcript pairs (*.txt + *.json) found in {folder}"

    entries = []
    for txt in txts:
        jp = txt.with_suffix(".json")
        entries.append(summarize_transcript(txt, jp if jp.is_file() else None))

    out = [f"# ASR Comparison — `{folder.name}`", ""]
    out.append("| Transcript | Model | Runtime | RTFx | Segments | Words | Unique | Most repeated line |")
    out.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for info, _ in entries:
        rt = f"{info['runtime_s']:.1f}s" if info["runtime_s"] is not None else "—"
        rx = f"{info['rtfx']:.1f}×" if info["rtfx"] is not None else "—"
        rep = f"{info['top_count']}× `{info['top_line']}`"
        out.append(
            f"| `{info['name']}` | `{info['model']}` | {rt} | {rx} | "
            f"{info['segments']} | {info['words']} | {info['unique_words']} | {rep} |"
        )

    if len(entries) >= 2:
        out.extend(["", "## Word-level agreement (`SequenceMatcher`)", ""])
        for (a_info, a_words), (b_info, b_words) in combinations(entries, 2):
            ratio = SequenceMatcher(None, a_words, b_words, autojunk=False).ratio()
            out.append(f"- **`{a_info['name']}` vs `{b_info['name']}`:** `{ratio:.3f}`")

    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare transcript outputs (*.txt + *.json) in a folder.")
    parser.add_argument("--dir", type=Path, required=True, help="Output directory containing transcript files.")
    parser.add_argument("--files", nargs="*", type=Path, default=None, help="Explicit .txt files to compare.")
    parser.add_argument("--write", type=Path, default=None, help="Optional path to save the Markdown report.")
    args = parser.parse_args()

    report = compare_folder(args.dir, args.files)
    print(report)
    if args.write:
        args.write.write_text(report, encoding="utf-8")
        print(f"Saved report: {args.write}")


if __name__ == "__main__":
    main()

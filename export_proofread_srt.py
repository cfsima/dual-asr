"""Align a proofread transcript (.txt) to a primary ASR JSON's timestamps and export SRT."""

from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def norm_token(tok: str) -> str:
    return re.sub(r"[^\w]", "", tok.lower(), flags=re.UNICODE).replace("_", "")


def tokenize_proofread(text: str) -> list[dict]:
    """Tokenize proofread text into display tokens, keeping '[?]' and '–' attached."""
    tokens: list[dict] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        for line in para.splitlines():
            line = line.strip()
            if not line:
                continue
            if re.fullmatch(r"\([^)]{1,30}\)", line):
                tokens.append(
                    {
                        "display": line,
                        "norm": "",
                        "special": "annotation",
                        "line_start": True,
                    }
                )
                continue
            pending_dash = False
            first_on_line = True
            for part in line.split():
                if part in ("–", "—", "-"):
                    pending_dash = True
                    continue
                if re.fullmatch(r"\[(?:\?|%)\][.,!?;:\"”)]*", part) and tokens:
                    tokens[-1]["display"] += f" {part}"
                    continue
                if not norm_token(part) and tokens:
                    tokens[-1]["display"] += f" {part}"
                    continue
                display = f"– {part}" if pending_dash else part
                pending_dash = False
                tokens.append(
                    {
                        "display": display,
                        "norm": norm_token(part),
                        "special": None,
                        "line_start": first_on_line,
                    }
                )
                first_on_line = False
    return tokens


def align_and_export(primary_json: Path, proofread_txt: Path, out_srt: Path) -> dict:
    data = json.loads(primary_json.read_text(encoding="utf-8"))
    segments = data["segments"]
    if not segments:
        raise ValueError(f"No segments found in {primary_json}")

    kb_norms: list[str] = []
    kb_seg_ids: list[int] = []
    for s_idx, seg in enumerate(segments):
        for w in seg["text"].split():
            n = norm_token(w)
            if n:
                kb_norms.append(n)
                kb_seg_ids.append(s_idx)

    all_tokens = tokenize_proofread(proofread_txt.read_text(encoding="utf-8"))
    speech_tokens = [t for t in all_tokens if t["special"] is None and t["norm"]]
    pr_norms = [t["norm"] for t in speech_tokens]

    matcher = SequenceMatcher(None, pr_norms, kb_norms, autojunk=False)
    assigned_seg: list[int] = [0] * len(speech_tokens)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                assigned_seg[i1 + offset] = kb_seg_ids[j1 + offset]
        elif tag == "replace":
            pr_len = i2 - i1
            kb_len = j2 - j1
            for offset in range(pr_len):
                j = j1 + min(kb_len - 1, int(offset * kb_len / pr_len))
                assigned_seg[i1 + offset] = kb_seg_ids[j]
        elif tag == "insert":
            for idx in range(i1, i2):
                if j1 < len(kb_seg_ids) and (j1 == 0 or speech_tokens[idx]["line_start"]):
                    assigned_seg[idx] = kb_seg_ids[j1]
                elif j1 > 0:
                    assigned_seg[idx] = kb_seg_ids[j1 - 1]
                else:
                    assigned_seg[idx] = 0

    for idx in range(1, len(assigned_seg)):
        if assigned_seg[idx] < assigned_seg[idx - 1]:
            assigned_seg[idx] = assigned_seg[idx - 1]

    # Map standalone annotations like (Applåder) to the nearest gap between adjacent cues.
    speech_pos = 0
    annotations: list[tuple[str, float, float]] = []
    for tok in all_tokens:
        if tok["special"] == "annotation":
            prev_seg = assigned_seg[speech_pos - 1] if speech_pos > 0 else 0
            next_seg = assigned_seg[speech_pos] if speech_pos < len(assigned_seg) else len(segments) - 1
            gap_s = float(segments[prev_seg]["end"])
            gap_e = float(segments[next_seg]["start"])
            if gap_e - gap_s >= 1.2:
                annotations.append((tok["display"], gap_s + 0.1, gap_e - 0.1))
            else:
                # Try the largest gap within +/-2 segments so short speaker gaps still work.
                best_gap = (gap_s, gap_s + 1.5, 0.0)
                lo = max(0, prev_seg - 2)
                hi = min(len(segments) - 2, next_seg + 2)
                for k in range(lo, hi + 1):
                    gs, ge = float(segments[k]["end"]), float(segments[k + 1]["start"])
                    if ge - gs > best_gap[2]:
                        best_gap = (gs + 0.1, ge - 0.1, ge - gs)
                annotations.append((tok["display"], best_gap[0], max(best_gap[0] + 0.8, best_gap[1])))
        elif tok["norm"]:
            speech_pos += 1

    buckets: dict[int, list[dict]] = {}
    for tok, s_idx in zip(speech_tokens, assigned_seg, strict=True):
        buckets.setdefault(s_idx, []).append(tok)

    cues: list[dict] = []
    for s_idx in sorted(buckets):
        toks = buckets[s_idx]
        seg = segments[s_idx]
        lines_out: list[str] = []
        current: list[str] = []
        for k, tok in enumerate(toks):
            if k > 0 and tok["line_start"] and tok["display"].startswith("– "):
                lines_out.append(" ".join(current))
                current = [tok["display"]]
            else:
                current.append(tok["display"])
        if current:
            lines_out.append(" ".join(current))
        cues.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": "\n".join(lines_out), "ann": False})

    for label, s_t, e_t in annotations:
        cues.append({"start": s_t, "end": e_t, "text": label, "ann": True})

    cues.sort(key=lambda c: (c["start"], c["end"]))

    for idx in range(len(cues)):
        if cues[idx]["end"] <= cues[idx]["start"]:
            cues[idx]["end"] = cues[idx]["start"] + 0.5
        if idx > 0 and cues[idx]["start"] < cues[idx - 1]["end"]:
            mid = round((cues[idx - 1]["end"] + cues[idx]["start"]) / 2, 3)
            cues[idx - 1]["end"] = max(cues[idx - 1]["start"] + 0.1, mid)
            cues[idx]["start"] = cues[idx - 1]["end"]

    out_srt.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"{i}\n{fmt_srt_time(c['start'])} --> {fmt_srt_time(c['end'])}\n{c['text']}"
        for i, c in enumerate(cues, start=1)
    ]
    out_srt.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    out_norms = [norm_token(w) for c in cues if not c["ann"] for w in c["text"].split() if norm_token(w)]
    if out_norms != pr_norms:
        raise AssertionError(f"Word preservation check failed: {len(out_norms)} vs {len(pr_norms)}")

    return {
        "cues": len(cues),
        "words": len(pr_norms),
        "annotations": len(annotations),
        "match_ratio": round(matcher.ratio(), 4),
        "start": fmt_srt_time(cues[0]["start"]),
        "end": fmt_srt_time(cues[-1]["end"]),
        "out_srt": str(out_srt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Align proofread .txt to a primary ASR .json and export .srt.")
    parser.add_argument("--primary-json", type=Path, required=True, help="JSON transcript with segment timestamps.")
    parser.add_argument("--proofread-txt", type=Path, required=True, help="Proofread .txt transcript.")
    parser.add_argument("--out-srt", type=Path, default=None, help="Output .srt path (defaults next to proofread txt).")
    args = parser.parse_args()

    out_srt = args.out_srt or args.proofread_txt.with_suffix(".srt")
    stats = align_and_export(args.primary_json, args.proofread_txt, out_srt)
    print(
        f"Exported {stats['cues']} cues ({stats['words']} words, {stats['annotations']} annotations) "
        f"to {stats['out_srt']}\n"
        f"Word match ratio: {stats['match_ratio']:.3f} | Time span: {stats['start']} --> {stats['end']}"
    )


if __name__ == "__main__":
    main()

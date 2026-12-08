"""Chuyển các đoạn ký tự được gán nhãn sang BIO cấp từ cho TF-IDF và PhoBERT."""

import argparse
import json
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

from pyvi import ViTokenizer


STATS = Counter({
    "invalid_spans": 0,
    "overlapping_spans_skipped": 0,
    "fallback_tokenizations": 0,
    "adjusted_span_boundaries": 0,
})

_REPEAT_CHAR_RE = re.compile(r"([^\W\d_])\1{2,}")
_TEENCODE_TOKEN_MAP = {
    "ko": "không",
    "k": "không",
    "kh": "không",
    "khg": "không",
    "đc": "được",
    "dc": "được",
    "sp": "sản_phẩm",
    "qa": "quá",
    "qá": "quá",
    "đẹpp": "đẹp",
    "xấuu": "xấu",
    "lắmm": "lắm",
    "quáa": "quá",
    "nhaa": "nha",
    "okie": "ok",
    "oki": "ok",
    "sz": "size",
    "cx": "cũng",
    "mn": "mọi_người",
    "vs": "với",
    "j": "gì",
    "bt": "bình_thường",
    "nma": "nhưng_mà",
    "nhg": "nhưng",
    "trg": "trong",
    "trc": "trước",
    "bh": "bao_giờ",
}


def _nfc_with_map(text):
    """Chuyển text sang NFC đồng thời giữ bảng ánh xạ index NFC -> index gốc."""
    if text == unicodedata.normalize("NFC", text):
        return text, list(range(len(text) + 1))

    nfc_chars = []
    nfc_to_orig = []
    buf = ""
    buf_start = 0

    def flush(segment, start_idx):
        norm = unicodedata.normalize("NFC", segment)
        for ch in norm:
            nfc_chars.append(ch)
            nfc_to_orig.append(start_idx)

    for idx, ch in enumerate(text):
        if unicodedata.category(ch).startswith("M") and buf:
            buf += ch
        else:
            if buf:
                flush(buf, buf_start)
            buf = ch
            buf_start = idx
    if buf:
        flush(buf, buf_start)
    nfc_to_orig.append(len(text))
    return "".join(nfc_chars), nfc_to_orig


def normalize_token(token, prev_token=""):
    """Chuẩn hóa an toàn ở mức từng token (không làm lệch offset ký tự gốc)."""
    collapsed = _REPEAT_CHAR_RE.sub(r"\1", token)
    low = collapsed.lower()
    if low == "k" and prev_token and prev_token[-1].isdigit():
        return collapsed
    mapped = _TEENCODE_TOKEN_MAP.get(low)
    if mapped is not None:
        return mapped
    return collapsed


def tokenize_with_offsets(text, normalize=True):
    """Tách từ trên cả bình luận và đối chiếu vị trí token với văn bản gốc."""
    nfc_text, nfc_to_orig = _nfc_with_map(text)
    tokens = []
    offsets = []
    cursor = 0
    for token in ViTokenizer.tokenize(nfc_text).split():
        while cursor < len(nfc_text) and nfc_text[cursor].isspace():
            cursor += 1

        # PyVi nối các âm tiết trong cùng một từ bằng dấu gạch dưới.
        match = re.compile(re.escape(token).replace("_", r"(?:_|\s+)")).match(nfc_text, cursor)
        if match is None:
            break
        prev = tokens[-1] if tokens else ""
        tokens.append(normalize_token(token, prev) if normalize else token)
        s, e = match.span()
        offsets.append((nfc_to_orig[s], nfc_to_orig[e]))
        cursor = e
    else:
        if not nfc_text[cursor:].strip():
            return tokens, offsets

    STATS["fallback_tokenizations"] += 1
    matches = list(re.finditer(r"\w+|[^\w\s]", text))
    out_tokens = []
    for match in matches:
        prev = out_tokens[-1] if out_tokens else ""
        tok = match.group()
        out_tokens.append(normalize_token(tok, prev) if normalize else tok)
    return out_tokens, [match.span() for match in matches]


def segment_with_offsets(text):
    """Trả về từng token kèm vị trí ký tự để dùng khi suy luận trên web."""
    tokens, offsets = tokenize_with_offsets(text)
    return [
        (token, start, end)
        for token, (start, end) in zip(tokens, offsets)
    ]


def convert_to_bio_format(text, spans):
    """Trả về danh sách token và nhãn BIO từ offset ký tự [start:end]."""
    tokens, offsets = tokenize_with_offsets(text)
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    tags = ["O"] * len(tokens)
    valid_spans = []

    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            STATS["invalid_spans"] += 1
            continue

        start, end, label = span
        if (
            type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(text)
            or not isinstance(label, str)
            or len(label.split("#")) != 2 or not all(label.split("#"))
        ):
            STATS["invalid_spans"] += 1
            continue

        valid_spans.append((start, end, label))

    # Ưu tiên span bắt đầu sớm hơn, rồi span dài hơn nếu cùng vị trí bắt đầu.
    for start, end, label in sorted(valid_spans, key=lambda span: (span[0], -span[1])):
        first = bisect_right(ends, start)
        stop = bisect_left(starts, end)
        if first >= stop:
            STATS["invalid_spans"] += 1
            continue

        if any(tag != "O" for tag in tags[first:stop]):
            STATS["overlapping_spans_skipped"] += 1
            continue

        if start != starts[first] or end != ends[stop - 1]:
            STATS["adjusted_span_boundaries"] += 1
        tags[first:stop] = [f"B-{label}"] + [f"I-{label}"] * (stop - first - 1)

    return tokens, tags


# Chạy trực tiếp file để đối chiếu nhãn gốc với kết quả BIO.
def main():
    parser = argparse.ArgumentParser(description="Kiểm tra nhãn BIO trên tập train.")
    parser.add_argument(
        "index", type=int, nargs="?", default=0,
        help="Chỉ số bình luận tính từ 0 (mặc định: 0).",
    )
    args = parser.parse_args()

    train_path = Path(__file__).with_name("train_data.json")
    with train_path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not 0 <= args.index < len(data):
        parser.error(f"Chỉ số bình luận phải nằm trong khoảng 0 đến {len(data) - 1}.")

    item = data[args.index]
    comment = item["comment"]
    spans = item["aspect-sentiment"]
    tokens, tags = convert_to_bio_format(comment, spans)

    print(f"Bình luận [{args.index}]: {comment}")
    print("\nNhãn gốc:")
    for start, end, label in spans:
        print(f"  [{start}:{end}] {label:<20} {comment[start:end]!r}")
    if not spans:
        print("  Bình luận không có nhãn.")

    print("\nToken và nhãn BIO:")
    for token, tag in zip(tokens, tags):
        print(f"  {token:<20} {tag}")


if __name__ == "__main__":
    main()

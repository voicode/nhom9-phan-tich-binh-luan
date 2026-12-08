"""Hàm dùng chung: mã hoá từ -> token PhoBERT, giải mã thực thể, các chỉ số đánh giá."""
from collections import Counter


# ---------------------------------------------------------------- nhãn ----
def parse_label(label):
    """'B-Design#positive' -> ('B', 'Design', 'positive'); 'O' -> ('O', '', '')."""
    if label == "O":
        return "O", "", ""
    bi, rest = label.split("-", 1)
    aspect, _, sentiment = rest.partition("#")
    return bi, aspect, sentiment


def strip_sentiment(seqs):
    return [[t.split("#")[0] for t in s] for s in seqs]


# ------------------------------------------------------------ mã hoá ----
def encode_words(tokenizer, words, label_ids=None, max_len=256):
    """Mã hoá danh sách từ (đã tách từ, nối bằng '_') và căn nhãn theo subword.

    Nhãn chỉ đặt ở subword đầu tiên của mỗi từ, còn lại là -100.
    `first_pos[i]` là vị trí subword đầu của từ thứ i (dùng khi suy luận).
    Từ nào vượt quá max_len sẽ bị cắt (không có trong first_pos).
    """
    ids = [tokenizer.cls_token_id]
    labels = [-100]
    first_pos = []

    for i, w in enumerate(words):
        pieces = tokenizer.tokenize(w) or [tokenizer.unk_token]
        pids = tokenizer.convert_tokens_to_ids(pieces)
        if len(ids) + len(pids) > max_len - 1:
            break
        first_pos.append(len(ids))
        ids.extend(pids)
        labels.append(label_ids[i] if label_ids is not None else -100)
        labels.extend([-100] * (len(pids) - 1))

    ids.append(tokenizer.sep_token_id)
    labels.append(-100)

    out = {"input_ids": ids, "attention_mask": [1] * len(ids), "first_pos": first_pos}
    if label_ids is not None:
        out["labels"] = labels
    return out


# ------------------------------------------------------- giải mã thực thể --
def tags_to_entities(tags):
    """Danh sách nhãn theo từ -> [(start, end_gồm_cả, aspect, sentiment)].

    Thực thể mới bắt đầu khi gặp B- hoặc khi khía cạnh đổi. Cảm xúc đổi giữa chừng
    KHÔNG cắt thực thể; cảm xúc của cả cụm được chọn theo đa số phiếu.
    """
    ents, cur = [], None
    for i, t in enumerate(tags):
        bi, asp, sent = parse_label(t)
        if bi == "O":
            cur = None
            continue
        if bi == "B" or cur is None or cur["aspect"] != asp:
            cur = {"start": i, "end": i, "aspect": asp, "sents": [sent]}
            ents.append(cur)
        else:
            cur["end"] = i
            cur["sents"].append(sent)
    return [
        (e["start"], e["end"], e["aspect"], Counter(e["sents"]).most_common(1)[0][0])
        for e in ents
    ]


def normalize_tags(tags):
    """Sửa chuỗi nhãn để mỗi cụm có đúng 1 khía cạnh + 1 cảm xúc (bỏ phiếu)."""
    out = ["O"] * len(tags)
    for s, e, asp, sent in tags_to_entities(tags):
        label = f"{asp}#{sent}" if sent else asp
        out[s] = f"B-{label}"
        for k in range(s + 1, e + 1):
            out[k] = f"I-{label}"
    return out


# ---------------------------------------------------------------- chỉ số ----
def _prf(tp_p, n_p, tp_r, n_r):
    p = tp_p / n_p if n_p else 0.0
    r = tp_r / n_r if n_r else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f}


def _keyed_entities(seq, use_sentiment):
    return [
        (s, e, (a, se) if use_sentiment else a) for s, e, a, se in tags_to_entities(seq)
    ]


def _iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


def relaxed_prf(true_seqs, pred_seqs, use_sentiment=True, min_iou=0.5):
    """F1 thực thể cho phép lệch biên, ghép một-một khi IoU đạt ngưỡng."""
    n_p = n_r = true_positive = 0
    for t_seq, p_seq in zip(true_seqs, pred_seqs):
        te = _keyed_entities(t_seq, use_sentiment)
        pe = _keyed_entities(p_seq, use_sentiment)
        n_r += len(te)
        n_p += len(pe)

        # Tạo các cặp hợp lệ và ưu tiên cặp có IoU cao nhất. Mỗi thực thể thật
        # và mỗi thực thể dự đoán chỉ được dùng trong một cặp.
        candidates = sorted(
            (
                (_iou(t, p), true_index, pred_index)
                for true_index, t in enumerate(te)
                for pred_index, p in enumerate(pe)
                if t[2] == p[2] and _iou(t, p) >= min_iou
            ),
            reverse=True,
        )
        matched_true = set()
        matched_pred = set()
        for _, true_index, pred_index in candidates:
            if true_index in matched_true or pred_index in matched_pred:
                continue
            matched_true.add(true_index)
            matched_pred.add(pred_index)
            true_positive += 1

    return _prf(true_positive, n_p, true_positive, n_r)


def comment_level_prf(true_seqs, pred_seqs, use_sentiment=True):
    """Mỗi bình luận -> tập (khía cạnh[, cảm xúc]); đây chính là thứ biểu đồ thống kê dùng."""
    tp = n_p = n_r = 0
    for t_seq, p_seq in zip(true_seqs, pred_seqs):
        t = {k for _, _, k in _keyed_entities(t_seq, use_sentiment)}
        p = {k for _, _, k in _keyed_entities(p_seq, use_sentiment)}
        tp += len(t & p)
        n_p += len(p)
        n_r += len(t)
    return _prf(tp, n_p, tp, n_r)

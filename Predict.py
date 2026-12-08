"""Suy luận: nạp mô hình PhoBERT đã huấn luyện và trích xuất (khía cạnh, cảm xúc) từ bình luận.

Giao diện nằm ở app.py; thống kê, biểu đồ, chuẩn hóa văn bản nằm ở ABSA_Report.py.
"""
import os

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from ABSA_Model import PhoBertAbsaCRF
from ABSA_Utils import encode_words, parse_label, tags_to_entities
from BIO_Conversion import segment_with_offsets

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.environ.get(
    "ABSA_MODEL_DIR",
    os.path.join(HERE, "phobert-absa-best"),
)


def resolve_model_dir(model_dir):
    """Tìm thư mục checkpoint trên máy, kể cả trường hợp bị lồng một cấp."""
    for base in (model_dir, os.path.join(HERE, model_dir)):
        base = os.path.abspath(base)
        for cand in (base, os.path.join(base, os.path.basename(base))):  # thử cả thư mục lồng
            if os.path.isfile(os.path.join(cand, "config.json")):
                return cand
    raise FileNotFoundError(
        f"Không tìm thấy mô hình (thiếu config.json) tại: {os.path.abspath(model_dir)}\n"
        f"Hãy giải nén phobert-absa-best.zip và đặt thư mục phobert-absa-best cạnh Predict.py "
        f"({HERE}), hoặc nhập đường dẫn đầy đủ ở ô 'Thư mục mô hình'."
    )


def _build_iob2_viterbi_tables(id2label):
    """Ma trận chuyển hợp lệ IOB2 dùng cho checkpoint TokenClassification cũ."""
    C = len(id2label)
    start = np.full(C, -1e9, dtype=np.float32)
    trans = np.full((C, C), -1e9, dtype=np.float32)
    for i in range(C):
        li = id2label[i]
        if li == "O" or li.startswith("B-"):
            start[i] = 0.0
        for j in range(C):
            lj = id2label[j]
            if lj == "O" or lj.startswith("B-"):
                trans[i, j] = 0.0
            elif lj.startswith("I-") and li != "O" and li[2:] == lj[2:]:
                trans[i, j] = 0.0
    return start, trans


def _viterbi_decode_np(log_probs, start, trans):
    T, C = log_probs.shape
    if T == 0:
        return []
    dp = np.zeros((T, C), dtype=np.float32)
    bp = np.zeros((T, C), dtype=np.int64)
    dp[0] = log_probs[0] + start
    for t in range(1, T):
        scores = dp[t - 1][:, None] + trans
        bp[t] = scores.argmax(axis=0)
        dp[t] = scores[bp[t], np.arange(C)] + log_probs[t]
    path = [int(dp[-1].argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(bp[t, path[-1]]))
    path.reverse()
    return path


class AspectSentimentAnalyzer:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, max_len=256, device=None):
        model_dir = resolve_model_dir(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)

        cfg = AutoConfig.from_pretrained(model_dir)
        archs = getattr(cfg, "architectures", None) or []
        self.is_crf = ("PhoBertAbsaCRF" in archs) or hasattr(cfg, "absa_label_list")
        if self.is_crf:
            self.model = PhoBertAbsaCRF.from_pretrained(model_dir).to(self.device).eval()
        else:
            self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device).eval()

        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self._vit_start, self._vit_trans = _build_iob2_viterbi_tables(self.id2label)

        # chỉ mục nhãn theo khía cạnh và theo (khía cạnh, cảm xúc) để cộng xác suất
        self.asp_idx, self.as_idx = {}, {}
        for i, lab in self.id2label.items():
            bi, asp, sent = parse_label(lab)
            if bi == "O":
                continue
            self.asp_idx.setdefault(asp, []).append(i)
            self.as_idx.setdefault((asp, sent), []).append(i)

    def _decode(self, text, seg, word_probs, tags, min_score):
        if len(word_probs) == 0:
            return []
        ents = []
        for s, e, asp, sent in tags_to_entities(tags):  # ranh giới & nhãn từ chuỗi Viterbi
            span = word_probs[s : e + 1]
            if not asp:
                asp = max(self.asp_idx, key=lambda a: span[:, self.asp_idx[a]].sum())
            if not sent or (asp, sent) not in self.as_idx:
                sents = [k for k in self.as_idx if k[0] == asp]
                sent = max(sents, key=lambda k: span[:, self.as_idx[k]].sum())[1]
            score = float(span[:, self.as_idx[(asp, sent)]].sum(axis=1).mean())
            if score < min_score:
                continue
            cs, ce = seg[s][1], seg[e][2]
            ents.append({
                "text": text[cs:ce], "start": cs, "end": ce,
                "aspect": asp, "sentiment": sent, "score": round(score, 4),
            })
        return ents

    @torch.no_grad()
    def analyze_many(self, texts, batch_size=32, min_score=0.0):
        results = []
        for i in range(0, len(texts), batch_size):
            chunk = ["" if t is None else str(t) for t in texts[i : i + batch_size]]
            segs = [segment_with_offsets(t) if t.strip() else [] for t in chunk]
            encs = [encode_words(self.tok, [w for w, _, _ in s], None, self.max_len) for s in segs]

            L = max(len(e["input_ids"]) for e in encs)
            ids = torch.full((len(encs), L), self.tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(encs), L), dtype=torch.long)
            for b, e in enumerate(encs):
                n = len(e["input_ids"])
                ids[b, :n] = torch.tensor(e["input_ids"])
                mask[b, :n] = 1

            if self.is_crf:
                w_max = max((len(e["first_pos"]) for e in encs), default=0)
                if w_max == 0:
                    results.extend([[] for _ in chunk])
                    continue
                word_pos = torch.full((len(encs), w_max), -1, dtype=torch.long)
                for b, e in enumerate(encs):
                    fp = e["first_pos"]
                    if fp:
                        word_pos[b, : len(fp)] = torch.tensor(fp, dtype=torch.long)
                emissions = self.model(
                    input_ids=ids.to(self.device),
                    attention_mask=mask.to(self.device),
                    word_positions=word_pos.to(self.device),
                ).logits
                word_mask = (word_pos >= 0).to(self.device)
                paths = self.model.decode_word_emissions(emissions, word_mask)
                probs = torch.softmax(emissions.float(), dim=-1).cpu().numpy()

                for b, (text, seg, e, path) in enumerate(zip(chunk, segs, encs, paths)):
                    nw = len(e["first_pos"])
                    tags = [self.id2label[int(idx)] for idx in path[:nw]]
                    results.append(self._decode(text, seg, probs[b, :nw], tags, min_score))
            else:
                logits = self.model(
                    input_ids=ids.to(self.device),
                    attention_mask=mask.to(self.device),
                ).logits.float()
                log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

                for b, (text, seg, e) in enumerate(zip(chunk, segs, encs)):
                    pos = np.asarray(e["first_pos"], dtype=int)
                    if len(pos) == 0:
                        results.append([])
                        continue
                    lp = log_probs[b][pos]
                    path = _viterbi_decode_np(lp, self._vit_start, self._vit_trans)
                    tags = [self.id2label[idx] for idx in path]
                    results.append(self._decode(text, seg, probs[b][pos], tags, min_score))
        return results

    def analyze(self, text, **kw):
        return self.analyze_many([text], **kw)[0]


if __name__ == "__main__":
    analyzer = AspectSentimentAnalyzer()
    demo = "áo rất đẹp, đóng gói sản phẩm cẩn thận, giao hàng nhanh nhưng giá hơi cao"
    for e in analyzer.analyze(demo):
        print(e)

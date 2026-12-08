"""Mô hình PhoBERT + Factored Aspect/Sentiment/BIO Heads + IOB2 CRF cho ABSA."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaPreTrainedModel
from transformers.modeling_outputs import TokenClassifierOutput

from ABSA_Utils import parse_label


def build_tag_decomposition(label_list):
    """Tạo bảng ánh xạ từ nhãn BIO đầy đủ (31 lớp) sang BIO / Aspect / Sentiment."""
    aspects = sorted({parse_label(l)[1] for l in label_list if l != "O"})
    sentiments = sorted({parse_label(l)[2] for l in label_list if l != "O"})
    aspect_list = ["O"] + aspects
    sentiment_list = ["O"] + sentiments

    asp2id = {a: i for i, a in enumerate(aspect_list)}
    sent2id = {s: i for i, s in enumerate(sentiment_list)}

    bio_idx, asp_idx, sent_idx = [], [], []
    for lab in label_list:
        bi, asp, sent = parse_label(lab)
        if bi == "O":
            bio_idx.append(0)
            asp_idx.append(0)
            sent_idx.append(0)
        else:
            bio_idx.append(1 if bi == "B" else 2)
            asp_idx.append(asp2id[asp])
            sent_idx.append(sent2id[sent])

    return {
        "aspect_list": aspect_list,
        "sentiment_list": sentiment_list,
        "bio_idx": bio_idx,
        "asp_idx": asp_idx,
        "sent_idx": sent_idx,
    }


def focal_cross_entropy(logits, targets, weight=None, gamma=1.5):
    """Focal Loss chuẩn hóa theo tổng trọng số để cân bằng lớp hiếm."""
    valid = targets != -100
    if not valid.any():
        return logits.sum().float() * 0.0
    logits = logits[valid].float()
    targets = targets[valid]

    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    target_log_p = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

    focal_factor = (1.0 - target_p).clamp(min=1e-6) ** gamma
    loss = -focal_factor * target_log_p
    if weight is not None:
        w = weight.to(logits.device)[targets]
        loss = loss * w
        return loss.sum() / w.sum().clamp(min=1e-6)
    return loss.mean()


class IOB2CRF(nn.Module):
    """Linear-Chain CRF có ràng buộc cứng chuyển trạng thái hợp lệ theo chuẩn IOB2."""

    NEG_INF = -1e4

    def __init__(self, label_list):
        super().__init__()
        num_tags = len(label_list)
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))

        start_legal = [li == "O" or li.startswith("B-") for li in label_list]
        trans_legal = [
            [
                (lj == "O" or lj.startswith("B-"))
                or (lj.startswith("I-") and li != "O" and li[2:] == lj[2:])
                for lj in label_list
            ]
            for li in label_list
        ]
        self._start_legal_list = start_legal
        self._trans_legal_list = trans_legal
        self._legal_cache = {}
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _masked_params(self):
        dev = self.transitions.device
        cached = self._legal_cache.get(dev)
        if cached is None:
            start_legal = torch.tensor(self._start_legal_list, dtype=torch.bool, device=dev)
            trans_legal = torch.tensor(self._trans_legal_list, dtype=torch.bool, device=dev)
            cached = (start_legal, trans_legal)
            self._legal_cache[dev] = cached
        start_legal, trans_legal = cached
        start = torch.where(start_legal, self.start_transitions, self.NEG_INF)
        trans = torch.where(trans_legal, self.transitions, self.NEG_INF)
        return start, trans

    def forward(self, emissions, tags, mask):
        """Tính NLL trung bình theo số token hợp lệ."""
        emissions = emissions.float()
        start, trans = self._masked_params()
        B, T, _ = emissions.shape

        # Forward partition log Z
        score = start.unsqueeze(0) + emissions[:, 0]
        for t in range(1, T):
            emit_t = emissions[:, t].unsqueeze(1)
            next_score = torch.logsumexp(score.unsqueeze(2) + trans.unsqueeze(0) + emit_t, dim=1)
            score = torch.where(mask[:, t].unsqueeze(1), next_score, score)
        log_z = torch.logsumexp(score + self.end_transitions.unsqueeze(0), dim=1)

        # Gold sequence score
        safe_tags = tags.clamp(min=0)
        b_idx = torch.arange(B, device=emissions.device)
        gold = start[safe_tags[:, 0]] + emissions[b_idx, 0, safe_tags[:, 0]]
        for t in range(1, T):
            step = trans[safe_tags[:, t - 1], safe_tags[:, t]] + emissions[b_idx, t, safe_tags[:, t]]
            gold = gold + step * mask[:, t].float()
        last_idx = mask.long().sum(dim=1).clamp(min=1) - 1
        gold = gold + self.end_transitions[safe_tags[b_idx, last_idx]]

        nll = (log_z - gold).sum() / mask.float().sum().clamp(min=1.0)
        return nll

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Giải mã Viterbi theo từng chuỗi, trả về list[list[int]]."""
        emissions = emissions.float()
        start, trans = self._masked_params()
        B, T, C = emissions.shape

        score = start.unsqueeze(0) + emissions[:, 0]
        history = []
        for t in range(1, T):
            next_score, best_prev = (score.unsqueeze(2) + trans.unsqueeze(0)).max(dim=1)
            next_score = next_score + emissions[:, t]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
            history.append(best_prev)

        score = score + self.end_transitions.unsqueeze(0)
        lengths = mask.long().sum(dim=1).tolist()
        paths = []
        for b in range(B):
            L = lengths[b]
            if L == 0:
                paths.append([])
                continue
            best_last = int(score[b].argmax().item())
            seq = [best_last]
            for t in range(L - 2, -1, -1):
                best_last = int(history[t][b, best_last].item())
                seq.append(best_last)
            seq.reverse()
            paths.append(seq)
        return paths


class PhoBertAbsaCRF(RobertaPreTrainedModel):
    """PhoBERT với đầu phân rã (BIO + Aspect + Sentiment + Joint) và lớp IOB2-CRF."""

    def __init__(self, config):
        super().__init__(config)
        self.label_list = list(getattr(config, "absa_label_list", []))
        if not self.label_list:
            self.label_list = [config.id2label[i] for i in range(config.num_labels)]
        self.num_labels = len(self.label_list)

        decomp = build_tag_decomposition(self.label_list)
        self._bio_idx_list = decomp["bio_idx"]
        self._asp_idx_list = decomp["asp_idx"]
        self._sent_idx_list = decomp["sent_idx"]
        self._idx_cache = {}

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        hidden = config.hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)])

        self.joint_head = nn.Linear(hidden, self.num_labels)
        self.bio_head = nn.Linear(hidden, 3)
        self.aspect_head = nn.Linear(hidden, len(decomp["aspect_list"]))
        self.sentiment_head = nn.Linear(hidden, len(decomp["sentiment_list"]))
        self.crf = IOB2CRF(self.label_list)

        self._joint_w_list = getattr(config, "joint_class_weights", None)
        self._sent_w_list = getattr(config, "sent_class_weights", None)
        self._weight_cache = {}

        self.focal_gamma = float(getattr(config, "focal_gamma", 1.5))
        self.crf_loss_weight = float(getattr(config, "crf_loss_weight", 1.0))
        self.focal_loss_weight = float(getattr(config, "focal_loss_weight", 0.5))
        self.aux_loss_weight = float(getattr(config, "aux_loss_weight", 0.4))

        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, IOB2CRF):
            module.reset_parameters()

    def _get_idx_tensors(self, device):
        cached = self._idx_cache.get(device)
        if cached is None:
            cached = (
                torch.tensor(self._bio_idx_list, dtype=torch.long, device=device),
                torch.tensor(self._asp_idx_list, dtype=torch.long, device=device),
                torch.tensor(self._sent_idx_list, dtype=torch.long, device=device),
            )
            self._idx_cache[device] = cached
        return cached

    def _get_weight_tensors(self, device):
        cached = self._weight_cache.get(device)
        if cached is None:
            jw = torch.tensor(self._joint_w_list, dtype=torch.float, device=device) if self._joint_w_list is not None else None
            sw = torch.tensor(self._sent_w_list, dtype=torch.float, device=device) if self._sent_w_list is not None else None
            cached = (jw, sw)
            self._weight_cache[device] = cached
        return cached

    def _compute_factored_logits(self, word_hidden):
        """Multi-sample dropout + cộng hợp logit từ 4 đầu phân loại."""
        joint = sum(self.joint_head(d(word_hidden)) for d in self.dropouts) / len(self.dropouts)
        bio = sum(self.bio_head(d(word_hidden)) for d in self.dropouts) / len(self.dropouts)
        asp = sum(self.aspect_head(d(word_hidden)) for d in self.dropouts) / len(self.dropouts)
        sent = sum(self.sentiment_head(d(word_hidden)) for d in self.dropouts) / len(self.dropouts)

        bio_idx, asp_idx, sent_idx = self._get_idx_tensors(word_hidden.device)
        emissions = (
            joint
            + bio[:, :, bio_idx]
            + asp[:, :, asp_idx]
            + sent[:, :, sent_idx]
        )
        return emissions, bio, asp, sent

    def _gather_word_positions(self, seq_out, labels=None, word_positions=None):
        B, _, _ = seq_out.shape
        device = seq_out.device
        if word_positions is not None:
            word_mask = word_positions >= 0
            safe_pos = word_positions.clamp(min=0)
            b_idx = torch.arange(B, device=device).unsqueeze(1)
            word_hidden = seq_out[b_idx, safe_pos]
            return word_hidden, word_mask, safe_pos, None

        pos_lists = [(labels[b] != -100).nonzero(as_tuple=True)[0] for b in range(B)]
        w_max = max((len(p) for p in pos_lists), default=0)
        if w_max == 0:
            return None, None, None, None
        safe_pos = torch.zeros((B, w_max), dtype=torch.long, device=device)
        word_mask = torch.zeros((B, w_max), dtype=torch.bool, device=device)
        for b, pos in enumerate(pos_lists):
            n = len(pos)
            if n > 0:
                safe_pos[b, :n] = pos
                word_mask[b, :n] = True
        b_idx = torch.arange(B, device=device).unsqueeze(1)
        word_hidden = seq_out[b_idx, safe_pos]
        word_labels = torch.where(word_mask, labels[b_idx, safe_pos], -100)
        return word_hidden, word_mask, safe_pos, word_labels

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        word_positions=None,
        **kwargs,
    ):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        seq_out = outputs.last_hidden_state
        B, L, _ = seq_out.shape

        word_hidden, word_mask, safe_pos, word_labels = self._gather_word_positions(
            seq_out, labels=labels, word_positions=word_positions
        )
        if word_hidden is None:
            zero_logits = torch.zeros((B, L, self.num_labels), device=seq_out.device, dtype=seq_out.dtype)
            zero_loss = seq_out.sum() * 0.0 if labels is not None else None
            return TokenClassifierOutput(loss=zero_loss, logits=zero_logits)

        emissions, bio_logits, asp_logits, sent_logits = self._compute_factored_logits(word_hidden)

        loss = None
        if word_labels is not None:
            # Lọc các câu có ít nhất 1 từ hợp lệ để tránh NaN ở CRF
            has_words = word_mask.any(dim=1)
            if has_words.any():
                crf_loss = self.crf(
                    emissions[has_words],
                    word_labels[has_words],
                    word_mask[has_words],
                )
            else:
                crf_loss = emissions.sum() * 0.0

            joint_w, sent_w = self._get_weight_tensors(emissions.device)
            focal_loss = focal_cross_entropy(
                emissions.view(-1, self.num_labels),
                word_labels.view(-1),
                weight=joint_w,
                gamma=self.focal_gamma,
            )

            bio_idx, asp_idx, sent_idx = self._get_idx_tensors(emissions.device)
            valid_lab = word_labels.clamp(min=0)
            bio_targets = torch.where(word_mask, bio_idx[valid_lab], -100)
            asp_targets = torch.where(word_mask, asp_idx[valid_lab], -100)
            sent_targets = torch.where(word_mask, sent_idx[valid_lab], -100)

            l_bio = focal_cross_entropy(bio_logits.view(-1, 3), bio_targets.view(-1), gamma=1.0)
            l_asp = focal_cross_entropy(
                asp_logits.view(-1, asp_logits.size(-1)), asp_targets.view(-1), gamma=1.0
            )
            l_sent = focal_cross_entropy(
                sent_logits.view(-1, sent_logits.size(-1)),
                sent_targets.view(-1),
                weight=sent_w,
                gamma=self.focal_gamma,
            )

            loss = (
                self.crf_loss_weight * crf_loss
                + self.focal_loss_weight * focal_loss
                + self.aux_loss_weight * (l_bio + l_asp + l_sent)
            )

        if word_positions is not None and labels is None:
            return TokenClassifierOutput(loss=None, logits=emissions)

        subword_logits = torch.zeros(
            (B, L, self.num_labels), device=emissions.device, dtype=torch.float32
        )
        b_idx = torch.arange(B, device=emissions.device).unsqueeze(1)
        emit_f = emissions.float()
        masked_emit = torch.where(word_mask.unsqueeze(-1), emit_f, torch.zeros_like(emit_f))
        subword_logits[b_idx, safe_pos] = masked_emit
        return TokenClassifierOutput(loss=loss, logits=subword_logits)

    @torch.no_grad()
    def decode_word_emissions(self, emissions, word_mask):
        """Giải mã Viterbi trên emission cấp từ `(B, W, C)`."""
        return self.crf.decode(emissions, word_mask)

    @torch.no_grad()
    def decode_from_subword_logits(self, subword_logits, label_ids):
        """Giải mã Viterbi từ mảng numpy/tensor `(N, L, C)` và `label_ids` `(N, L)`."""
        device = next(self.parameters()).device
        y_pred = []
        for logits_row, lab_row in zip(subword_logits, label_ids):
            mask = lab_row != -100
            if not mask.any():
                y_pred.append([])
                continue
            em = torch.as_tensor(logits_row[mask], dtype=torch.float, device=device).unsqueeze(0)
            w_mask = torch.ones((1, em.size(1)), dtype=torch.bool, device=device)
            path = self.crf.decode(em, w_mask)[0]
            y_pred.append([self.label_list[i] for i in path])
        return y_pred

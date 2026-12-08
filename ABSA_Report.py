"""Phần thuần Python (không cần torch/streamlit) của ứng dụng:
chuẩn hóa văn bản, làm mượt nhãn, thống kê, biểu đồ Plotly, bảng xuất file, đọc file CSV/Excel.
"""
import html
import io
import re
import unicodedata

import pandas as pd
import plotly.graph_objects as go

ASPECTS = ["Design", "General", "Material", "Price", "Service"]
ASPECT_VI = {
    "Design": "Thiết kế", "General": "Tổng quan", "Material": "Chất liệu",
    "Price": "Giá cả", "Service": "Dịch vụ",
}
SENTIMENTS = ["positive", "neutral", "negative"]
SENT_VI = {"positive": "Khen", "neutral": "Trung lập", "negative": "Chê"}

# Màu biểu đồ đã chạy qua validate_palette (3 màu, khác nhau khi mù màu và bình thường).
# Nền sáng: xanh / vàng hổ phách / đỏ. Nền tối: vàng không đạt ngưỡng CVD nên "Trung lập" dùng xám.
SENT_COLOR = {
    "light": {"positive": "#2e9e4f", "neutral": "#e0a81e", "negative": "#d94a4a"},
    "dark": {"positive": "#2e9e4f", "neutral": "#a8a8a0", "negative": "#d94a4a"},
}
SENT_BG = {"positive": "#c9ecd3", "neutral": "#fbecb8", "negative": "#f8cccc"}  # nền tô cụm (chữ luôn tối)

# ------------------------------------------------------------ chuẩn hóa ----
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF←-⇿☀-➿⬀-⯿︀-️​-‍﻿]+"
)
_COLON = re.compile(r"(?<=[^\W\d_]):\s*(?=[^\W\d_])")  # "chất liệu:tốt" -> "chất liệu tốt" (không đụng ":v", ":)")
_REPEAT = re.compile(r"([^\W\d_])\1{2,}")                # "đẹpppp" -> "đẹp" (không đụng số: 1000)
_SPACES = re.compile(r"\s+")

NORMALIZE_DEFAULTS = dict(nfc=True, colon=True, repeats=True, emoji=True, urls=True)


def normalize_text(text, nfc=True, colon=True, repeats=True, emoji=True, urls=True):
    if text is None or (isinstance(text, float) and text != text):
        return ""
    t = str(text)
    if nfc:
        t = unicodedata.normalize("NFC", t)
    if urls:
        t = _URL.sub(" ", t)
    if emoji:
        t = _EMOJI.sub(" ", t)
    if colon:
        t = _COLON.sub(" ", t)
    if repeats:
        t = _REPEAT.sub(r"\1", t)
    return _SPACES.sub(" ", t).strip()


# --------------------------------------------------------- làm mượt nhãn ----
_GAP_OK = re.compile(r"^[\s,.;:!?…\-–—()]*$")


def smooth_entities(entities, text):
    """1) Gộp hai cụm liền kề cùng khía cạnh và cảm xúc nếu chỉ cách nhau dấu câu/khoảng trắng.
    2) Bỏ nhãn Trung lập của một khía cạnh nếu cùng bình luận đã có Khen/Chê cho khía cạnh đó."""
    merged = []
    for e in sorted(entities, key=lambda x: x["start"]):
        if merged:
            p = merged[-1]
            if (p["aspect"], p["sentiment"]) == (e["aspect"], e["sentiment"]) and _GAP_OK.match(
                text[p["end"]:e["start"]]
            ):
                merged[-1] = {**p, "end": e["end"], "text": text[p["start"]:e["end"]],
                              "score": round((p["score"] + e["score"]) / 2, 4)}
                continue
        merged.append(dict(e))
    explicit = {e["aspect"] for e in merged if e["sentiment"] != "neutral"}
    return [e for e in merged if not (e["sentiment"] == "neutral" and e["aspect"] in explicit)]


def filter_entities(item, threshold=0.5, smooth=True, show_neutral=True):
    ents = [e for e in item["entities"] if e["score"] >= threshold and e["aspect"] in ASPECT_VI]
    if smooth:
        ents = smooth_entities(ents, item["norm"])
    if not show_neutral:
        ents = [e for e in ents if e["sentiment"] != "neutral"]
    return ents


# -------------------------------------------------------------- thống kê ----
def _pct(x, total):
    return round(100 * x / total, 1) if total else float("nan")


def build_view(items, threshold=0.5, smooth=True, show_neutral=True):
    """items: [{'row', 'orig', 'norm', 'entities'}]. Mỗi bình luận chỉ tính một lần cho mỗi cặp khía cạnh–cảm xúc."""
    sentiments = SENTIMENTS if show_neutral else ["positive", "negative"]
    cnt = {a: {s: 0 for s in SENTIMENTS} for a in ASPECTS}
    mention = {a: 0 for a in ASPECTS}
    phrase_rows, comment_rows, ents_per = [], [], []

    for it in items:
        ents = filter_entities(it, threshold, smooth, show_neutral)
        ents_per.append(ents)
        pairs = {(e["aspect"], e["sentiment"]) for e in ents}
        for a, s in pairs:
            cnt[a][s] += 1
        for a in {a for a, _ in pairs}:
            mention[a] += 1
        for e in ents:
            phrase_rows.append({
                "Dòng (trong file)": it["row"], "Cụm từ": e["text"],
                "Khía cạnh": ASPECT_VI[e["aspect"]], "Cảm xúc": SENT_VI[e["sentiment"]],
                "Điểm tin cậy": round(e["score"], 3), "Bình luận gốc": it["orig"],
            })
        row = {"Dòng (trong file)": it["row"], "Bình luận gốc": it["orig"], "Bình luận đã chuẩn hóa": it["norm"]}
        for a in ASPECTS:
            row[ASPECT_VI[a]] = ", ".join(SENT_VI[s] for s in SENTIMENTS if (a, s) in pairs)
        comment_rows.append(row)

    table_rows = {}
    for a in ASPECTS:
        total = sum(cnt[a][s] for s in sentiments)
        r = {"Số bình luận nhắc đến": mention[a]}
        for s in sentiments:
            r[SENT_VI[s]] = cnt[a][s]
        r["% Khen"] = _pct(cnt[a]["positive"], total)
        r["% Chê"] = _pct(cnt[a]["negative"], total)
        table_rows[ASPECT_VI[a]] = r
    table = pd.DataFrame.from_dict(table_rows, orient="index")
    table.index.name = "Khía cạnh"

    total_pairs = sum(cnt[a][s] for a in ASPECTS for s in sentiments)
    pos = sum(cnt[a]["positive"] for a in ASPECTS)
    neg = sum(cnt[a]["negative"] for a in ASPECTS)
    return {
        "sentiments": sentiments, "cnt": cnt, "mention": mention, "ents_per": ents_per,
        "n_comments": len(items), "n_with_aspect": sum(1 for e in ents_per if e),
        "total_pairs": total_pairs,
        "pct_positive": _pct(pos, total_pairs), "pct_negative": _pct(neg, total_pairs),
        "table": table,
        "phrases": pd.DataFrame(phrase_rows, columns=[
            "Dòng (trong file)", "Cụm từ", "Khía cạnh", "Cảm xúc", "Điểm tin cậy", "Bình luận gốc"]),
        "comments": pd.DataFrame(comment_rows),
    }


# --------------------------------------------------------------- biểu đồ ----
def _font_on(color):
    return "#1f2328" if color in ("#e0a81e", "#a8a8a0") else "#ffffff"


def bar_chart(view, mode="light"):
    """Cột ngang xếp chồng 100% theo khía cạnh (chỉ khía cạnh có dữ liệu)."""
    colors = SENT_COLOR[mode]
    aspects = [a for a in ASPECTS if sum(view["cnt"][a][s] for s in view["sentiments"]) > 0]
    if not aspects:
        return None
    labels = [f"{ASPECT_VI[a]} (n={view['mention'][a]})" for a in aspects]
    fig = go.Figure()
    for s in view["sentiments"]:
        pct = [_pct(view["cnt"][a][s], sum(view["cnt"][a][x] for x in view["sentiments"])) for a in aspects]
        fig.add_trace(go.Bar(
            name=SENT_VI[s], y=labels, x=pct, orientation="h",
            marker=dict(color=colors[s], line=dict(color="rgba(0,0,0,0)", width=0)),
            text=[f"{p:.0f}%" if p >= 7 else "" for p in pct], textposition="inside",
            insidetextanchor="middle", textfont=dict(color=_font_on(colors[s])),
            customdata=[view["cnt"][a][s] for a in aspects],
            hovertemplate="%{y}<br>" + SENT_VI[s] + ": %{x:.1f}% (%{customdata} bình luận)<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack", bargap=0.35, height=max(260, 62 * len(aspects) + 80),
        margin=dict(l=10, r=10, t=40, b=0),
        xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=True, gridcolor="rgba(128,128,128,0.2)", zeroline=False),
        yaxis=dict(autorange="reversed", showgrid=False, automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
    )
    return fig


def pie_chart(view, aspect_vi="Tất cả", mode="light"):
    colors = SENT_COLOR[mode]
    if aspect_vi == "Tất cả":
        vals = {s: sum(view["cnt"][a][s] for a in ASPECTS) for s in view["sentiments"]}
    else:
        a = next(k for k, v in ASPECT_VI.items() if v == aspect_vi)
        vals = {s: view["cnt"][a][s] for s in view["sentiments"]}
    if sum(vals.values()) == 0:
        return None
    fig = go.Figure(go.Pie(
        labels=[SENT_VI[s] for s in vals], values=list(vals.values()), hole=0.5, sort=False,
        marker=dict(colors=[colors[s] for s in vals], line=dict(color="rgba(0,0,0,0)", width=0)),
        texttemplate="%{label}<br>%{percent:.1%}", textposition="outside",  # ngoài lát: không bị xoay/chồng ở lát nhỏ
        hovertemplate="%{label}: %{value} bình luận (%{percent})<extra></extra>", showlegend=False,
    ))
    fig.update_layout(margin=dict(l=40, r=40, t=30, b=30), height=340)
    return fig


# ------------------------------------------------------------ tô màu cụm ----
def highlight_html(text, entities, low_score=0.0):
    """Tô nền theo cảm xúc (xanh/vàng/đỏ), nhãn nhỏ ghi khía cạnh · cảm xúc; cụm điểm thấp bị làm mờ kèm '?'."""
    out, pos = [], 0
    for e in sorted(entities, key=lambda x: x["start"]):
        if e["start"] < pos:
            continue
        out.append(html.escape(text[pos:e["start"]]))
        unsure = e.get("score", 1.0) < low_score
        label = f'{ASPECT_VI.get(e["aspect"], e["aspect"])} · {SENT_VI.get(e["sentiment"], e["sentiment"])}'
        if unsure:
            label += " ?"
        out.append(
            f'<mark style="background:{SENT_BG.get(e["sentiment"], "#e9ecef")};color:#1f2328;'
            f'padding:2px 5px;border-radius:4px;opacity:{0.55 if unsure else 1}">'
            f'{html.escape(text[e["start"]:e["end"]])}'
            f'<sub style="font-size:0.68em;color:#555;margin-left:4px">{html.escape(label)}</sub></mark>'
        )
        pos = e["end"]
    out.append(html.escape(text[pos:]))
    return '<div style="white-space:pre-wrap;line-height:2.2">' + "".join(out) + "</div>"


# ---------------------------------------------------------------- đọc file ----
KNOWN_COMMENT_COLS = {"comment", "review", "text", "bình luận", "binh luan", "nội dung", "noi dung",
                      "đánh giá", "danh gia", "nhận xét", "nhan xet"}


def read_table(data, name, has_header=True):
    """data: bytes của file. Trả về DataFrame; không có tiêu đề thì cột tên 'Cột 1', 'Cột 2'..."""
    header = 0 if has_header else None
    if name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data), header=header)
    else:
        text = None
        for enc in ("utf-8-sig", "utf-16", "cp1258"):
            try:
                text = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("Không đoán được bảng mã của file CSV (thử lưu lại bằng UTF-8).")
        first = text.splitlines()[0] if text else ""
        sep = "\t" if "\t" in first else (";" if ";" in first and "," not in first else ",")
        df = pd.read_csv(io.StringIO(text), header=header, sep=sep)
    df.columns = [str(c) for c in df.columns] if has_header else [f"Cột {i + 1}" for i in range(df.shape[1])]
    return df


def guess_comment_column(df):
    for c in df.columns:
        if str(c).strip().lower() in KNOWN_COMMENT_COLS:
            return c
    best, best_len = df.columns[0], -1.0
    for c in df.columns:
        s = df[c].dropna()
        if s.empty or pd.api.types.is_numeric_dtype(df[c]):
            continue
        length = s.astype(str).str.len().mean()
        if length > best_len:
            best, best_len = c, length
    return best


def clean_series(s):
    s = s.dropna().astype(str)
    return s[s.str.strip() != ""]


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")  # utf-8-sig để Excel mở không lỗi font

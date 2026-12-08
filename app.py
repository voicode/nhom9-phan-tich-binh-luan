"""Ứng dụng Streamlit: phân tích khía cạnh – cảm xúc của bình luận sản phẩm.

Chạy:  streamlit run app.py
"""
import time

import pandas as pd
import streamlit as st

from ABSA_Report import (
    ASPECT_VI, ASPECTS, NORMALIZE_DEFAULTS, SENT_BG, SENT_VI, SENTIMENTS,
    bar_chart, build_view, clean_series, guess_comment_column, highlight_html,
    normalize_text, pie_chart, read_table, smooth_entities, to_csv_bytes,
)
from huggingface_hub import snapshot_download
from Predict import AspectSentimentAnalyzer

st.set_page_config(page_title="Phân tích khía cạnh bình luận", page_icon="🔎", layout="wide")


def theme_mode():
    try:  # Streamlit mới biết giao diện đang sáng hay tối
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


@st.cache_resource(show_spinner="Đang nạp mô hình (lần đầu hơi lâu)...")
def load_analyzer():
    path = snapshot_download("voi0607/nhom9-phobert-absa", allow_patterns=["*.json", "*.safetensors", "vocab.txt", "bpe.codes"])
    return AspectSentimentAnalyzer(path)


@st.cache_data(show_spinner=False)
def cached_read(data, name, has_header):
    return read_table(data, name, has_header)


# ------------------------------------------------------------------ sidebar ----
with st.sidebar:
    st.header("Cấu hình")
    smooth = st.checkbox(
        "Làm mượt nhãn", value=True,
        help="Gộp các cụm liền kề cùng khía cạnh và cảm xúc (chỉ cách nhau dấu câu). "
             "Nếu một bình luận đã có Khen/Chê cho một khía cạnh thì bỏ nhãn Trung lập của khía cạnh đó.",
    )
    threshold = st.slider(
        "Ngưỡng tin cậy", 0.0, 1.0, 0.5, 0.05,
        help="Cụm có điểm thấp hơn ngưỡng bị loại khỏi thống kê (và hiện mờ kèm dấu ? ở tab một bình luận). "
             "Đổi ngưỡng không cần chạy lại mô hình.",
    )
    show_neutral = st.checkbox(
        "Hiện nhóm trung lập", value=True,
        help="Nhãn Trung lập học kém hơn Khen/Chê (ít dữ liệu), nên kết quả nhóm này kém tin cậy hơn.",
    )
    with st.expander("Chuẩn hóa văn bản"):
        st.caption("Áp dụng trước khi đưa vào mô hình. Mô hình được huấn luyện trên văn bản chưa chuẩn hóa; "
                   "nếu kết quả tệ đi, hãy thử tắt bớt các tùy chọn.")
        norm_opts = dict(
            nfc=st.checkbox("Chuẩn hóa Unicode (NFC)", NORMALIZE_DEFAULTS["nfc"],
                            help="Gộp dấu tiếng Việt viết rời thành ký tự dựng sẵn."),
            colon=st.checkbox("Tách tiền tố kiểu 'chất liệu:tốt'", NORMALIZE_DEFAULTS["colon"],
                              help="Thay dấu ':' giữa hai chữ bằng khoảng trắng (không đụng ':v', ':)')."),
            repeats=st.checkbox("Rút gọn chữ kéo dài (đẹppppp → đẹp)", NORMALIZE_DEFAULTS["repeats"]),
            emoji=st.checkbox("Bỏ emoji và ký tự lạ", NORMALIZE_DEFAULTS["emoji"]),
            urls=st.checkbox("Bỏ đường dẫn (URL)", NORMALIZE_DEFAULTS["urls"]),
        )
    st.markdown("**Chú giải màu**")
    st.markdown(
        " ".join(
            f'<span style="background:{SENT_BG[s]};color:#1f2328;padding:2px 10px;border-radius:4px">{SENT_VI[s]}</span>'
            for s in SENTIMENTS
        ),
        unsafe_allow_html=True,
    )

st.title("🔎 Phân tích khía cạnh bình luận")
st.caption("Tô màu từng cụm theo khía cạnh (thiết kế, tổng quan, chất liệu, giá cả, dịch vụ) "
           "và cảm xúc (khen / trung lập / chê).")

try:
    analyzer = load_analyzer()
except Exception as err:
    st.error(f"Không nạp được mô hình: {err}")
    st.stop()

tab1, tab2 = st.tabs(["Một bình luận", "Phân tích file"])

# ------------------------------------------------------------------- tab 1 ----
with tab1:
    text = st.text_area("Dán một bình luận", height=130,
                        placeholder="áo rất đẹp, đóng gói cẩn thận, giao hàng nhanh nhưng giá hơi cao")
    if st.button("Phân tích", type="primary", key="btn_one"):
        if not text.strip():
            st.warning("Hãy nhập bình luận.")
        else:
            norm = normalize_text(text, **norm_opts)
            ents = analyzer.analyze(norm)
            if smooth:
                ents = smooth_entities(ents, norm)
            if not show_neutral:
                ents = [e for e in ents if e["sentiment"] != "neutral"]
            if norm != text.strip():
                st.caption("Văn bản sau chuẩn hóa (đây là văn bản được tô màu bên dưới).")
            if ents:
                st.markdown(highlight_html(norm, ents, low_score=threshold), unsafe_allow_html=True)
                st.dataframe(
                    pd.DataFrame([{
                        "Cụm từ": e["text"], "Khía cạnh": ASPECT_VI[e["aspect"]],
                        "Cảm xúc": SENT_VI[e["sentiment"]], "Điểm tin cậy": e["score"],
                    } for e in ents]),
                    hide_index=True,
                )
                st.caption("Cụm hiện mờ kèm dấu ? có điểm tin cậy thấp hơn ngưỡng ở thanh bên.")
            else:
                st.info("Không tìm thấy khía cạnh nào trong bình luận này.")


# ------------------------------------------------------------------- tab 2 ----
def render_results(run):
    mode = theme_mode()
    view = build_view(run["items"], threshold, smooth, show_neutral)

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bình luận đã phân tích", view["n_comments"])
    c2.metric("Có nhắc đến khía cạnh", view["n_with_aspect"])
    c3.metric("Tỷ lệ khen", "–" if view["total_pairs"] == 0 else f'{view["pct_positive"]:.0f}%')
    c4.metric("Tỷ lệ chê", "–" if view["total_pairs"] == 0 else f'{view["pct_negative"]:.0f}%')
    st.caption(f'Mỗi bình luận chỉ được tính một lần cho mỗi cặp khía cạnh–cảm xúc. '
               f'Đã xử lý trong {run["seconds"]:.0f} giây.')

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Tỷ lệ khen / chê theo khía cạnh")
        fig = bar_chart(view, mode)
        if fig is None:
            st.info("Chưa nhận diện được khía cạnh nào ở ngưỡng hiện tại. Thử hạ ngưỡng tin cậy.")
        else:
            st.plotly_chart(fig, key="chart_bar")
    with right:
        st.subheader("Biểu đồ tròn")
        choice = st.selectbox("Khía cạnh", ["Tất cả"] + [ASPECT_VI[a] for a in ASPECTS],
                              key="pie_sel", label_visibility="collapsed")
        pie = pie_chart(view, choice, mode)
        if pie is None:
            st.info("Không có dữ liệu cho lựa chọn này.")
        else:
            st.plotly_chart(pie, key="chart_pie")

    st.dataframe(view["table"])
    st.caption("% tính trên tổng số lượt khen + trung lập + chê của khía cạnh đó (nếu đang hiện nhóm trung lập). "
               "Một bình luận vừa khen vừa chê cùng khía cạnh được tính ở cả hai nhóm.")

    st.subheader("Xem các bình luận cụ thể")
    a_col, s_col = st.columns(2)
    asp_vi = a_col.selectbox("Khía cạnh", [ASPECT_VI[a] for a in ASPECTS], key="dd_asp")
    sent_vi = s_col.selectbox("Cảm xúc", [SENT_VI[s] for s in view["sentiments"]], key="dd_sent")
    ph = view["phrases"]
    sub = ph[(ph["Khía cạnh"] == asp_vi) & (ph["Cảm xúc"] == sent_vi)]
    st.caption(f"{len(sub)} cụm từ (hiển thị tối đa 50)")
    st.dataframe(sub[["Cụm từ", "Bình luận gốc", "Điểm tin cậy"]].head(50), hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Tải kết quả theo bình luận (CSV)", to_csv_bytes(view["comments"]),
                       "ket_qua_theo_binh_luan.csv", "text/csv", key="dl_comments")
    d2.download_button("Tải danh sách cụm từ (CSV)", to_csv_bytes(view["phrases"]),
                       "danh_sach_cum_tu.csv", "text/csv", key="dl_phrases")


with tab2:
    up = st.file_uploader("Tải lên file CSV hoặc Excel chứa các bình luận", type=["csv", "xlsx", "xls"])
    if up is None:
        st.info("Chọn một file để bắt đầu. File chỉ cần có một cột chứa bình luận.")
    else:
        has_header = st.checkbox("File có dòng tiêu đề", value=True,
                                 help="Bỏ chọn nếu file chỉ có bình luận, không có dòng tiêu đề.")
        try:
            df = cached_read(up.getvalue(), up.name, has_header)
        except Exception as err:
            hint = ""
            if "Error tokenizing" in str(err):
                hint = ("\n\nCó thể bình luận chứa dấu phẩy nhưng không nằm trong dấu ngoặc kép. "
                        "Hãy lưu file bằng Excel (.xlsx) hoặc xuất lại CSV từ Excel/Google Sheets.")
            st.error(f"Không đọc được file: {err}{hint}")
            st.stop()
        if df.empty:
            st.warning("File không có dữ liệu.")
            st.stop()

        st.markdown(f"**Xem trước** ({len(df)} dòng, {df.shape[1]} cột)")
        st.dataframe(df.head(5))

        cols = list(df.columns)
        key_base = f"{up.name}_{has_header}"
        col = st.selectbox("Cột chứa bình luận", cols, index=cols.index(guess_comment_column(df)),
                           key=f"col_{key_base}", help="Chọn cột có nội dung bình luận.")
        series = clean_series(df[col])
        if series.empty:
            st.warning("Cột này không có bình luận nào.")
            st.stop()
        st.caption(f"Ví dụ nội dung cột này: “{series.iloc[0][:120]}”")

        n_valid = len(series)
        max_n = int(st.number_input(
            "Số bình luận tối đa cần phân tích", min_value=1, max_value=n_valid,
            value=min(n_valid, 1000), step=50, key=f"maxn_{key_base}_{col}",
            help="Phân tích các bình luận đầu tiên của file. Máy chỉ có CPU thì file lớn sẽ chạy chậm; "
                 "có thể thử số nhỏ trước.",
        ))

        with st.expander("Xem thử chuẩn hóa trên 3 dòng đầu"):
            head = series.head(3).tolist()
            st.dataframe(pd.DataFrame({"Gốc": head, "Sau chuẩn hóa": [normalize_text(t, **norm_opts) for t in head]}),
                         hide_index=True)

        sig = (up.name, has_header, col, max_n, tuple(sorted(norm_opts.items())))
        if st.button("Chạy phân tích", type="primary", key="btn_file"):
            sel = series.head(max_n)
            orig = sel.tolist()
            rows = [int(i) + (2 if has_header else 1) for i in sel.index]  # số dòng như trong Excel
            norm = [normalize_text(t, **norm_opts) for t in orig]
            results, t0 = [], time.perf_counter()
            bar = st.progress(0.0, text="Đang phân tích...")
            for i in range(0, len(norm), 32):
                results.extend(analyzer.analyze_many(norm[i : i + 32]))
                done = min(i + 32, len(norm))
                bar.progress(done / len(norm), text=f"Đã xử lý {done}/{len(norm)} bình luận")
            bar.empty()
            st.session_state["run"] = {
                "sig": sig, "file": up.name, "seconds": time.perf_counter() - t0,
                "items": [{"row": r, "orig": o, "norm": n, "entities": e}
                          for r, o, n, e in zip(rows, orig, norm, results)],
            }

        run = st.session_state.get("run")
        if run and run["file"] == up.name:
            if run["sig"] != sig:
                st.info("File, cột, số lượng hoặc tùy chọn chuẩn hóa đã đổi so với lần chạy gần nhất. "
                        "Bấm “Chạy phân tích” để áp dụng.")
            render_results(run)

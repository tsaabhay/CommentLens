"""Run from this folder with python -m streamlit run app.py."""
from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

import analysis as core
import views

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
st.set_page_config(page_title="CommentLens | YouTube analytics", layout="wide", page_icon="🎬")
st.html(ROOT / "style.css")


def input_tables():
    """Demo data and personal uploads are always separate."""
    heading, choice = st.columns([2, 1])
    heading.html(views.brand())
    mode = choice.radio("Data source", ["Demo", "My CSVs"], horizontal=True)
    if mode == "Demo":
        st.caption("CineMenace practice channel  ·  Fictional videos, comments and labels  ·  No account connected")
        videos = core.read_videos(DATA / "videos.csv")
        comments = core.read_comments(DATA / "comments.csv")
        return videos, comments, DATA / "history.csv", True

    with st.expander("Choose your CSV files", expanded=True):
        st.write("Upload a video table, a comment sample or both. Match the video IDs when using both.")
        left, right = st.columns(2)
        vfile = left.file_uploader("Video totals", type="csv")
        left.caption("video_id, title, views · optional likes and comment_count")
        cfile = right.file_uploader("Comment sample", type="csv")
        right.caption("video_id, comment · optional label")
        hfile = st.file_uploader("Optional prediction history", type="csv")
        st.caption("published, views_24h, views_7d · one row per completed upload")
        st.write("Use anonymous data you have permission to analyze. Use the examples below as templates.")
        for column, name in zip(st.columns(3), ["videos", "comments", "history"]):
            column.download_button(f"Example {name}", (DATA / f"{name}.csv").read_bytes(),
                                   file_name=f"{name}.csv", mime="text/csv", key=f"example_{name}")
    if not vfile and not cfile:
        if hfile:
            prediction_page(hfile, False)
        else:
            st.info("Choose at least one CSV above or select Demo to explore the practice channel.")
        st.stop()
    if cfile:
        comments = core.read_comments(cfile)
    else:
        comments = pd.DataFrame(columns=["video_id", "comment", "label"])
    if vfile:
        videos = core.read_videos(vfile)
    else:
        videos = comments[["video_id"]].drop_duplicates().copy()
        videos["title"] = videos.video_id
        if videos.empty:
            raise ValueError("Add at least one nonempty comment or upload a video table.")
    return videos, comments, hfile, False


def prediction_page(source, demo):
    st.subheader("Estimate seven-day views")
    st.write("Use the first 24 hours to estimate cumulative views by the end of day seven.")
    if source is None:
        st.info("Add a history CSV above to try this separate exercise. Use completed uploads only.")
        return
    if demo:
        st.caption("Separate practice dataset · 32 fictional older uploads · the video selector does not change this model")
    else:
        st.caption("Uses the complete history CSV independently of the selected videos.")
    try:
        history = core.read_history(source)
        first_day = st.number_input("Views in the first 24 hours", min_value=0, max_value=10**12,
                                    value=int(history.views_24h.median()), step=100)
        estimate, mae, baseline, test = core.forecast(history, first_day)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if not history.views_24h.min() <= first_day <= history.views_24h.max():
        st.warning("This input is outside the range of the historical examples. Extrapolation is unreliable.")
    left, middle, right = st.columns(3)
    left.metric("Estimated 7-day views", f"{estimate:,}")
    middle.metric("Regression MAE", f"{mae:,.0f}")
    right.metric("Simple baseline MAE", f"{baseline:,.0f}")
    st.caption(f"Mean absolute error (MAE) is the average miss in views on {len(test)} later uploads. Lower is better.")
    st.line_chart(test.set_index("published")[["views_7d", "prediction", "baseline"]],
                  x_label="Publication date", y_label="Seven-day views")
    with st.expander("How the estimate is checked"):
        st.write("Linear regression fits a line from first-day to seven-day views. The baseline multiplies first-day views by the median growth factor of older uploads with positive first-day views.")
        st.write("The latest quarter of rows is held out by date. Training includes only videos whose seven-day results would have been available by the first test upload. The displayed estimate then refits the regression on all completed history.")
        st.write("This small exercise ignores topic, format and seasonality. Treat the output as a rough experiment.")
        st.dataframe(test, hide_index=True, width="stretch")


def overview_page(report, comments):
    st.html(views.overview(report, comments))
    if "views" in report:
        st.caption("Engagement uses total likes and comments divided by views. Zero views or missing columns leave the rate undefined. Sentiment uses only the supplied text sample.")
    if len(comments):
        topics = core.topic_summary(comments)
        if len(topics):
            st.subheader("Experiments to try")
            st.caption("Keyword matches ranked by negative mentions. Read the actual comments before changing your edit.")
            st.html(views.recommendations(topics))
    st.subheader("Video comparison")
    st.dataframe(report.round(2), hide_index=True, width="stretch")
    st.download_button("Download video report", core.spreadsheet_csv(report.round(2)),
                       "video_report.csv", "text/csv", type="primary")


def comments_page(comments):
    st.subheader("Explore the comments")
    if comments.empty:
        st.info("No comment text in this selection. You can still score your own sentence below.")
    else:
        left, middle, right = st.columns([1, 1, 1.4])
        sentiment = left.selectbox("Sentiment", ["All sentiments"] + core.LABELS)
        topic = middle.selectbox("Topic", ["All topics"] + list(core.TOPICS))
        query = right.text_input("Search by word or phrase", placeholder="Try music or captions")
        filtered = comments.copy()
        if sentiment in core.LABELS:
            filtered = filtered[filtered.sentiment == sentiment]
        if topic in core.TOPICS:
            pattern = re.compile(core.TOPICS[topic][0], re.I)
            filtered = filtered.loc[filtered.comment.map(lambda s: bool(pattern.search(s))).astype(bool)]
        filtered = filtered[filtered.comment.str.contains(query.strip(), case=False, regex=False)]
        st.caption(f"{len(filtered):,} of {len(comments):,} comments · filter changes apply to this table and its download")
        cols = ["comment", "sentiment", "score", "video_id"]
        if comments.label.ne("").any():
            cols.append("label")
        st.dataframe(filtered[cols], hide_index=True, width="stretch",
                     column_config={"comment": st.column_config.TextColumn("Comment", width="large")})
        st.download_button("Download filtered comments", core.spreadsheet_csv(filtered[cols]),
                           "scored_comments.csv", "text/csv", disabled=filtered.empty)
    st.subheader("Try a sentence")
    text = st.text_input("Your comment", "I love the ending!", max_chars=2000)
    if text.strip():
        score, label = core.predict_comment(text.strip())
        st.write(f"**{label}**  ·  Compound score **{score:.4f}**")
    st.caption("VADER scores English tone from −1 to +1. Positive starts at 0.05, negative at −0.05 and below. The score is not a confidence level.")


def check_page(comments, demo):
    st.subheader("Check the sentiment labels")
    st.write("VADER uses an English word list and rules. It can miss sarcasm, Hinglish, slang and mixed opinions.")
    labeled = comments[comments.label.isin(core.LABELS)]
    if labeled.empty:
        st.info("Add a label column to comments.csv and manually label some comments Positive, Neutral or Negative.")
        return
    truth, guess = labeled.label, labeled.sentiment
    a, b, c = st.columns(3)
    a.metric("Reference labels", f"{len(truth):,}")
    b.metric("Agreement", f"{accuracy_score(truth, guess):.1%}")
    c.metric("Macro F1", f"{f1_score(truth, guess, labels=core.LABELS, average='macro', zero_division=0):.3f}")
    if demo:
        st.caption("Practice labels illustrate evaluation. These numbers cannot establish accuracy on a real channel.")
    st.caption("Each row is a reference label and each column is a prediction. Macro F1 averages the three class F1 scores, using zero for an absent class.")
    matrix = pd.crosstab(truth, guess).reindex(index=core.LABELS, columns=core.LABELS, fill_value=0)
    st.dataframe(matrix, width="stretch")
    st.subheader(f"Disagreements ({(truth != guess).sum()})")
    st.dataframe(labeled.loc[truth != guess, ["video_id", "comment", "label", "sentiment", "score"]],
                 hide_index=True, width="stretch")


def main():
    try:
        videos, raw, history, demo = input_tables()
        comments = core.score_comments(raw)
        report = core.summarize(videos, comments)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    names = videos.set_index("video_id").title.to_dict()
    chosen = st.multiselect("Videos", options=list(names),
                            format_func=lambda i: f"{names[i]} · {i}",
                            placeholder="All videos · select one or more to compare")
    if chosen:
        comments = comments[comments.video_id.isin(chosen)]
        report = report[report.video_id.isin(chosen)]

    summary, explorer, checks, forecast = st.tabs(["Overview", "Comments", "Model check", "View prediction"])
    with summary:
        overview_page(report, comments)
    with explorer:
        comments_page(comments)
    with checks:
        check_page(comments, demo)
    with forecast:
        prediction_page(history, demo)


if __name__ == "__main__":
    main()

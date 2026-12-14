"""Data cleaning, sentiment, video summaries and a small regression exercise."""
import re
from functools import lru_cache

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ["Positive", "Neutral", "Negative"]
# A comment can match several topics. Each is counted once per comment.
TOPICS = {
    "Audio": (r"\b(music|song|sound|audio|volume|loud|headphones|mix)\b",
              "Compare two versions of the same clip with different music levels."),
    "Captions": (r"\b(captions?|subtitles?|font|text|read)\b",
                 "Test larger captions and give the last line more time on screen."),
    "Editing": (r"\b(edit|editing|cuts?|zoom|sync|timing|transition|slow motion)\b",
                "Show the original moment and the edited version side by side."),
    "Ending": (r"\b(ending|twist|spoilers?|final|last)\b",
               "Try a new ending and ask viewers which version they prefer."),
    "More episodes": (r"\b(part (2|two)|more|series|another one|next episode)\b",
                      "Make a follow-up that answers a recurring viewer question."),
    "Movie source": (r"\b(what movie|which movie|where can i watch|who plays|which scene|who is the actor)\b",
                     "Add the movie title to the description or a pinned comment."),
}
ALIASES = {
    "content": "video_id", "video": "video_id", "video_title": "title",
    "comments": "comment_count", "comments_added": "comment_count",
    "text": "comment", "comment_text": "comment", "sentiment_label": "label",
}

def read_table(source, required):
    """Accept a local path or a Streamlit upload. Keep IDs such as 001 intact."""
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        df = pd.read_csv(source, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Use a UTF-8 CSV with a header and commas between columns.") from exc
    df.columns = [re.sub(r"[\s-]+", "_", c.strip().lower()) for c in df.columns]
    df = df.rename(columns=ALIASES)
    if df.columns.duplicated().any():
        raise ValueError("Two headers mean the same thing. Keep one of each field.")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df

def counts(df, names):
    for name in names:
        if name not in df:
            continue
        s = df[name]
        valid = s.str.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.0+)?")
        if not valid.all():
            raise ValueError(f"{name} needs nonnegative whole numbers. Remove an unused optional column.")
        n = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
        if n.isna().any() or (n > 10**13).any():
            raise ValueError(f"Check the size of the counts in {name}.")
        df[name] = n.astype("int64")
    return df

def read_videos(source):
    df = read_table(source, ["video_id", "title", "views"])
    df = df.loc[~df.video_id.str.lower().isin(["total", "totals"])].copy()
    if df.empty or df.video_id.eq("").any() or df.title.eq("").any():
        raise ValueError("Each video needs a video_id and a title.")
    if df.video_id.duplicated().any():
        raise ValueError("Use one row per video_id. Choose a per-video report, not a daily report.")
    df = counts(df, ["views", "likes", "comment_count"])
    return df[[c for c in ["video_id", "title", "views", "likes", "comment_count"] if c in df]]

def read_comments(source):
    df = read_table(source, ["video_id", "comment"])
    df["comment"] = df.comment.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.loc[df.comment.ne("")].copy()
    if df.video_id.eq("").any():
        raise ValueError("Give every nonempty comment a video_id.")
    if "label" in df:
        df["label"] = df.label.str.title()
        if not df.label.isin(LABELS + [""]).all():
            raise ValueError("Use Positive, Neutral, Negative or a blank in the label column.")
    else:
        df["label"] = ""
    if len(df) > 20000 or df.comment.str.len().gt(5000).any():
        raise ValueError("For this demo use up to 20,000 comments with at most 5,000 characters each.")
    return df[["video_id", "comment", "label"]].reset_index(drop=True)

@lru_cache(maxsize=1)
def analyzer():
    return SentimentIntensityAnalyzer()

def classify(score):
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"

def predict_comment(text):
    score = analyzer().polarity_scores(text)["compound"]
    return score, classify(score)

def score_comments(df):
    result = df.copy()
    result["score"] = [predict_comment(t)[0] for t in result.comment]
    result["sentiment"] = result.score.map(classify)
    return result

def summarize(videos, comments):
    """Count sampled text separately from the video's total comment count."""
    unknown = set(comments.video_id) - set(videos.video_id)
    if unknown:
        raise ValueError(f"{len(unknown)} video IDs in the comments file are missing from the video table.")
    result = videos.copy()
    if {"likes", "comment_count", "views"}.issubset(result):
        denominator = result.views.replace(0, float("nan"))
        result["engagement_pct"] = (100 * (result.likes + result.comment_count) / denominator).round(2)
    table = pd.crosstab(comments.video_id, comments.sentiment).reindex(columns=LABELS, fill_value=0)
    result = result.join(table, on="video_id")
    result[LABELS] = result[LABELS].fillna(0).astype(int)
    result["sample_size"] = result[LABELS].sum(axis=1)
    denominator = result.sample_size.replace(0, float("nan"))
    result["positive_pct"] = (100 * result.Positive / denominator).round(2)
    return result

def topic_summary(comments):
    rows = []
    for name, (pattern, idea) in TOPICS.items():
        expression = re.compile(pattern, re.I)
        mask = comments.comment.map(lambda text: bool(expression.search(text))).astype(bool)
        matched = comments.loc[mask]
        if len(matched):
            rows.append(dict(topic=name, mentions=len(matched),
                             negative=int(matched.sentiment.eq("Negative").sum()), idea=idea))
    return pd.DataFrame(rows, columns=["topic", "mentions", "negative", "idea"]).sort_values(
        ["mentions", "negative"], ascending=False, ignore_index=True)

def spreadsheet_csv(df):
    """Prefix formula-like text when exporting to spreadsheet software."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]):
        out[col] = out[col].map(lambda x: "'" + x if isinstance(x, str) and
                               x.lstrip().startswith(("=", "+", "-", "@")) else x)
    return out.to_csv(index=False).encode("utf-8-sig")

def read_history(source):
    df = read_table(source, ["published", "views_24h", "views_7d"])
    df = counts(df, ["views_24h", "views_7d"])
    df["published"] = pd.to_datetime(df.published, format="%Y-%m-%d", errors="coerce")
    if df.published.isna().any() or (df.views_7d < df.views_24h).any():
        raise ValueError("Use YYYY-MM-DD dates and cumulative seven-day views ≥ first-day views.")
    if len(df) < 12:
        raise ValueError("Use 12 or more completed uploads for the regression exercise.")
    return df.sort_values("published").reset_index(drop=True)

def forecast(history, first_day):
    """Test on the newest quarter, then refit on all completed history."""
    cutoff = history.iloc[int(len(history) * .75)].published
    # Only use labels that would have been known before the first test upload.
    train = history[history.published + pd.Timedelta(days=7) <= cutoff]
    test = history[history.published >= cutoff].copy()
    if len(train) < 6 or train.views_24h.nunique() < 2:
        raise ValueError("Spread uploads over more dates and vary the 24-hour counts.")
    x = ["views_24h"]
    model = LinearRegression().fit(train[x], train.views_7d)
    test["prediction"] = model.predict(test[x]).clip(min=test.views_24h.to_numpy()).round().astype(int)
    # Simple comparison: multiply by the median growth factor from earlier videos.
    ratios = train.views_7d / train.views_24h.replace(0, float("nan"))
    test["baseline"] = (test.views_24h * ratios.median()).round().astype(int)
    error = mean_absolute_error(test.views_7d, test.prediction)
    simple_error = mean_absolute_error(test.views_7d, test.baseline)
    model.fit(history[x], history.views_7d)
    estimate = model.predict(pd.DataFrame({"views_24h": [first_day]}))[0]
    return max(first_day, round(estimate)), error, simple_error, test

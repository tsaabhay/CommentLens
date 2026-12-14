"""Small HTML charts. User-supplied video names are escaped before rendering."""
from html import escape


from analysis import LABELS


def brand():
    return """<div class="lens"><div class="identity">
    <div class="mark"><i style="height:13px"></i><i style="height:25px"></i>
    <i style="height:19px"></i><i style="height:9px"></i></div>
    <div><div class="brand">CommentLens</div>
    <div class="meta">YouTube analytics &amp; sentiment analysis</div></div></div></div>"""


def cards(items):
    body = ""
    for title, value, detail in items:
        body += f"""<div class="panel"><div class="eyebrow">{title}</div>
                    <div class="big">{value}</div><div class="stat">{detail}</div></div>"""
    return f'<div class="lens"><div class="stats">{body}</div></div>'


def overview(report, comments):
    has_stats = "views" in report
    n = len(comments)
    totals = comments.sentiment.value_counts().reindex(LABELS, fill_value=0)
    pct = (totals * 100 / n) if n else totals
    if has_stats:
        views = int(report.views.sum())
        items = [("Views", f"{views:,}", f"{len(report):,} selected videos" if len(report) > 1 else "1 selected video")]
        for field, name in [("likes", "Likes"), ("comment_count", "Comments")]:
            if field in report:
                items.append((name, f"{report[field].sum():,}", "Video totals"))
        if "engagement_pct" in report and views and report.views.gt(0).all():
            rate = 100 * (report.likes.sum() + report.comment_count.sum()) / views
            items.append(("Engagement", f"{rate:.2f}%", "Likes + comments per 100 views"))
        if len(items) < 4:
            items.append(("Text sample", f"{n:,}", "Comments analyzed"))
        if len(items) < 4:
            items.append(("Positive", f"{pct.iloc[0]:.1f}%" if n else "—", "Of sampled comments"))
        sort_on, title = "views", "Views by video"
    else:
        items = [("Text sample", f"{n:,}", f"{len(report):,} video IDs")]
        items += [(label, f"{totals[label]:,}", "Sampled comments") for label in LABELS]
        sort_on, title = "sample_size", "Sampled comments by video"

    top = report.nlargest(8, sort_on)
    largest = max(top[sort_on].max(), 1)
    rows = ""
    for _, row in top.iterrows():
        value = row[sort_on]
        name = escape(str(row.title))
        rows += f"""<div class="row"><div class="name" title="{name}">{name}</div>
                <div class="track"><div class="fill" style="width:{100 * value / largest:.3f}%"></div></div>
                <strong>{value:,}</strong></div>"""
    subtitle = "Top eight in the selection" if len(report) > 8 else "Highest to lowest"
    left = f"""<div class="panel"><div class="title">{title}</div>
              <div class="meta">{subtitle}</div><div>{rows}</div></div>"""

    right = '<div class="panel"><div class="title">Comment sentiment</div>'
    if n:
        right += f'<div class="meta">VADER predictions on {n:,} sampled comments</div>'
        start, stops, legend = 0, [], ""
        for label, color in zip(LABELS, ["#0D8876", "#8996AB", "#DF604D"]):
            end = start + pct[label]
            stops.append(f"{color} {start:.4f}% {end:.4f}%")
            start = end
            legend += f"""<div class="legend"><i style="background:{color}"></i>
                    {label}<b>{totals[label]:,}</b><span>{pct[label]:.1f}%</span></div>"""
        right += f"""<div class="donut" style="background:conic-gradient({', '.join(stops)})">
                    <div class="hole"><b>{pct['Positive']:.1f}%</b>
                    <div class="meta">positive</div></div></div>{legend}"""
    else:
        right += '<div class="meta">No sampled comments for this selection. Add a comments CSV with matching video IDs to see sentiment.</div>'
    result = cards(items) + f'<div class="lens"><div class="grid">{left}{right}</div></div>'
    if len(report) > 1 and "engagement_pct" in report and report.engagement_pct.notna().any():
        first = top.iloc[0]
        best = report.nlargest(1, "engagement_pct").iloc[0]
        note = (f'<b>{escape(str(first.title))}</b> leads on views ({first.views:,}). '
                f'The highest engagement rate is <b>{best.engagement_pct:.2f}%</b> '
                f'for <b>{escape(str(best.title))}</b>.')
        result += f'<div class="note">{note}</div>'
    return result + "</div>"


def recommendations(topics):
    content = ""
    for row in topics.sort_values(["negative", "mentions"], ascending=False).head(3).itertuples():
        content += f"""<div class="panel"><div class="title">{row.topic}</div>
                    <div class="meta">{row.mentions} mentions · {row.negative} flagged negative</div>
                    <div class="advice">{row.idea}</div></div>"""
    return '<div class="lens"><div class="topics">' + content + '</div></div>'

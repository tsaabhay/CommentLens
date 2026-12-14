"""Run from the project root with python -m unittest discover -s tests -v."""
import unittest
from io import StringIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import analysis as a
import views

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class AnalyticsTests(unittest.TestCase):
    def test_demo_totals(self):
        v = a.read_videos(DATA / "videos.csv")
        c = a.score_comments(a.read_comments(DATA / "comments.csv"))
        r = a.summarize(v, c)
        self.assertEqual(r.views.sum(), 352500)
        self.assertEqual(r.sample_size.sum(), 120)
        self.assertEqual(r.comment_count.sum(), 2152)
        self.assertEqual(r[a.LABELS].sum().tolist(), [64, 34, 22])
        self.assertEqual((c.sentiment == c.label).sum(), 108)
        self.assertEqual(r.loc[r.engagement_pct.idxmax(), "video_id"], "v08")
        self.assertEqual(r.engagement_pct.max(), 10.08)
        topic = a.topic_summary(c).set_index("topic")
        self.assertEqual(topic.loc["Audio", "negative"], 9)

    def test_thresholds(self):
        for score, label in [(0.05, "Positive"), (-0.05, "Negative"), (0.0499, "Neutral"),
                             (-0.0499, "Neutral"), (0, "Neutral")]:
            self.assertEqual(a.classify(score), label)

    def test_english_studio_headers(self):
        v = a.read_videos(StringIO('Content,Video title,Views,Likes,Comments added\n'
                                   'Total,,1200,16,2\n001,Short,"1,200",16,2\n'))
        self.assertEqual(v.iloc[0].video_id, "001")
        self.assertEqual(v.iloc[0].views, 1200)
        self.assertEqual(len(v), 1)

    def test_unscored_missing_zero(self):
        v = a.read_videos(StringIO("video_id,title,views,likes,comment_count\nA,Short,0,0,0\n"))
        c = a.score_comments(a.read_comments(StringIO("video_id,comment\nA,   \n")))
        r = a.summarize(v, c)
        self.assertTrue(pd.isna(r.iloc[0].engagement_pct))
        self.assertTrue(pd.isna(r.iloc[0].positive_pct))
        self.assertIn("No sampled comments", views.overview(r, c))

    def test_repeated_feedback_and_escaping(self):
        c = a.score_comments(a.read_comments(StringIO("video_id,comment\nA,Great!!\nA,Great!!\n")))
        v = a.read_videos(StringIO("video_id,title,views\nA,<script>,10\n"))
        r = a.summarize(v, c)
        self.assertEqual(r.iloc[0].sample_size, 2)
        self.assertNotIn("engagement_pct", r)
        self.assertIn("&lt;script&gt;", views.overview(r, c))
        self.assertIn("'=1+1", a.spreadsheet_csv(pd.DataFrame({"comment": ["=1+1"]})).decode())

    def test_comments_only(self):
        c = a.score_comments(a.read_comments(StringIO("video_id,comment\nv1,Great!!\n")))
        v = pd.DataFrame({"video_id": ["v1"], "title": ["v1"]})
        r = a.summarize(v, c)
        self.assertIn("Sampled comments by video", views.overview(r, c))
        self.assertNotIn("views", r)

    def test_missing_bad_or_duplicate_values(self):
        for csv in ["video_id,views\nA,2\n", "video_id,title,views\nA,Test,-1\n",
                    "video_id,title,views\nA,Test,2\nA,Test,2\n", 'video_id,title,views\nA,Test,"1,5"\n']:
            with self.assertRaises(ValueError):
                a.read_videos(StringIO(csv))
        v = a.read_videos(StringIO("video_id,title,views\nA,Demo,12\n"))
        c = a.score_comments(a.read_comments(StringIO("video_id,comment\nB,Hello\n")))
        with self.assertRaisesRegex(ValueError, "missing"):
            a.summarize(v, c)

    def test_prediction(self):
        h = a.read_history(DATA / "history.csv")
        prediction, error, simple, test = a.forecast(h, 8000)
        self.assertGreaterEqual(prediction, 8000)
        self.assertEqual(len(test), 8)
        self.assertAlmostEqual(error, 2088, delta=1)
        self.assertGreater(simple, 0)
        altered = h.copy()
        altered.loc[test.index, "views_7d"] += 1000
        after = a.forecast(altered, 8000)[3]
        self.assertTrue(after.prediction.equals(test.prediction))
        self.assertTrue(after.baseline.equals(test.baseline))

    def test_streamlit_filters(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "120")
        app.selectbox[0].select("Negative").run()
        app.selectbox[1].select("Audio").run()
        self.assertTrue(any("9 of 120" in item.value for item in app.caption))
        app.multiselect[0].set_value(["v08"]).run()
        self.assertEqual(app.metric[0].value, "15")
        app.text_input[0].set_value("no such phrase").run()
        self.assertTrue(any("0 of 15" in item.value for item in app.caption))
        app.radio[0].set_value("My CSVs").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)


if __name__ == "__main__":
    unittest.main()

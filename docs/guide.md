# CommentLens

**YouTube analytics & sentiment analyzer**  
A second-year AI and Data Science project in Python.

**Does the most viewed Short get the strongest audience response?** Compare engagement rates, read a sample of feedback, check a sentiment classifier and propose one editing experiment. The example channel is fictional. There is no account connection, API key or automatic comment collection.

## 1. Start in Google Colab

1. Extract the ZIP. Find **CommentLens.ipynb** in the project folder.
2. Open [Google Colab](https://colab.research.google.com/). Choose **File → Upload notebook** and select the notebook.
3. Leave **use_my_csv** set to **False**. The practice data is embedded in the notebook.
4. Use **Shift + Enter** to run each code cell, starting at the top. Read the checkpoint after each section. **Runtime → Run all** runs the full demonstration.
5. In step 5, change the example sentence to **I hate the loud music!** and rerun the cell. What changes?
6. Open the Files panel on the left after step 11. Download the two CSV results if you want to keep them.

The notebook can run independently. You can complete it before installing anything on your computer. The optional local dashboard uses the same practice tables.

## 2. Understand the project one part at a time

| Session | What you build | Check your work |
| --- | --- | --- |
| 1 · Data | Load two CSVs using pandas, remove blank text and check IDs. | 8 videos and 120 sampled comments |
| 2 · Analytics | Calculate engagement and rank videos. | 352,500 views across the eight videos |
| 3 · NLP | Score text using VADER and group results by video. | 64 positive, 34 neutral and 22 negative predictions |
| 4 · SQL and charts | Create a bar chart, group by video and join two tables in SQLite. | The join leaves 352,500 total views after aggregation. |
| 5 · Topics | Find recurring keywords and check examples by hand. | 9 of 21 audio mentions have a negative prediction. |
| 6 · ML | Compare VADER with a majority guess and a classifier trained on TF-IDF features. | Train on 90 examples and test on the remaining 30 from two different videos. |
| 7 · Demo | Start Streamlit, select videos, filter comments and export a report. | Try the short presentation in section 6. |

**Why two tables?** One video can receive many comments. Adding views after a raw join would count each video's views once per comment. Aggregate the comments first and join one row per video. This keeps the total accurate.

**The metric**  
Engagement (%) = 100 × (likes + total video comments) / views. This is our project definition. For the overall value, add each count across videos before dividing. For zero views the per-video rate is undefined. Example for *If villains had group chats* → 100 × (2,710 + 265) / 29,500 = 10.08%.

**The sample**  
The video totals contain 2,152 comments. We supplied the text of only 120 fictional comments, 15 per video. A positive share describes this sample. It cannot estimate the percentage of happy viewers.

## 3. Run the dashboard on your computer

Use Python 3.11 or 3.12. The project was tested with Python 3.12. An internet connection is needed to install packages. The local demo then runs without YouTube access.

### Windows with VS Code

1. Open the extracted folder containing **app.py** and **requirements.txt** in VS Code.
2. Choose **Terminal → New Terminal**.
3. Run these lines one at a time.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If you have Python 3.11, change the first line to **py -3.11 -m venv .venv**. If the Python launcher is unavailable and **python --version** shows a supported version, use **python -m venv .venv**.

4. Open the local URL printed in the terminal, usually [http://127.0.0.1:8501](http://127.0.0.1:8501).
5. Press **Ctrl + C** in the terminal to stop. On your next run, use only the last command.

### macOS or Linux

Run these commands from the project folder with a supported Python 3 installation.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## 4. Analyze your own videos

**Video stats.** Open [YouTube Studio](https://studio.youtube.com/). Find **Insights** or **Analytics**, open **Advanced Mode** or **See more**, choose a per-video report for a consistent period and use **Export current view**. If the export is zipped, extract it and choose the per-video CSV. Look for a video ID and title on each row. A daily chart table will not work here. [Official export instructions](https://support.google.com/youtube/answer/9717005?hl=en)

**Comment text.** Prepare a separate sample of comments you have permission to analyze. Use matching video IDs. You can paste a small sample into a spreadsheet and save it as CSV UTF-8. The count in a video report does not provide the text of those comments. Use the same time window, remove names and personal details, and avoid selecting only popular or positive feedback.

**Dashboard.** Select **My CSVs**. Upload either table or both. With only comment text you can analyze tone. With only video totals you can compare performance. Upload both for the complete report. Clear any previous filters before comparing new datasets. Use the example CSV buttons to download templates.

**Notebook.** Use the exact filenames and standard headers below, with both video metrics included. Change **use_my_csv** to **True** and rerun from step 2. Select both files together. Colab processes uploads in its own runtime. Use the local dashboard for data you want to keep on your computer.

### videos.csv

```csv
video_id,title,views,likes,comment_count
clip01,The last joke,1000,80,20
clip02,Movie quiz,1500,75,30
```

The dashboard recognizes common English headers including **Content**, **Video title**, **Views**, **Likes**, and **Comments** or **Comments added**. Rename other headers to the example names. Likes and comment_count are optional in the dashboard, and both are needed for engagement. Use nonnegative whole counts. If your report contains a Total row, remove it before notebook use. Give each video a unique ID.

### comments.csv

```csv
video_id,comment,label
clip01,I loved the ending!,Positive
clip01,What movie is this?,Neutral
clip02,The music is annoying.,Negative
clip02,"Great, another spoiler.",Negative
```

The label column is optional. It should contain your own reference judgment. Leave it blank for comments you have not reviewed. Put quotation marks around fields containing commas. Repeated text is kept because different people can post the same words. The app accepts at most 20,000 comment rows and up to 5,000 characters per comment. Exported spreadsheet text starting with a formula character receives a leading apostrophe.

### Optional history.csv

The dashboard has a separate **View prediction** exercise. Supply at least 12 completed uploads with publication dates spread across several weeks. Each line is one video. The first two examples below show the format. The full template includes 32 fictional weekly uploads.

```csv
published,views_24h,views_7d
2026-01-04,2800,7400
2026-01-11,4700,10100
```

Use cumulative first-day and first-week counts from the same video. The app uses a date cutoff near the newest quarter. A training video needs a complete seven-day observation before the test period. The example has 24 training videos and 8 later test videos. A linear model misses by 2,088 views on average, compared with 2,101 for a simple median growth multiplier. A 13-view difference on eight fictional examples offers little evidence of a real improvement. The displayed forecast refits on all completed history. A forecast is an exercise, never a promise about reach.

## 5. Explain and evaluate the AI

- **VADER** scores the text using a word dictionary and rules for cues such as emphasis and negation. At or above +0.05 the compound score is positive. At or below −0.05 it is negative. Everything in between is neutral.
- **TF-IDF** gives words and two-word phrases numerical weights based on how common they are within and across training comments. Logistic regression learns how these weights relate to the three labels.
- **Accuracy** is the fraction of labels predicted correctly. **Macro F1** gives all three classes equal weight and considers precision and recall. Missing classes receive a zero in this exercise.
- **Test split** uses separate video IDs. The feature vocabulary is learned only on training comments. The example data is small and purposely written for learning.

| Method | Correct on the same 30 held-out examples | Macro F1 |
| --- | ---: | ---: |
| Always pick the most frequent training class | 18 | 0.250 |
| VADER | 27 | 0.884 |
| TF-IDF with logistic regression | 24 | 0.758 |

The dashboard uses VADER. **Model check** evaluates all labeled comments currently selected, so it uses 120 examples by default. The notebook's classifier comparison uses only the 30 test examples. Avoid using this practice result as a claim about a real channel.

**Improve the project yourself**  
Label previously unseen comments before running the model. Ask a classmate to label some independently. Discuss disagreements. Compare errors separately for English, Hinglish and sarcasm. Add a seventh topic called Humor in the notebook and in the TOPICS dictionary in analysis.py. Check whether the word “joke” always signals a positive reaction.

## 6. Give a 90-second college demo

1. **Overview** · “I am checking whether the video with the most views also receives the strongest response. These sample numbers are fictional.”
2. Compare *Movie logic in 15 seconds* and *If villains had group chats*. The former leads with 81,000 views, while the latter has the highest engagement rate at 10.08%. Each has 15 sampled comments.
3. Clear the video selection. Go to **Comments**. Select **Negative** and **Audio**. Read two complaints. Explain why lowering the music is a reasonable experiment.
4. Open **Model check**. Find “Thanks for the spoiler, genius.” Explain why the rule-based scorer misses sarcasm.
5. Return to **Overview** and download the report. Finish with one improvement you implemented yourself or one experiment you intend to run.

## 7. Find the source code and check it

| File | Purpose |
| --- | --- |
| CommentLens.ipynb | Standalone guided notebook with worked outputs and exercises |
| data/ | Three fictional CSVs you can copy as templates |
| analysis.py | Validation, VADER, aggregation, topics, exports and regression |
| app.py | Uploads, controls, tabs and model evaluation |
| views.py and style.css | Dashboard charts and layout |
| .streamlit/config.toml | Local server settings and colors |
| tests/test_project.py | Automated checks of results, filters and data handling |

Run the checks from the project folder after installing the requirements.

**Windows**

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS or Linux**

```bash
.venv/bin/python -m unittest discover -s tests -v
```

**Troubleshooting**

| Problem | What to check |
| --- | --- |
| File or requirements missing | Extract the ZIP and open the folder containing app.py. |
| Module not found | Use the same virtual environment for installation and startup. |
| Missing columns | Compare the headers with the examples and select a per-video CSV. |
| IDs do not match | Check that IDs in the two tables match exactly, including leading zeros. |
| Empty comments table | Clear the video, search, topic and sentiment filters. |
| No sentiment evaluation | Add your own reference labels for some comments. |
| Colab cannot find a file | Return to sample mode or upload both correctly named files together. |

**Sources**  
Hutto, C. J. and Gilbert, E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text*. ICWSM. [Implementation and scoring rules](https://github.com/cjhutto/vaderSentiment#about-the-scoring)  
[YouTube Help on exporting reports](https://support.google.com/youtube/answer/9717005?hl=en)

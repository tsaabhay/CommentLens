# CommentLens

CommentLens is a Python and Streamlit dashboard for comparing YouTube video engagement and exploring viewer comments. It uses **8 fictional videos and 120 sample comments** for the demo. You can also supply your own CSV files. The app runs without a YouTube account or API key.

[Explore the notebook](CommentLens.ipynb) · [Read the full guide](docs/guide.md) · [See the sample data](data/)

![VADER classified 64 demo comments as positive, 34 as neutral and 22 as negative. The second chart groups the same predictions by video.](docs/sentiment.png)

## What the demo shows

**Which video got the strongest response?** *Movie logic in 15 seconds* had the most views at 81,000 and an engagement rate of 5.61%. *If villains had group chats* had 29,500 views and the highest engagement rate at 10.08%. The app calculates engagement as 100 × (likes + total comments) / views.

**When does the sentiment tool make mistakes?** VADER agreed with 108 of the 120 sample labels. It classified “Who plays the villain?” as negative even though the reference label was neutral. These results describe the fictional dataset only.

## Run the dashboard

Use Python 3.11 or 3.12. Download and extract the repository, then open a terminal in the folder containing `app.py`.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL shown in your terminal. Choose **Demo**, then try the **Comments** tab and filter by **Negative** and **Audio**. Press Ctrl+C in the terminal to stop the app.

## How it works

| Component | Purpose |
| --- | --- |
| [Streamlit app](app.py) | Choose videos, explore comments, check predictions and download reports. |
| [Analysis functions](analysis.py) | Validate CSVs with pandas, score comments with VADER and estimate seven-day views using scikit-learn. |
| [Notebook](CommentLens.ipynb) | Use SQLite and Matplotlib, then compare VADER with a TF-IDF and logistic regression classifier on held-out videos. |
| [Tests](tests/test_project.py) | Check calculations, input validation, sentiment thresholds and dashboard behavior. |

The separate view prediction exercise uses 32 fictional uploads. A forecast on this small dataset is a learning exercise.

## Using your own data

Keep the demo files in `data/` unchanged. Use **My CSVs** in the running app to load private copies of your data. Both tables use `video_id` to match comments to videos. The [guide](docs/guide.md) explains CSV columns, tests and model evaluation.

Keep credentials, private exports and notebook outputs containing real comments out of the public repository.

## Future work

- Compare predictions on separately labeled English and Hinglish comments.
- Test how the classifier handles sarcasm and questions about characters.
- Explore importing video metrics through the YouTube Data API.

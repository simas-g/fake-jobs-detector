# Fake Jobs Detector

A Streamlit app that helps a job board's trust and safety team spot scam postings, using our own k-nearest-neighbours classifier.

This is a group university project: Information Diamond module, University of Twente, group 43, dataset 10 (Fake Jobs).

![A posting checked by the app and marked as a likely scam](docs/screenshot.png)

## Features

- **Check a posting**: enter a new posting and get a verdict (scam or legitimate) from a
  3-nearest-neighbour model, with the 3 most similar reviewed postings next to it.
- **Backlog insights**: SQL queries (run with pandasql) on the 400 reviewed postings,
  plus filters to explore them.
- **Model performance**: test results and how the model was chosen.

## Tech stack

Python, Streamlit, pandas, NumPy, PostgreSQL, pandasql. scikit-learn is used for cross-validation and to check our own KNN.

## Files

| File | What it does |
|---|---|
| `sql/schema.sql` | The two tables: `category` and `posting` |
| `load_data.py` | Puts `data/fake_jobs.csv` into PostgreSQL |
| `db.py` | Loads the tables (PostgreSQL, or the CSV if there is no database) and runs SQL on them with pandasql |
| `features.py` | `prepare()`: turns a posting into the 8 numbers the model uses |
| `knn.py` | Our own KNN: scaling, Euclidean distance, majority vote |
| `evaluate.py` | Cross-validation, test set, comparison with scikit-learn; saves `model/knn.pkl` |
| `app.py` | The Streamlit app |

## Run it

```bash
pip install -r requirements.txt
createdb -p 5433 fakejobs      # once
python load_data.py            # CSV -> PostgreSQL
python evaluate.py             # evaluates and saves model/knn.pkl
streamlit run app.py
```

Set `DATABASE_URL` to use a different PostgreSQL database.
Without PostgreSQL the app reads the CSV directly, so it also runs on Streamlit Cloud.

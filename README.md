# Screening Room

A Streamlit dashboard for the AID 411 MovieLens 10M recommendation project. It reads the PySpark notebook’s CSV outputs and displays four ranked lists for the same viewer.

## Team and submission

Mahmoud Amr, Nour Ezz, Omar Momtaz, Marwan Moussa, and Amer Mohamed.

[Print-ready report](submission/AID411%20Final%20Report.pdf) · [Editable report](submission/AID411%20Final%20Report.docx) · [Presentation](submission/AID411%20Presentation.pptx)

## Reproduce the Spark results

Open `MovieLens_10M_Recommender.ipynb` in Jupyter or Google Colab with Python 3.9–3.12 and Java 17. Run the dependency cell if needed, then run the notebook in order. The full run downloads the official MovieLens archive, builds the Parquet tables, trains the four models, and writes the dashboard CSVs to `movielens_work/outputs/csv`. The notebook also documents the Windows Hadoop prerequisites and the optional smoke run.

## Run locally

From the project directory with Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local dashboard](http://localhost:8501). Streamlit reads the precomputed CSVs. Generate them using the notebook when starting from a fresh clone.

## Demo walkthrough

1. Start at **The recommendation lineup**. All four columns show the same viewer’s ranked picks.
2. Select **Shared picks** and trace **Fargo (1996)**. Content-based ranked it first, while item-based CF ranked it fourth.
3. Open **The scorecard** and choose **50 or fewer movies** to show how the models compared for viewers with shorter training histories.

## Data exports

The app looks for `movielens_work/outputs/csv` first and falls back to the local snapshot in `dashboard_data`. The snapshot comes from the notebook’s full run. It includes one viewer, 20 ranked recommendations, and the aggregate results. It is ignored by Git alongside the generated Spark files.

To use a different export directory, set `ML10M_EXPORT_DIR` before running Streamlit. An explicit directory takes precedence, and the app accepts Spark’s partitioned CSV folders or flat CSV files with matching table names. Running the notebook’s export cell creates the files needed by the app.

```powershell
$env:ML10M_EXPORT_DIR = 'C:\path\to\movielens_work\outputs\csv'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard uses original cinema artwork. Movie titles, ranks, and evaluation results come from the notebook exports. [GroupLens dataset and usage terms](https://grouplens.org/datasets/movielens/10m/)

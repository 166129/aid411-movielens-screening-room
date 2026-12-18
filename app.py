import csv
import os
import re
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
TABLES = (
    "dataset_summary", "model_comparison", "history_comparison", "scalability",
    "demo_recommendations", "demo_training_history",
)
MODELS = {
    "Popularity": ("Popularity", "Most rated across the training set", "popularity"),
    "Item CF": ("Item-based CF", "Co-liked with the viewer’s favorites", "collaborative"),
    "ALS": ("ALS", "Predicted ratings from latent preferences", "als"),
    "Content": ("Content-based", "Matches the viewer’s preferred genres", "content"),
}
METRICS = {
    "NDCG@10": ("ndcg_at_k", "Rewards relevant movies placed higher in the list."),
    "Precision@10": ("precision_at_k", "The share of the ten recommendations that were relevant."),
    "Recall@10": ("recall_at_k", "The share of the viewer’s relevant test movies that appeared in the top ten."),
}


def export_files():
    explicit = os.environ.get("ML10M_EXPORT_DIR")
    work = Path(os.environ.get("ML10M_WORK_DIR", ROOT / "movielens_work"))
    candidates = [Path(explicit)] if explicit else [work / "outputs" / "csv", ROOT / "dashboard_data"]
    for directory in candidates:
        files = []
        for name in TABLES:
            flat = directory / f"{name}.csv"
            partitioned = directory / name
            if flat.is_file():
                files.append((name, (flat,)))
            elif (partitioned / "_SUCCESS").is_file():
                files.append((name, tuple(sorted(partitioned.glob("part-*.csv")))))
            else:
                files.append((name, ()))
        if all(paths for _, paths in files):
            return tuple((name, tuple((path, path.stat().st_mtime_ns) for path in paths)) for name, paths in files)
    raise FileNotFoundError("Locate the CSV exports or run the notebook’s final export cell.")


@st.cache_data(show_spinner=False)
def load_tables(files):
    tables = {}
    for name, paths in files:
        rows = []
        for path, _ in paths:
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows.extend(csv.DictReader(source))
        tables[name] = rows
    return tables


def title_parts(raw):
    match = re.search(r"\s+\((\d{4})\)$", raw)
    name, year = (raw[:match.start()], match[1]) if match else (raw, "")
    article = re.fullmatch(r"(.+), (The|An|A)(\s*\(.*\))?", name)
    if article:
        name = f"{article[2]} {article[1]}{article[3] or ''}"
    return name, year


def movie_name(movie):
    name, year = title_parts(movie["title"])
    return f"{name} ({year})" if year else name


def relevant(movie):
    return movie["test_hit"].lower() == "true"


def recommendation_card(model, rows, all_rows, on_lists, traced, score, leader, view):
    name, description, style = MODELS[model]
    list_items = []
    for index, movie in enumerate(rows):
        movie_id = movie["movieId"]
        title, year = title_parts(movie["title"])
        genres = " · ".join(genre.strip() for genre in movie["genres"].split("|")[:2])
        shared_tag = '<span class="shared-tag">Shared</span>' if on_lists[movie_id] > 1 else ""
        hit_tag = '<span class="hit-tag">Test hit</span>' if relevant(movie) else ""
        classes = "movie-row"
        if index == 0:
            classes += " first-movie"
        if movie_id == traced:
            classes += " traced"
        list_items.append(f'''<li class="{classes}">
            <span class="movie-rank" aria-label="Rank {int(movie['rank'])}">{int(movie['rank']):02}</span>
            <div class="movie-copy"><strong title="{escape(title)}">{escape(title)}</strong>
            <span class="movie-meta">{escape(' · '.join(value for value in (year, genres) if value))}</span>
            {hit_tag}{shared_tag}</div></li>''')
    blank = f'<p class="empty">No {escape(view.lower())} for this model.</p>' if not rows else ""
    winner = '<span class="leader-label">Ranking leader</span>' if model == leader else ""
    return f'''<article class="model-card {style}">
        <header class="model-header"><span class="model-mark" aria-hidden="true"></span>{winner}
        <h3>{escape(name)}</h3><p>{escape(description)}</p></header>
        <ol aria-label="{escape(name)} ranked recommendations">{''.join(list_items)}</ol>{blank}
        <footer class="model-footer"><span><strong>{sum(relevant(row) for row in all_rows)}/{len(all_rows)}</strong> test hits</span>
        <span title="Overall NDCG@10"><strong>{score:.4f}</strong> NDCG@10</span></footer>
        </article>'''


def render_scorecard(comparison, by_history):
    st.html('''<div class="section-title" id="scorecard"><div><p class="eyebrow">Model evaluation</p>
        <h2>The scorecard</h2></div><p>One split. The same ranking rules.</p></div>''')
    first, second = st.columns(2)
    with first:
        metric = st.segmented_control("Ranking metric", list(METRICS), default="NDCG@10", key="metric") or "NDCG@10"
    with second:
        groups = ["All users", "50 or fewer movies", "More than 50 movies"]
        cohort = st.segmented_control("Training history", groups, default=groups[0], key="cohort") or groups[0]

    field, description = METRICS[metric]
    selected = comparison if cohort == groups[0] else [
        row for row in by_history if row["history_group"] == cohort.removesuffix(" movies")
    ]
    if selected:
        cohort_size = int(selected[0]["evaluation_users"])
        maximum = max(float(row[field]) for row in [*comparison, *by_history]) or 1
        bars = []
        for row in sorted(selected, key=lambda record: -float(record[field])):
            name, _, style = MODELS[row["model"]]
            value = float(row[field])
            bars.append(f'''<div class="bar-row {style}"><span>{escape(name)}</span>
                <div class="track" aria-hidden="true"><i style="width:{value / maximum * 100:.2f}%"></i></div>
                <strong>{value:.4f}</strong></div>''')
        als = next(row for row in comparison if row["model"] == "ALS")
        errors = ''
        if als.get("rmse") and als.get("mae"):
            errors = f'''<aside class="errors"><p class="eyebrow">ALS rating error</p>
                <div><span>RMSE</span><strong>{float(als['rmse']):.4f}</strong></div>
                <div><span>MAE</span><strong>{float(als['mae']):.4f}</strong></div>
                <p>{int(als['rating_predictions']):,} warm test ratings</p></aside>'''
        st.html(f'''<div class="evaluation"><div class="score-chart" role="region" aria-label="{escape(metric)} by model">
            <p class="measure">{escape(metric)} <span>{cohort_size:,} evaluation users</span></p>
            <p class="muted">{escape(description)}</p>{''.join(bars)}</div>{errors}</div>''')
    else:
        st.info("This history group has no evaluation rows in the current export.")


def app():
    st.set_page_config(page_title="Screening Room · MovieLens 10M", layout="wide")
    st.html(ROOT / "screening.css")
    assets = {"hero-art": "screening-room.webp", "model-art": "model-scenes.webp"}
    declarations = "".join(
        f"--{name}:url(data:image/webp;base64,{b64encode((ROOT / 'static' / file).read_bytes()).decode('ascii')});"
        for name, file in assets.items()
    )
    st.html(f"<style>:root{{{declarations}}}</style>")
    try:
        data = load_tables(export_files())
    except FileNotFoundError as error:
        st.error(str(error))
        st.markdown("Set `ML10M_EXPORT_DIR` to the notebook’s `outputs/csv` directory and reload this page.")
        st.stop()

    summary = data["dataset_summary"][0]
    comparison = data["model_comparison"]
    overall = {row["model"]: row for row in comparison}
    leader = max(comparison, key=lambda row: float(row["ndcg_at_k"]))
    recommendations = data["demo_recommendations"]
    by_user = sorted({row["userId"] for row in recommendations}, key=int)

    st.html(f'''<nav class="topbar" aria-label="Dashboard sections">
        <a class="wordmark" href="#top"><b aria-hidden="true">S</b> Screening Room</a>
        <div><a href="#screening">Recommendations</a><a href="#scorecard">Scorecard</a></div>
        <span>MovieLens 10M <i></i> Apache Spark</span></nav>
        <header class="hero" id="top"><div class="hero-content">
        <p class="eyebrow">MovieLens 10M · AID 411</p>
        <h1>Four models.<br><em>One viewer.</em></h1>
        <p>See what four recommenders would put on the same viewer’s watchlist.</p>
        <a class="hero-link" href="#screening">Compare the picks <span aria-hidden="true">↓</span></a>
        </div><div class="hero-stat"><span>Best overall ranking</span>
        <strong>{escape(MODELS[leader['model']][0])}</strong><span>{float(leader['ndcg_at_k']):.4f} NDCG@10</span></div></header>''')

    if len(by_user) > 1:
        user = st.selectbox("Demo viewer", by_user, format_func=lambda value: f"Viewer {value}")
    else:
        user = by_user[0]
    user_rows = [row for row in recommendations if row["userId"] == user]
    movie_options = {row["movieId"]: row for row in user_rows}
    on_lists = Counter(movie_id for movie_id, _ in {(row["movieId"], row["model"]) for row in user_rows})
    shared_count = sum(count > 1 for count in on_lists.values())
    st.html(f'''<section class="facts" aria-label="Demo statistics">
        <div><strong>{int(summary['ratings']):,}</strong><span>Source ratings</span></div>
        <div><strong>{int(leader['evaluation_users']):,}</strong><span>Evaluation users</span></div>
        <div><strong>{len(movie_options)}</strong><span>Distinct movie picks</span></div>
        <div><strong>{shared_count}</strong><span>Picks shared by models</span></div></section>
        <div class="section-title" id="screening"><div><p class="eyebrow">Viewer {int(user)}</p>
        <h2>The recommendation lineup</h2></div><p>Up to 5 unseen movies per model</p></div>''')

    filters, trace = st.columns([1.05, 1])
    with filters:
        view = st.segmented_control("Show", ["All picks", "Shared picks", "Test hits"], default="All picks", key="picks") or "All picks"
    with trace:
        choices = sorted(movie_options, key=lambda movie: movie_name(movie_options[movie]).casefold())
        traced = st.selectbox("Trace a movie across models", [None, *choices], key=f"trace-{user}",
                              format_func=lambda value: movie_name(movie_options[value]) if value else "Choose a movie")
    if traced:
        placements = [f"{MODELS[row['model']][0]} #{int(row['rank'])}" for row in user_rows if row["movieId"] == traced]
        st.html(f'''<div class="trace-result"><strong>{escape(movie_name(movie_options[traced]))}</strong>
            <span>{escape(' · '.join(placements))}</span></div>''')
    if view == "Test hits" and not any(relevant(row) for row in user_rows):
        st.info(f"Viewer {user} had no held-out hits among these picks. The scorecard below covers the full evaluation cohort.")

    cards = []
    for model in MODELS:
        rows = sorted((row for row in user_rows if row["model"] == model), key=lambda row: int(row["rank"]))
        filtered = rows
        if view == "Shared picks":
            filtered = [row for row in rows if on_lists[row["movieId"]] > 1]
        elif view == "Test hits":
            filtered = [row for row in rows if relevant(row)]
        cards.append(recommendation_card(model, filtered, rows, on_lists, traced, float(overall[model]["ndcg_at_k"]), leader["model"], view))
    st.html(f'<div class="lineup">{"".join(cards)}</div>')
    st.caption("A shared pick appears on at least two lists. A test hit is a held-out movie the viewer rated 4 stars or higher.")

    with st.expander(f"Viewer {user} · highly rated movies in training"):
        history = [row for row in data["demo_training_history"] if row["userId"] == user]
        if history:
            entries = ''.join(f'<li><span>{escape(movie_name(row))}</span><strong>{float(row["rating"]):g}/5</strong></li>' for row in history)
            st.html(f'<ul class="history">{entries}</ul>')
        else:
            st.caption("This viewer has no training-history rows in the export.")

    render_scorecard(comparison, data["history_comparison"])
    with st.expander("Spark benchmark · scan, aggregate, and write"):
        st.table([{"Ratings": f"{int(row['ratings']):,}", "Seconds": f"{float(row['spark_seconds']):.2f}"}
                  for row in sorted(data["scalability"], key=lambda row: int(row["ratings"]))])
    st.html('<footer class="site-footer"><span>Screening Room · AID 411</span>'
            '<a href="https://grouplens.org/datasets/movielens/10m/" target="_blank" rel="noopener noreferrer">MovieLens 10M · GroupLens Research ↗</a></footer>')


app()

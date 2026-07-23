"""
Streamlit GUI for the Keyword Extraction System.
Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent

TFIDF_PATH = BASE_DIR / "results" / "metrics" / "tfidf_vectorizer.joblib"
TEST_PROCESSED_PATH = BASE_DIR / "data" / "processed" / "test_processed.csv"
MODEL_COMPARISON_PATH = BASE_DIR / "results" / "metrics" / "model_comparison.csv"

WORD2VEC_PATH = BASE_DIR / "results" / "models" / "word2vec_baseline.model"
TFIDF_ADVANCED_VECTORIZER_PATH = BASE_DIR / "results" / "models" / "tfidf_advanced_vectorizer.joblib"
TFIDF_ADVANCED_CLASSIFIER_PATH = BASE_DIR / "results" / "models" / "tfidf_advanced_classifier.joblib"

TOKEN_PATTERN = re.compile(r"[A-Za-z]+")
STOP_WORDS = set(ENGLISH_STOP_WORDS)

TFIDF_ADVANCED_FEATURE_COLS = [
    "tfidf_score",
    "word_count",
    "char_count",
    "appears_in_title",
    "candidate_frequency",
    "position",
]

MODEL_ORDER = [
    "TF-IDF Baseline",
    "TF-IDF Advanced",
    "Word2Vec Baseline",
    "Embedding Advanced",
]

MODEL_NAME_NORMALIZATION = {
    "TF-IDF": "TF-IDF Baseline",
    "TFIDF": "TF-IDF Baseline",
    "TF-IDF Ranking": "TF-IDF Baseline",
    "TF-IDF Baseline Model": "TF-IDF Baseline",
    "TF-IDF Advanced Model": "TF-IDF Advanced",
    "Advanced TF-IDF": "TF-IDF Advanced",
    "Word2Vec": "Word2Vec Baseline",
    "Word2Vec Baseline Embedding": "Word2Vec Baseline",
    "Word2Vec Embedding Baseline": "Word2Vec Baseline",
    "Word2Vec Average Embedding": "Word2Vec Baseline",
    "Embedding": "Embedding Advanced",
    "SentenceTransformer": "Embedding Advanced",
    "Sentence Transformer": "Embedding Advanced",
    "SentenceTransformer Advanced": "Embedding Advanced",
    "Embedding Advanced Model": "Embedding Advanced",
}

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "hit_rate_at_k",
    "overlap_precision",
    "overlap_recall",
    "overlap_f1",
]

OPTIONAL_METRIC_FILES = {
    "TF-IDF Advanced": [
        BASE_DIR / "results" / "metrics" / "tfidf_advanced_metrics.csv",
        BASE_DIR / "results" / "metrics" / "test_tfidf_advanced_metrics.csv",
    ],
    "Word2Vec Baseline": [
        BASE_DIR / "results" / "metrics" / "word2vec_baseline_metrics.csv",
        BASE_DIR / "results" / "metrics" / "test_word2vec_baseline_metrics.csv",
    ],
}


def normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())


def parse_list_value(value) -> list:
    """Convert CSV string lists back into Python lists safely."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, tuple):
                return list(parsed)
        except (ValueError, SyntaxError):
            return [value]
    return [str(value)]


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def preprocess_text(text: str) -> tuple[list[str], str]:
    tokens = tokenize(text)
    tokens = [tok for tok in tokens if tok not in STOP_WORDS]
    clean_text = " ".join(tokens)
    return tokens, clean_text


def generate_candidates(tokens: Iterable[str], ngram_range: tuple[int, int] = (1, 3)) -> list[str]:
    tokens = [str(tok).lower().strip() for tok in tokens if str(tok).strip()]
    min_n, max_n = ngram_range
    candidates: list[str] = []
    seen: set[str] = set()

    for n in range(min_n, max_n + 1):
        if len(tokens) < n:
            continue

        for i in range(len(tokens) - n + 1):
            gram_tokens = tokens[i: i + n]

            if all(tok in STOP_WORDS for tok in gram_tokens):
                continue

            if gram_tokens[0] in STOP_WORDS or gram_tokens[-1] in STOP_WORDS:
                continue

            phrase = normalize_whitespace(" ".join(gram_tokens))

            if phrase and phrase not in seen:
                seen.add(phrase)
                candidates.append(phrase)

    return candidates


@st.cache_resource(show_spinner=False)
def load_tfidf_vectorizer():
    if not TFIDF_PATH.exists():
        return None
    return joblib.load(TFIDF_PATH)


@st.cache_resource(show_spinner=False)
def load_tfidf_advanced_vectorizer():
    if not TFIDF_ADVANCED_VECTORIZER_PATH.exists():
        return None
    return joblib.load(TFIDF_ADVANCED_VECTORIZER_PATH)


@st.cache_resource(show_spinner=False)
def load_tfidf_advanced_classifier():
    if not TFIDF_ADVANCED_CLASSIFIER_PATH.exists():
        return None
    return joblib.load(TFIDF_ADVANCED_CLASSIFIER_PATH)


@st.cache_resource(show_spinner=False)
def load_word2vec_model():
    if not WORD2VEC_PATH.exists():
        return None

    from gensim.models import Word2Vec

    return Word2Vec.load(str(WORD2VEC_PATH))


@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@st.cache_data(show_spinner=False)
def load_test_examples() -> pd.DataFrame:
    if not TEST_PROCESSED_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(TEST_PROCESSED_PATH)

    for col in ["gold_keywords", "gold_keywords_norm", "candidate_phrases"]:
        if col in df.columns:
            df[col] = df[col].apply(parse_list_value)

    return df


def standardize_metrics_table(df: pd.DataFrame, default_model: str | None = None) -> pd.DataFrame:
    """Normalize metric files so every model can appear in the same chart."""
    if df.empty:
        return pd.DataFrame()

    df = df.copy()


    if "split" in df.columns:
        split_values = df["split"].astype(str).str.lower()
        if (split_values == "test").any():
            df = df[split_values == "test"]

    if "model" not in df.columns:
        df["model"] = default_model if default_model else "Unknown Model"

    if default_model is not None:
        df["model"] = df["model"].fillna(default_model)

    df["model"] = df["model"].astype(str).str.strip().replace(MODEL_NAME_NORMALIZATION)

    rename_map = {
        "hit_rate_at_5": "hit_rate_at_k",
        "hit_rate": "hit_rate_at_k",
        "F1": "f1",
        "Precision": "precision",
        "Recall": "recall",
        "Accuracy": "accuracy",
    }
    df = df.rename(columns=rename_map)

    for col in METRIC_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    keep_cols = ["model"] + METRIC_COLUMNS
    return df[keep_cols]


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    if MODEL_COMPARISON_PATH.exists():
        frames.append(standardize_metrics_table(pd.read_csv(MODEL_COMPARISON_PATH)))

    for model_name, paths in OPTIONAL_METRIC_FILES.items():
        for path in paths:
            if path.exists():
                frames.append(standardize_metrics_table(pd.read_csv(path), default_model=model_name))
                break

    if not frames:
        return pd.DataFrame()

    comparison_df = pd.concat(frames, ignore_index=True)


    comparison_df["_metric_count"] = comparison_df[METRIC_COLUMNS].notna().sum(axis=1)
    comparison_df = (
        comparison_df
        .sort_values(["model", "_metric_count"], ascending=[True, False])
        .drop_duplicates(subset=["model"], keep="first")
        .drop(columns=["_metric_count"])
    )

    order_map = {model: idx for idx, model in enumerate(MODEL_ORDER)}
    comparison_df["_order"] = comparison_df["model"].map(order_map).fillna(999)
    comparison_df = comparison_df.sort_values(["_order", "model"]).drop(columns=["_order"])

    return comparison_df.reset_index(drop=True)


def rank_candidates_tfidf(text: str, candidates: list[str], top_k: int = 5) -> tuple[list[str], list[float]]:
    vectorizer = load_tfidf_vectorizer()

    if vectorizer is None:
        raise FileNotFoundError(f"TF-IDF vectorizer not found at: {TFIDF_PATH}")

    _, clean_text = preprocess_text(text)

    matrix = vectorizer.transform([clean_text])
    row = matrix[0]

    row_scores = {
        col_idx: score
        for col_idx, score in zip(row.indices, row.data)
    }

    feature_to_index = {
        feature: idx
        for idx, feature in enumerate(vectorizer.get_feature_names_out())
    }

    scored: list[tuple[str, float]] = []

    for phrase in candidates:
        idx = feature_to_index.get(phrase)

        if idx is None:
            continue

        score = float(row_scores.get(idx, 0.0))

        if score > 0:
            scored.append((phrase, score))

    scored.sort(key=lambda item: item[1], reverse=True)

    top = scored[:top_k]

    return [phrase for phrase, _ in top], [score for _, score in top]


def get_tfidf_candidate_score(row_matrix, feature_to_index: dict[str, int], candidate: str) -> float:
    idx = feature_to_index.get(candidate)

    if idx is None:
        return 0.0

    return float(row_matrix[0, idx])


def build_tfidf_advanced_features(
    title: str,
    text: str,
    clean_text: str,
    candidates: list[str],
    vectorizer,
) -> pd.DataFrame:
    title_lower = str(title).lower()
    text_lower = str(text).lower()
    clean_text_lower = str(clean_text).lower()

    matrix = vectorizer.transform([clean_text_lower])

    feature_to_index = {
        feature: idx
        for idx, feature in enumerate(vectorizer.get_feature_names_out())
    }

    rows = []

    for candidate in candidates:
        candidate = str(candidate).strip().lower()

        if not candidate:
            continue

        words = candidate.split()

        tfidf_score = get_tfidf_candidate_score(
            row_matrix=matrix,
            feature_to_index=feature_to_index,
            candidate=candidate,
        )

        first_pos = text_lower.find(candidate)

        if first_pos == -1:
            normalized_pos = 1.0
        else:
            normalized_pos = first_pos / max(len(text_lower), 1)

        rows.append(
            {
                "candidate": candidate,
                "tfidf_score": tfidf_score,
                "word_count": len(words),
                "char_count": len(candidate),
                "appears_in_title": int(candidate in title_lower),
                "candidate_frequency": clean_text_lower.count(candidate),
                "position": normalized_pos,
            }
        )

    return pd.DataFrame(rows)


def rank_candidates_tfidf_advanced(
    title: str,
    text: str,
    candidates: list[str],
    top_k: int = 5,
) -> tuple[list[str], list[float]]:
    vectorizer = load_tfidf_advanced_vectorizer()
    classifier = load_tfidf_advanced_classifier()

    if vectorizer is None:
        raise FileNotFoundError(
            f"TF-IDF Advanced vectorizer not found at: {TFIDF_ADVANCED_VECTORIZER_PATH}"
        )

    if classifier is None:
        raise FileNotFoundError(
            f"TF-IDF Advanced classifier not found at: {TFIDF_ADVANCED_CLASSIFIER_PATH}"
        )

    _, clean_text = preprocess_text(text)

    features_df = build_tfidf_advanced_features(
        title=title,
        text=text,
        clean_text=clean_text,
        candidates=candidates,
        vectorizer=vectorizer,
    )

    if features_df.empty:
        return [], []

    X = features_df[TFIDF_ADVANCED_FEATURE_COLS]

    if hasattr(classifier, "predict_proba"):
        scores = classifier.predict_proba(X)[:, 1]
    elif hasattr(classifier, "decision_function"):
        raw_scores = classifier.decision_function(X)
        scores = 1 / (1 + np.exp(-raw_scores))
    else:
        scores = classifier.predict(X)

    features_df["score"] = scores

    features_df = features_df.sort_values("score", ascending=False).head(top_k)

    return (
        features_df["candidate"].tolist(),
        features_df["score"].astype(float).tolist(),
    )


def average_word2vec_embedding(text_or_phrase: str, model) -> np.ndarray:
    words = str(text_or_phrase).lower().split()

    vectors = []

    for word in words:
        if word in model.wv:
            vectors.append(model.wv[word])

    if not vectors:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


def rank_candidates_word2vec(
    text: str,
    candidates: list[str],
    top_k: int = 5,
) -> tuple[list[str], list[float]]:
    model = load_word2vec_model()

    if model is None:
        raise FileNotFoundError(f"Word2Vec model not found at: {WORD2VEC_PATH}")

    if not candidates:
        return [], []

    _, clean_text = preprocess_text(text)

    doc_vector = average_word2vec_embedding(clean_text, model).reshape(1, -1)

    scored_candidates = []

    for candidate in candidates:
        candidate = str(candidate).strip().lower()

        if not candidate:
            continue

        cand_vector = average_word2vec_embedding(candidate, model).reshape(1, -1)

        score = cosine_similarity(doc_vector, cand_vector)[0][0]

        scored_candidates.append((candidate, float(score)))

    scored_candidates.sort(key=lambda item: item[1], reverse=True)

    top = scored_candidates[:top_k]

    return [phrase for phrase, _ in top], [score for _, score in top]


def rank_candidates_embedding(
    text: str,
    candidates: list[str],
    top_k: int = 5,
) -> tuple[list[str], list[float]]:
    if not candidates:
        return [], []

    model = load_embedding_model()

    doc_embedding = model.encode([text], convert_to_numpy=True)
    cand_embeddings = model.encode(candidates, convert_to_numpy=True)

    similarities = cosine_similarity(doc_embedding, cand_embeddings)[0]

    scored = list(zip(candidates, similarities))
    scored.sort(key=lambda item: item[1], reverse=True)

    top = scored[:top_k]

    return [phrase for phrase, _ in top], [float(score) for _, score in top]

def extract_repeated_meaningful_terms(text: str, top_n: int = 10) -> pd.DataFrame:
    tokens = tokenize(text)

    # Remove stopwords
    tokens = [
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 2
    ]

    terms = []

    terms.extend(tokens)

    for i in range(len(tokens) - 1):
        terms.append(tokens[i] + " " + tokens[i + 1])

    for i in range(len(tokens) - 2):
        terms.append(tokens[i] + " " + tokens[i + 1] + " " + tokens[i + 2])

    term_counts = pd.Series(terms).value_counts().reset_index()
    term_counts.columns = ["term", "frequency"]

    return term_counts.head(top_n)

def extract_keywords(
    title: str,
    abstract: str,
    model_choice: str,
    top_k: int,
) -> dict[str, tuple[list[str], list[float]]]:
    text = normalize_whitespace(f"{title} {abstract}")

    candidate_tokens = tokenize(text)
    candidates = generate_candidates(candidate_tokens)

    results: dict[str, tuple[list[str], list[float]]] = {}

    run_all = model_choice == "All Models"

    if model_choice == "TF-IDF" or run_all:
        results["TF-IDF"] = rank_candidates_tfidf(
            text=text,
            candidates=candidates,
            top_k=top_k,
        )

    if model_choice == "TF-IDF Advanced" or run_all:
        results["TF-IDF Advanced"] = rank_candidates_tfidf_advanced(
            title=title,
            text=text,
            candidates=candidates,
            top_k=top_k,
        )

    if model_choice == "Word2Vec Baseline" or run_all:
        results["Word2Vec Baseline"] = rank_candidates_word2vec(
            text=text,
            candidates=candidates,
            top_k=top_k,
        )

    if model_choice == "Embedding" or run_all:
        results["Embedding"] = rank_candidates_embedding(
            text=text,
            candidates=candidates,
            top_k=top_k,
        )

    results["Candidates"] = (candidates, [])

    return results


def show_keywords(model_name: str, keywords: list[str], scores: list[float]) -> None:
    st.subheader(model_name)

    if not keywords:
        st.warning("No keywords were extracted. Try a longer scientific title/abstract.")
        return

    st.markdown(
        """
        <style>
        .keyword-card {
            border: 1px solid #2a2f3a;
            border-radius: 10px;
            padding: 12px;
            min-height: 85px;
            background-color: #111827;
        }

        .keyword-rank {
            font-size: 13px;
            color: #9ca3af;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .keyword-text {
            font-size: 18px;
            font-weight: 600;
            color: white;
            line-height: 1.3;
            word-break: break-word;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(min(len(keywords), 5))

    for i, keyword in enumerate(keywords):
        with cols[i % len(cols)]:
            st.markdown(
                f"""
                <div class="keyword-card">
                    <div class="keyword-rank">#{i + 1}</div>
                    <div class="keyword-text">{keyword}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    scores_df = pd.DataFrame(
        {
            "keyword": keywords,
            "score": scores,
        }
    )

    st.dataframe(scores_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Keyword Extraction System",
        page_icon="🔑",
        layout="wide",
    )

    st.title("🔑 Keyword Extraction System")
    st.caption(
        "Extractive keyword extraction using TF-IDF, TF-IDF Advanced, "
        "Word2Vec baseline, and SentenceTransformer embeddings."
    )

    with st.sidebar:
        st.header("Settings")

        model_choice = st.selectbox(
            "Model",
            [
                "TF-IDF",
                "TF-IDF Advanced",
                "Word2Vec Baseline",
                "Embedding",
                "All Models",
            ],
            index=0,
        )

        top_k = st.slider(
            "Number of keywords",
            min_value=1,
            max_value=10,
            value=5,
        )

        st.markdown("---")

        st.info(
            "TF-IDF uses the saved vectorizer from results/metrics. "
            "TF-IDF Advanced uses a saved classifier from results/models. "
            "Word2Vec Baseline uses the saved Word2Vec model from results/models. "
            "Embedding uses sentence-transformers/all-MiniLM-L6-v2."
        )

    tab_custom, tab_demo, tab_metrics = st.tabs(
        [
            "Try your own text",
            "Demo from test data",
            "Project metrics",
        ]
    )

    with tab_custom:
        st.subheader("Enter a scientific paper title and abstract")

        title = st.text_input(
            "Title",
            value="Robust foreground detection in video using pixel layers",
        )

        abstract = st.text_area(
            "Abstract",
            height=180,
            value=(
                "This paper presents a robust foreground detection method for video sequences. "
                "The proposed model uses pixel layers and background subtraction to detect moving objects "
                "under illumination changes and dynamic backgrounds."
            ),
        )

        if st.button("Extract keywords", type="primary"):
            try:
                with st.spinner("Extracting keywords..."):
                    results = extract_keywords(title, abstract, model_choice, top_k)

                candidate_count = len(results.get("Candidates", ([], []))[0])
                st.success(f"Done. Generated {candidate_count} candidate phrases.")
                text = normalize_whitespace(f"{title} {abstract}")

                st.markdown("### Important Concepts and Repeated Meaningful Terms")
                repeated_terms_df = extract_repeated_meaningful_terms(text, top_n=10)
                st.dataframe(repeated_terms_df, width="stretch", hide_index=True)

                for name, (keywords, scores) in results.items():
                    if name == "Candidates":
                        continue

                    show_keywords(name, keywords, scores)

                with st.expander("Show generated candidate phrases"):
                    candidates = results.get("Candidates", ([], []))[0]
                    st.write(candidates)

            except ModuleNotFoundError as exc:
                st.error(
                    "A required package is missing. Install GUI requirements first:\n\n"
                    "pip install -r requirements_gui.txt\n\n"
                    "Or install missing packages manually:\n\n"
                    "pip install streamlit pandas numpy scikit-learn joblib gensim sentence-transformers"
                )
                st.exception(exc)

            except FileNotFoundError as exc:
                st.error(str(exc))
                st.warning(
                    "Make sure you already ran the notebooks that save the model files."
                )

            except Exception as exc:
                st.error("Something went wrong while extracting keywords.")
                st.exception(exc)

    with tab_demo:
        st.subheader("Test dataset example")

        test_df = load_test_examples()

        if test_df.empty:
            st.warning("Test processed file was not found.")
        else:
            max_index = len(test_df) - 1

            example_index = st.number_input(
                "Example index",
                min_value=0,
                max_value=max_index,
                value=0,
            )

            row = test_df.iloc[int(example_index)]

            st.markdown("**Title**")
            st.write(row.get("title", ""))

            st.markdown("**Abstract**")
            st.write(row.get("abstract", ""))

            gold = row.get("gold_keywords_norm", row.get("gold_keywords", []))

            st.markdown("**Gold keywords**")
            st.write(gold)

            if st.button("Run selected example"):
                try:
                    with st.spinner("Running model on selected example..."):
                        results = extract_keywords(
                            str(row.get("title", "")),
                            str(row.get("abstract", "")),
                            model_choice,
                            top_k,
                        )

                    for name, (keywords, scores) in results.items():
                        if name == "Candidates":
                            continue

                        show_keywords(name, keywords, scores)

                except FileNotFoundError as exc:
                    st.error(str(exc))
                    st.warning(
                        "Make sure you already ran the notebooks that save the model files."
                    )

                except Exception as exc:
                    st.error("Could not run this example.")
                    st.exception(exc)

    with tab_metrics:
        st.subheader("Saved model comparison")

        comparison_df = load_model_comparison()

        if comparison_df.empty:
            st.warning(
                "No model metrics were found. Run the evaluation notebook first to create "
                "results/metrics/model_comparison.csv."
            )
        else:
            available_models = comparison_df["model"].astype(str).tolist()
            missing_models = [model for model in MODEL_ORDER if model not in available_models]

            if missing_models:
                st.info(
                    "These models are not in the metrics file yet: "
                    + ", ".join(missing_models)
                    + ". Run the updated 4-model evaluation notebook if you want them in the chart."
                )

            st.dataframe(comparison_df, width="stretch", hide_index=True)

            numeric_cols = [
                col for col in METRIC_COLUMNS
                if col in comparison_df.columns and comparison_df[col].notna().any()
            ]

            if numeric_cols and "model" in comparison_df.columns:
                st.markdown("### Single-metric chart")
                metric = st.selectbox("Metric to visualize", numeric_cols, index=numeric_cols.index("f1") if "f1" in numeric_cols else 0)
                chart_df = comparison_df.set_index("model")[[metric]]
                st.bar_chart(chart_df)

                default_metrics = [
                    col for col in ["precision", "recall", "f1", "hit_rate_at_k"]
                    if col in numeric_cols
                ]

                st.markdown("### Multi-metric comparison chart")
                selected_metrics = st.multiselect(
                    "Metrics to compare",
                    numeric_cols,
                    default=default_metrics if default_metrics else numeric_cols[: min(4, len(numeric_cols))],
                )

                if selected_metrics:
                    multi_chart_df = comparison_df.set_index("model")[selected_metrics]
                    st.bar_chart(multi_chart_df)


if __name__ == "__main__":
    main()
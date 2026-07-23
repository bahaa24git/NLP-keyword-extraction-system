# Keyword Extraction System

A lightweight NLP project for extractive keyword extraction from scientific paper titles and abstracts. The repository includes experiment notebooks, saved evaluation artifacts, and a Streamlit GUI for interactive testing.

## Project Overview

The system compares several keyword extraction approaches:

- TF-IDF baseline
- TF-IDF advanced ranking
- Word2Vec baseline embedding approach
- SentenceTransformer embedding approach

It is designed for evaluating candidate phrase generation, ranking quality, and metric comparison on processed scientific text.

## Repository Structure

- `app.py` – Streamlit web interface for interactive keyword extraction.
- `data/` – processed and interim datasets.
- `notebooks/` – training, evaluation, and analysis notebooks.
- `results/` – saved metrics, outputs, and trained models.
- `report/` – project reports and documentation.

## Requirements

Python 3.10+ is recommended.

Install the GUI dependencies:

```bash
pip install -r requirements_gui.txt
```

## Run the GUI

From the project root:

```bash
streamlit run app.py
```

The app lets you:

- enter a paper title and abstract
- extract keywords using multiple models
- inspect top-ranked candidates
- compare saved evaluation results from the metrics tab

## Notes

- The TF-IDF baseline uses the saved vectorizer in `results/metrics/`.
- The embedding pipeline depends on `sentence-transformers` and may download the pretrained model on first use.
- This project is primarily intended for research and demonstration purposes.

## License

This project is provided as-is for academic and demonstration use.

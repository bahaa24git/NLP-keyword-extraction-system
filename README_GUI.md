# Keyword Extraction System GUI

This GUI lets you test the keyword extraction project without opening the notebooks.

## Run

From the project root:

```bash
pip install -r requirements_gui.txt
streamlit run app.py
```

## What it does

- Takes a paper title and abstract.
- Generates candidate phrases from the text.
- Ranks candidates using:
  - TF-IDF baseline using `results/metrics/tfidf_vectorizer.joblib`
  - Embedding semantic similarity using `sentence-transformers/all-MiniLM-L6-v2`
- Shows top-k extracted keywords and scores.
- Includes a demo tab using the processed test dataset.
- Includes a metrics tab showing saved model-comparison results.

## Notes

- TF-IDF works offline if the saved vectorizer exists.
- Embedding mode needs `sentence-transformers` and may download the pretrained model the first time it runs.

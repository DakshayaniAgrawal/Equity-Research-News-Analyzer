# Equity Research News Analyzer

Ask questions across financial news and trace each generated claim back to a numbered excerpt. Built with Python, Streamlit, LangChain, OpenAI and FAISS.

## Quick start

Use Python 3.11 or 3.12. Run from the repository root.

~~~sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux users run source .venv/bin/activate instead
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

Try **How did Aster Motors explain Q3 revenue growth?** The first demo result attributes growth to higher sales volumes. Switch to costs to investigate freight charges.

## Bring your own news

Upload a UTF-8 CSV with one article per row. Use demo.csv as a template. Required columns are title and text. Optional columns are source (publication or URL) and date (prefer YYYY-MM-DD). Use material you have permission to process. Keep confidential data out of the repository. Identical bodies are deduplicated after case and whitespace normalization.

## Retrieval modes

- Local mode ranks articles by matching terms weighted by inverse document frequency. It returns excerpts without generating a summary.
- Enable OpenAI + FAISS, enter an API key or set OPENAI_API_KEY in the environment, then select Build index. Never commit keys. This mode sends data to OpenAI and incurs usage charges.
- LangChain splits bodies into 1,200-character passages with 150 characters of overlap. Titles and passages are embedded with text-embedding-3-small. FAISS ranks normalized vectors by inner product. Up to five passages go to gpt-4o-mini with instructions to cite evidence and flag gaps.
- The index lives in the Streamlit session. Changing the dataset or mode requires a fresh index. This app has no live news feed. Search can miss relevant context and generated citations may be incorrect. Check original sources before using any figures.

## Verification

Run python -m unittest -v from this folder. The included 120 fictional briefs and 60 templated questions exercise ingestion and ranking. Local top-one title matches are tested on all 60 questions. A separate test uses real FAISS with mocked embeddings and chat responses. These checks measure software behavior on synthetic fixtures only. They do not establish real-world accuracy or live model performance.

For an independent evaluation, collect licensed articles, label relevant sources for each question, and review retrieved titles and citation support separately.

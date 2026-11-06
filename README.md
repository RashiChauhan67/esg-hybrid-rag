# Hybrid Dense-Sparse RAG for ESG Reports

[![CI](https://github.com/RashiChauhan67/esg-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/RashiChauhan67/esg-hybrid-rag/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Question answering over long ESG (Environmental, Social, Governance) annual reports. The pipeline splits each PDF into pages, retrieves candidate pages with **two complementary retrievers** (dense semantic search and BM25 keyword search), merges them with **Reciprocal Rank Fusion (RRF)**, and asks an LLM to answer with citations to the retrieved pages.

## Motivation

ESG reports are long, mixed-format documents. Questions about them mix two kinds of matching:

- **Semantic** ("how did the company manage water use?"), where wording differs from the report.
- **Exact** (company names, metrics, years), where keyword matching is more reliable than embeddings.

Neither retriever covers both well, so this project fuses them and keeps the evaluation code alongside.

## Architecture

```mermaid
graph TD
    %% Ingestion Flow
    subgraph Ingestion Pipeline
        A[ESG PDF Reports] -->|PyMuPDF + pdfplumber| B(Per-Page Images & OCR Text)
        B --> C[Dense Encoder]
        B --> D[Sparse Indexer]

        C -->|sentence-transformers| E[(Dense Vector Index)]
        D -->|BM25Okapi| F[(Keyword Index)]
    end

    %% Retrieval & Generation Flow
    subgraph Retrieval & Generation
        G[User Query] --> H{Query Embedder}
        G --> I{Keyword Matcher}

        H -->|Semantic Search| E
        I -->|Lexical Search| F

        E --> J(Top-K Dense Results)
        F --> K(Top-K Sparse Results)

        J --> L((Reciprocal Rank Fusion))
        K --> L

        L --> M[Top-K Hybrid Ranked Pages]

        M --> N[Gemini 2.5 Flash / GPT-4o]
        G --> N

        N --> O[Structured Answer with Citations]
    end

    classDef primary fill:#2980b9,stroke:#34495e,stroke-width:2px,color:white;
    classDef secondary fill:#2ecc71,stroke:#27ae60,stroke-width:2px,color:white;
    classDef database fill:#f39c12,stroke:#e67e22,stroke-width:2px,color:white;

    class L,N primary;
    class C,D secondary;
    class E,F database;
```

| Stage | Module | Method |
|---|---|---|
| Ingestion | `src/pdf_processor.py`, `src/corpus_builder.py` | PyMuPDF renders page images (150 DPI by default); pdfplumber extracts page text |
| Dense retrieval | `src/dense_retriever.py` | `all-MiniLM-L6-v2` embeddings of page text (sentence-transformers) |
| Sparse retrieval | `src/bm25_retriever.py` | BM25Okapi over tokenized page text, with stopword removal |
| Fusion | `src/hybrid_ranker.py` | RRF: `score(d) = Σ weight / (k + rank(d))`, default `k = 60`, per-retriever weights |
| Generation | `src/llm_generator.py` | Gemini or OpenAI backend, structured answer with page citations |
| Confidence | `src/confidence_scorer.py` | Keyword-overlap grounding check of an answer against its cited pages |
| Benchmark | `src/benchmark_builder.py` | LLM-generated question set from the report text |
| Evaluation | `src/retrieval_metrics.py`, `src/generation_metrics.py` | Recall@K, NDCG@K, MAP, MRR; BERTScore, citation accuracy, faithfulness |

## Repository layout

```
.
├── Hybrid_Dense_Sparse_RAG.ipynb   # End-to-end run (originally executed on Kaggle)
├── requirements.txt
├── pyproject.toml                  # pytest and lint configuration
├── src/                            # Pipeline modules (see table above)
├── tests/                          # Unit tests for fusion and metrics
└── .github/workflows/ci.yml        # Lint + tests
```

## Installation

```bash
git clone https://github.com/RashiChauhan67/esg-hybrid-rag.git
cd esg-hybrid-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Generation needs an API key for your chosen backend, read from the environment. Never commit keys.

```bash
export GOOGLE_API_KEY=...    # Gemini backend
# export OPENAI_API_KEY=...  # OpenAI backend
```

## Usage

Place ESG report PDFs in a local `data/` folder (git-ignored). Then:

```python
from pathlib import Path

from src.bm25_retriever import BM25Retriever
from src.corpus_builder import CorpusBuilder
from src.dense_retriever import DenseRetriever
from src.hybrid_ranker import HybridRanker
from src.llm_generator import LLMGenerator

pdfs = sorted(Path("data").glob("*.pdf"))
pages = CorpusBuilder(corpus_dir="outputs/corpus").build(pdfs)

dense = DenseRetriever()            # all-MiniLM-L6-v2
dense.encode_corpus(pages)
bm25 = BM25Retriever()
bm25.index_corpus(pages)

query = "What percentage of coffee, palm oil, or fish was sustainably sourced in 2020?"
fused = HybridRanker(rrf_k=60).fuse(
    dense.retrieve(query, top_k=10),
    bm25.retrieve(query, top_k=10),
    top_k=5,
)

answer = LLMGenerator(backend="gemini").generate(query, fused)
print(answer.answer, answer.citations)
```

The notebook `Hybrid_Dense_Sparse_RAG.ipynb` runs the same steps end to end.

## Evaluation

The repository includes metric implementations and a benchmark builder:

- **Retrieval:** Recall@K, NDCG@K, MAP, MRR (`src/retrieval_metrics.py`).
- **Generation:** BERTScore, citation accuracy, faithfulness, hallucination rate (`src/generation_metrics.py`).

The metric functions are covered by unit tests (`pytest`). Note that `citation_accuracy` returns the mean fraction of citations whose cited page has keyword overlap with the answer, which is a proxy for "the cited page supports the answer", not a human judgement.

### Results

**No quantitative retrieval or generation results are reported yet.** The included notebook run builds the indexes and compares the three retrievers on example queries, but it does not compute Recall@K, NDCG@K or any generation metric. These numbers will be added once the benchmark is complete and the evaluation has actually been run.

### Qualitative example

From the recorded notebook run (7 annual reports, 1,238 pages, `all-MiniLM-L6-v2` on a Tesla T4; corpus ingestion took about 710 s). Top 3 pages for: *"How did Caesars Entertainment manage its water conservation efforts across its properties in 2020?"*

| Rank | Dense | BM25 | Hybrid (RRF) |
|---|---|---|---|
| 1 | `nasdaq_czr_2020_p96` | `nasdaq_czr_2020_p3` | `nasdaq_czr_2020_p13` |
| 2 | `nasdaq_czr_2020_p119` | `nasdaq_czr_2020_p31` | `nasdaq_czr_2020_p96` |
| 3 | `nasdaq_czr_2020_p213` | `annual_adidas_ar20_2024_p108` | `nasdaq_czr_2020_p3` |

This illustrates the fusion behaviour (the hybrid list draws from both retrievers). It is one query and says nothing about accuracy.

## Data

The notebook run used the Kaggle dataset `samarthagarwal23/annual-reports` (7 company annual or sustainability reports, 2020 to 2021 and one 2024 report). PDFs are not redistributed here. Check the dataset's terms and each publisher's terms before reusing the reports.

## Limitations

- **No company or year filter.** A query about one company can retrieve pages from another (BM25 returned Adidas pages for a McDonald's question in the recorded run).
- **Retrieval uses page text only.** Page images are rendered and passed to the LLM, but the dense index encodes extracted text, so content that exists only in charts or images is not searchable.
- **Benchmark is incomplete.** The notebook's question-generation cell produced questions for 2 of the 7 reports (30 questions). Its "visual / table / text" labels are LLM-assigned and have not been manually validated.
- **No reported metrics yet** (see Results).
- **Generation depends on an external LLM API**, so outputs are not fully reproducible.

## Future work

- Run and report retrieval metrics (Recall@K, NDCG@K, MAP) for dense, BM25 and hybrid on a complete, manually checked benchmark.
- Tune RRF `k` and the per-retriever weights.
- Add company/year metadata filtering.
- Compare against a page-image retriever for chart and table content.

## Development

```bash
pip install pytest ruff numpy pillow rank-bm25 nltk
pytest
ruff check .
```

The unit tests need only those packages; they do not require torch or an API key.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## References

- G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009.
- S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval, 2009.
- N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.

# TF-IDF-Search-Engine
A search engine that utilises the TF IDF algorithm and can scan documents to give important search results
# Mathematical Information Retrieval Engine

A vector-space information retrieval engine engineered from scratch in Python and NumPy. Built without high-level machine learning libraries (`scikit-learn`, `nltk`, etc.), this project models document collections as high-dimensional geometric vectors to compute relevance through statistical term weighting and inner-product geometry.

---

## Project Architecture

```text
mathematical-retrieval-engine/
│
├── core_indexer/        # Regex tokenization, vocabulary mapping, & inverted index
├── mathematical_core/   # NumPy Term-Document Matrix, Log-TF, IDF, & Cosine Similarity
├── evaluation_harness/  # Precision@K and NDCG evaluation metrics (Planned)
├── research_notebooks/  # Google Colab experimental runs & vector verification
├── corpus/              # Multi-topic .txt document repository (25 STEM articles)
├── data/                # Exported JSON vocabulary & inverted index mappings
└── README.md            # Scientific research logbook & architecture documentation
```

---

## Mathematical Formulation

1. **Logarithmic Term Frequency ($\text{Log-TF}$):** Dampens raw term counts ($f_{t,d}$) to prevent longer documents from dominating relevance scores:
   $$\text{TF}(t, d) = \begin{cases} \log_{10}(1 + f_{t,d}) & \text{if } f_{t,d} > 0 \\ 0 & \text{otherwise} \end{cases}$$

2. **Inverse Document Frequency ($\text{IDF}$):** Penalizes high-frequency terms appearing across multiple documents ($df_t$) within a corpus of size $N$:
   $$\text{IDF}(t) = \log_{10}\left(\frac{N}{df_t}\right)$$

3. **Cosine Similarity Ranking:** Evaluates the cosine of the angle between an IDF-weighted query vector $\mathbf{q}$ and each document column vector $\mathbf{d}_j$ in the TF-IDF matrix:
   $$\text{Similarity}(\mathbf{q}, \mathbf{d}_j) = \frac{\mathbf{q} \cdot \mathbf{d}_j}{\|\mathbf{q}\|_2 \|\mathbf{d}_j\|_2 + \epsilon}$$

---

## Scientific Research Logbook

### Milestone 1: Core Text Normalization & Inverted Index
* **Date:** October 25 – November 8, 2026
* **Implementation:** Developed the `CoreIndexer` class in pure Python using regular expressions (`\b\w+\b`) for case-folded tokenization and `collections.Counter` for term frequency extraction.
* **Data Structure:** Mapped unique vocabulary strings to integer row IDs and constructed an inverted index storing `(doc_id, frequency)` posting tuples, exported cleanly to `vocabulary.json` and `inverted_index.json`.

### Milestone 2: Dense Vector Space Model Allocation
* **Date:** November 9, 2026
* **Implementation:** Built the ingestion bridge translating JSON dictionary structures into a dense two-dimensional single-precision floating-point (`np.float32`) NumPy Term-Document Matrix ($\mathbf{M}$).
* **Verification:** Validated spatial coordinate geometry on an initial $21 \times 2$ test corpus (`doc_alpha.txt` and `doc_beta.txt`), confirming accurate row-column mapping without array skewing.

### Milestone 3: Vectorized Log-TF, IDF Broadcasting, & Cosine Similarity
* **Date:** November 11 – November 13, 2026
* **Implementation:** Applied vectorized logarithmic dampening via `np.where(M > 0, np.log10(1 + M), 0.0)` to avoid $-\infty$ singularities on zero entries. Computed document frequencies along `axis=1`, reshaped the 1D IDF vector via `.reshape(-1, 1)`, and generated the $\mathbf{M}_{\text{tfidf}}$ matrix through NumPy broadcasting.
* **Verification:** Tested the retrieval pipeline with the query `"matrix transformations"`, returning an exact cosine similarity score of **`0.47140453`** ($\frac{2}{3\sqrt{2}}$) for `doc_beta.txt` and **`0.0`** for `doc_alpha.txt`.

### Milestone 4: Modular Search Refactoring & Edge-Case Guardrails
* **Date:** November 14, 2026
* **Implementation:** Encapsulated the query tokenization, IDF query weighting (`q_vec * IDF.flatten()`), dot-product calculation, and descending `np.argsort()` ranking into a reusable `search(query, top_k=5)` function. Added a Euclidean norm guard (`q_norm == 0`) to exit cleanly on out-of-vocabulary queries.
* **Verification:** Confirmed zero-norm protection on unknown terms (`"quantum physics"`) and validated IDF query weighting on `"automatic computer"` (returning **`0.35219693`** for `doc_alpha.txt`).

### Milestone 5: 25-Document Multi-Topic Scaling & Stress Testing
* **Date:** November 15, 2026
* **Implementation:** Automated batch ingestion via `os.listdir()` across a curated 25-document corpus spanning five STEM domains (Number Theory, Linear Algebra, Classical Mechanics, Information Retrieval, and Astrophysics).
* **Experimental Observations:**
  * **Cross-Topic Precision:** Querying `"conservation of angular momentum"` accurately surfaced overlapping mechanics and astrophysics documents at the top (`phys_conservation_momentum.txt`: `0.2647`, `astro_kepler_orbits.txt`: `0.2388`, `phys_rotational_dynamics.txt`: `0.2209`).
  * **Pure Domain Separation:** Querying `"prime numbers modular arithmetic"` isolated all four relevant number theory files (`0.3118` to `0.1150`) while zeroing out unrelated mechanics documents (`0.0`).
  * **Stopword Bleed Identification:** Observed minor score bleed (`0.0028` on `nt_divisor_functions.txt`) caused by the shared preposition `"of"`, providing empirical motivation for future stopword filtering and BM25 length normalization.

---

## Future Roadmap (College Application Expansion)
* **Link Analysis & Graph Centrality:** Implement custom PageRank via power iteration over a damped sparse transition matrix to combine hyperlink authority with textual TF-IDF relevance.
* **Quantitative Evaluation Harness:** Build automated benchmarking scripts to measure ranking quality using **Precision@K** and **Normalized Discounted Cumulative Gain (NDCG)**.
* **Semantic Reranking:** Compare pure statistical retrieval baselines against dense neural rerankers on ambiguous multi-topic queries.

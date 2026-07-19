# RAG Evaluation Harness

A small, honest harness for measuring **retrieval quality** in Retrieval-Augmented Generation systems — because "the chatbot seems to answer correctly" is not a metric.

Built after shipping a production RAG chatbot (university student-services assistant on PostgreSQL + pgvector + self-hosted Llama 3.2) and wanting a repeatable way to answer: *is the retriever actually finding the right document, and how do I know?*

## What it measures

- **Hit@k** — fraction of questions whose gold source document appears in the top-k retrieved chunks
- **MRR** — mean reciprocal rank of the first chunk from the gold document
- **Groundedness** (optional, generation stage) — fraction of answer tokens present in retrieved context; a crude hallucination proxy

The eval set (26 questions over a 5-document policy corpus) is deliberately split into **lexical** questions (wording overlaps the documents) and **paraphrase** questions (same intent, different vocabulary — "Is there a curfew at the dorms?" for a document that says "hostel gates close at 10:00 PM").

## Results

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| TF-IDF (lexical baseline) | 0.846 | 0.923 | 0.962 | 0.879 |
| **all-MiniLM-L6-v2 embeddings** | **0.962** | **1.000** | **1.000** | **0.981** |

Every TF-IDF failure is a paraphrase question — it ranks "curfew at the dorms" under the transport document because no query token appears in the hostel document. The dense retriever recovers all but one of them. This is the concrete, measured argument for embedding-based retrieval over keyword search in user-facing RAG.

The harness prints per-question failures, so a metric drop is immediately traceable:

```
Questions where gold doc was NOT ranked #1:
  rank=5     top1=transport_service.txt   Is there a curfew at the dorms?
  rank=None  top1=transport_service.txt   I was hospitalized during assessments, is there any remedy?
```

## Run it

```bash
pip install -r requirements.txt

python run_eval.py                          # TF-IDF baseline — fully offline
python run_eval.py --retriever embedding    # needs: pip install sentence-transformers
python run_eval.py --chunk-size 60          # sweep chunking parameters
python run_eval.py --generate               # generation + groundedness
```

Generation runs without any API key via a deterministic `StubLLM` (returns the top chunk), so the full pipeline is testable offline. To use a real model, point it at any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM):

```bash
export LLM_BASE_URL=http://localhost:11434/v1   # e.g. Ollama
export LLM_MODEL=llama3.2
python run_eval.py --retriever embedding --generate
```

## Design notes

- **Sliding word-window chunking with overlap** — overlap prevents an answer sentence from being split across a boundary and lost to retrieval. Chunk size and overlap are CLI flags so their effect is measurable, not guessed.
- **Doc-level gold labels, chunk-level retrieval** — labeling gold *chunks* is brittle (chunk ids change with every chunking parameter); gold *documents* keep the eval set stable across sweeps.
- **Retrievers share one interface** (`retrieve(query, k) -> [(chunk, score)]`), so adding a hybrid or reranking retriever means implementing one method.
- **Token-overlap groundedness is a deliberate simplification** — it catches invented vocabulary but not wrong claims made of in-context words. The honest upgrade path is claim-level NLI or LLM-as-judge, noted in the code.

## Structure

```
corpus/            5 original policy documents (fees, transport, library, hostel, exams)
eval_set.json      26 questions with gold source docs, tagged lexical/paraphrase
rag_eval/core.py   chunking, TfidfRetriever, EmbeddingRetriever, metrics
rag_eval/generation.py  LLMClient protocol, StubLLM, OpenAI-compatible client, groundedness
run_eval.py        CLI runner
```

## Limitations

- 5-document corpus is a demonstration scale; metrics on it show *relative* retriever behavior, not production numbers.
- Groundedness proxy as above.
- No hybrid (lexical + dense) retriever yet — given each one's failure profile here, reciprocal-rank fusion of both is the natural next experiment.

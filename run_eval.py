"""Run retrieval evaluation over the corpus and eval set.

Usage:
    python run_eval.py                    # TF-IDF baseline (offline, no deps beyond sklearn)
    python run_eval.py --retriever embedding   # requires sentence-transformers
    python run_eval.py --generate         # also run generation + groundedness
                                          # (uses StubLLM unless LLM_BASE_URL is set)
"""
import argparse
import json
import os

from rag_eval.core import (EmbeddingRetriever, TfidfRetriever,
                           evaluate_retriever, load_corpus)
from rag_eval.generation import (RAG_PROMPT, OpenAICompatibleLLM, StubLLM,
                                 groundedness)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval-set", default="eval_set.json")
    ap.add_argument("--retriever", choices=["tfidf", "embedding"],
                    default="tfidf")
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()

    chunks = load_corpus(args.corpus, args.chunk_size, args.overlap)
    eval_set = json.load(open(args.eval_set))
    print(f"Corpus: {len(chunks)} chunks "
          f"(size={args.chunk_size}, overlap={args.overlap}) | "
          f"Eval questions: {len(eval_set)}\n")

    retriever = (TfidfRetriever(chunks) if args.retriever == "tfidf"
                 else EmbeddingRetriever(chunks))

    result = evaluate_retriever(retriever, eval_set)
    print(f"=== Retrieval metrics ({retriever.name}) ===")
    for k, v in result.hit_at.items():
        print(f"  Hit@{k}: {v:.3f}")
    print(f"  MRR:   {result.mrr:.3f}\n")

    misses = [q for q in result.per_question
              if q["rank_of_gold"] not in (1,)]
    if misses:
        print("Questions where gold doc was NOT ranked #1:")
        for q in misses:
            print(f"  rank={q['rank_of_gold']}  top1={q['top1']:<24} "
                  f"{q['question']}")
        print()

    if args.generate:
        llm = (OpenAICompatibleLLM() if os.environ.get("LLM_BASE_URL")
               else StubLLM())
        print(f"=== Generation ({llm.__class__.__name__}) ===")
        scores = []
        for item in eval_set[:5]:
            top = retriever.retrieve(item["question"], k=3)
            context = "\n\n".join(c.text for c, _ in top)
            if isinstance(llm, StubLLM):
                llm.context = top[0][0].text
            answer = llm.generate(RAG_PROMPT.format(context=context,
                                                    question=item["question"]))
            g = groundedness(answer, context)
            scores.append(g)
            print(f"  groundedness={g:.2f}  {item['question']}")
        print(f"  mean groundedness: {sum(scores)/len(scores):.3f}")


if __name__ == "__main__":
    main()

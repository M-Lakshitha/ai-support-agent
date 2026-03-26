# backend/rag/pipeline.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: answer policy and product questions using
# retrieval-augmented generation grounded in the knowledge base.
# ─────────────────────────────────────────────────────────────────────────────

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL  = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── Embedding model ───────────────────────────────────────────────────────────
# Choice: all-mpnet-base-v2
# Justification: MTEB benchmark shows it within 3-5% of OpenAI embeddings
# for semantic similarity on business/support text — at zero cost.
# Alternative (text-embedding-3-small) adds API cost without proportional gain
# for this domain.

EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"


@dataclass
class RAGResult:
    answer:          str
    source_chunks:   list = field(default_factory=list)
    source_ids:      list = field(default_factory=list)
    retrieval_scores: list = field(default_factory=list)
    hit_above_threshold: bool = True    # False = escalate, don't answer


class RAGPipeline:

    def __init__(self, docs_dir: Optional[str] = None, top_k: int = 3, min_similarity: float = 0.72):
        """
        top_k and min_similarity are passed in from config/thresholds.py.
        They are NOT hardcoded here — they come from evaluation.
        """
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # ChromaDB with cosine similarity
        # Cosine over L2: text embeddings carry meaning in direction not magnitude.
        # L2 penalises longer chunks unfairly.
        self._chroma = chromadb.Client()
        self._collection = self._chroma.get_or_create_collection(
            name="support_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

        if docs_dir:
            self._load_documents(docs_dir)

    # ── Document ingestion ────────────────────────────────────────────────────

    def _load_documents(self, docs_dir: str):
        path = Path(docs_dir)
        if not path.exists():
            logger.warning(f"Docs directory not found: {docs_dir}")
            return

        for doc_file in path.glob("*.txt"):
            text = doc_file.read_text(encoding="utf-8")
            chunks = self._chunk(text)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_file.stem}_{i}"
                # Avoid re-indexing if already in collection
                existing = self._collection.get(ids=[chunk_id])
                if not existing["ids"]:
                    embedding = self.embedding_model.encode(chunk).tolist()
                    self._collection.add(
                        ids=[chunk_id],
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{"source": doc_file.stem, "chunk_index": i}],
                    )
            logger.info(f"Loaded {len(chunks)} chunks from {doc_file.name}")

    def _chunk(self, text: str) -> list[str]:
        """
        Sentence-aware chunking with overlap.

        Why sentence-aware over fixed token:
        Fixed-token chunking cuts sentences mid-way: "Returns are accepted within 30 days of"
        That chunk is semantically incomplete. Sentence boundaries preserve meaning.

        Why overlap:
        Policy: "...items must be unworn. Tags must be attached for full refund..."
        If this splits between chunks, a query about "refund conditions" might miss
        the connection. Overlap sentences bridge the boundary.

        Chunk size (300 tokens) and overlap (2 sentences) are starting values.
        Run evaluation/metrics.py → evaluate_chunk_configs() to tune.
        """
        from nltk.tokenize import sent_tokenize
        try:
            import nltk
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
        except Exception:
            pass

        sentences = sent_tokenize(text)
        chunks, current, token_count = [], [], 0
        MAX_TOKENS = 300
        OVERLAP = 2

        for sentence in sentences:
            tokens = len(sentence.split())
            if token_count + tokens > MAX_TOKENS and current:
                chunks.append(" ".join(current))
                current = current[-OVERLAP:]
                token_count = sum(len(s.split()) for s in current)
            current.append(sentence)
            token_count += tokens

        if current:
            chunks.append(" ".join(current))

        return chunks

    # ── Retrieval ─────────────────────────────────────────────────────────────

    async def answer(self, query: str) -> RAGResult:
        query_embedding = self.embedding_model.encode(query).tolist()

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self.top_k, self._collection.count() or 1),
        )

        if not results["documents"] or not results["documents"][0]:
            return RAGResult(
                answer="I don't have specific information on that. Let me connect you with our support team.",
                hit_above_threshold=False,
            )

        chunks   = results["documents"][0]
        ids      = results["ids"][0]
        distances = results["distances"][0]  # ChromaDB returns distance (lower = more similar)

        # Cosine distance to similarity: similarity = 1 - distance
        similarities = [1.0 - d for d in distances]

        # Retrieval confidence gate:
        # If best chunk similarity is below threshold, don't attempt to answer.
        # A low-similarity retrieval produces hallucinated or nonsensical answers.
        # Threshold tuned via evaluation/metrics.py → evaluate_rag_threshold()
        if similarities[0] < self.min_similarity:
            logger.info(f"RAG similarity {similarities[0]:.3f} below threshold {self.min_similarity} — escalating")
            return RAGResult(
                answer="I don't have specific information on that. Let me connect you with our support team.",
                source_chunks=chunks,
                source_ids=ids,
                retrieval_scores=similarities,
                hit_above_threshold=False,
            )

        answer = await self._generate_answer(query, chunks)

        return RAGResult(
            answer=answer,
            source_chunks=chunks,
            source_ids=ids,
            retrieval_scores=similarities,
            hit_above_threshold=True,
        )

    async def _generate_answer(self, query: str, chunks: list[str]) -> str:
        context = "\n\n---\n\n".join(chunks)

        prompt = f"""You are a customer support agent for an e-commerce platform.
Answer the customer's question using ONLY the context provided below.

If the answer is not found in the context, respond exactly with:
"I don't have specific information on that. Let me connect you with our support team."

Do NOT use general knowledge. Do NOT invent policies.
The customer trusts you — only state what is in the context.

Context:
{context}

Customer question: {query}

Answer (2-3 sentences):"""

        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=300,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"RAG generation failed: {e}")
            return "I'm having trouble accessing that information right now. Let me connect you with our support team."

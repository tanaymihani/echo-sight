"""Settings for retrieval and the LLM backend. Every LLM setting can be overridden from .env."""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
# Quiet model loading in a CLI meant for screen readers.
for _name, _value in (("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("HF_HUB_VERBOSITY", "error"),
                      ("TRANSFORMERS_VERBOSITY", "error"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_name, _value)
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)      # a note at every start

PDF_PATH = Path(os.getenv("ECHO_PDF", ROOT / "data" / "code-student-conduct.pdf"))
INDEX_DIR = Path(os.getenv("ECHO_INDEX_DIR", ROOT / "index"))
# CPU by default: the models are small, and Apple-GPU (mps) memory runs out on 8 GB machines.
DEVICE = os.getenv("ECHO_DEVICE", "cpu")


@dataclass(frozen=True)
class RetrievalConfig:
    embed_model: str = "BAAI/bge-base-en-v1.5"
    chunk_size: int = 800              # max characters per chunk; chunks never cross a heading
    section_headers: bool = True       # prefix each chunk with its heading path before indexing
    mode: str = "hybrid"               # "dense", "bm25" or "hybrid" (reciprocal rank fusion)
    # A cross-encoder that also ranks the best passages. The searches find as much of the needed text without it, and it was
    # most of the search time (see EVALUATION.md). Only the scope gates below need its score.
    reranker: str | None = None
    candidates: int = 20               # pool size taken from each search
    # Everyday questions saved for each passage (echosight/passage_questions.json), searched next to its text, so a
    # question in a student's own words can find a rule written in policy words.
    passage_questions: bool = True
    # A reranker is one vote among the searches. If False it decides the final order alone, which works on questions
    # worded like the Code but buries the right passage for everyday ones.
    rerank_votes: bool = True
    # Search also with the question rewritten as the rule that would settle it: one short model call per question
    # (echosight/rag.py). The agent modes choose their own search words instead.
    rewrite: bool = True
    top_k: int = 8                     # passages given to the LLM (the agents' search tool returns 4)
    # STAIR-style table-of-contents routing (echosight/toc.py), as "provider:model", e.g.
    # "groq:openai/gpt-oss-20b". toc_fusion: "none" uses routing only for the scope gate below,
    # "candidates" adds it to the pre-rerank fusion, "final" fuses it with the reranked list,
    # "restrict" reranks only chunks of routed sections. Fusion did not help on the dev split.
    toc_router: str | None = None
    toc_k: int = 3
    toc_fusion: str = "none"
    # Scope gate: refuse without calling the LLM when the router finds no section AND the top rerank
    # score is below this. The router is only awaited when the score is low, so confident queries
    # pay no extra latency. Chosen on the dev split (0 of 79 answerable questions gated).
    toc_gate_score: float | None = 0.05

    @property
    def name(self) -> str:
        parts = [self.embed_model.split("/")[-1], f"{self.chunk_size}c", self.mode]
        if not self.section_headers:
            parts.append("no-headers")
        if self.passage_questions:
            parts.append("+questions")
        if self.reranker:
            parts.append("+" + self.reranker.split("/")[-1] + (" (vote)" if self.rerank_votes else ""))
        if self.toc_router:
            parts.append(f"+STAIR({self.toc_router.split('/')[-1]}, {self.toc_fusion})")
        return " ".join(parts)


RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Earlier searches, kept so that their results can be made again and compared with: the one until December 2026, and the one
# that the locked test of 26 December 2026 measured. The app's search is the second one without the reranker.
FIRST_SEARCH = RetrievalConfig(reranker=RERANKER, passage_questions=False, rerank_votes=False, rewrite=False, top_k=4)
TESTED_SEARCH = RetrievalConfig(reranker=RERANKER)


def ollama_url() -> str:
    """Ollama's own setting may leave out the http:// and the port, as in OLLAMA_HOST=127.0.0.1."""
    scheme, _, host = (os.getenv("OLLAMA_HOST") or "localhost").rstrip("/").rpartition("://")
    return f"{scheme or 'http'}://{host if scheme or ':' in host else host + ':11434'}/v1"


# OpenAI-compatible endpoints. Switch with ECHO_LLM_PROVIDER, or point ECHO_LLM_BASE_URL anywhere else.
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "small_model": "openai/gpt-oss-20b",        # for rewriting the question: faster, with free limits of its own
    },
    "ollama": {
        "base_url": ollama_url(),
        "key_env": None,
        "model": "qwen3.5:4b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
    },
}

# Groq's list prices for openai/gpt-oss-120b (console.groq.com/docs/models, read 2026-12-17), USD per token. The free tier
# costs nothing; these give what the same calls would cost without it.
PRICE_PER_TOKEN = {"prompt": 0.33 / 1e6, "completion": 0.71 / 1e6}


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "groq"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.2
    max_tokens: int = 800              # includes hidden reasoning tokens for reasoning models

    @property
    def local(self) -> bool:
        """The model runs on this computer: questions stay here, and it may take its time."""
        return self.provider == "ollama" or urlsplit(self.base_url or "").hostname in ("localhost", "127.0.0.1", "::1")

    @classmethod
    def from_env(cls, provider: str | None = None, model: str | None = None) -> "LLMConfig":
        """The model, address and key in .env belong to the provider named there: --provider ollama must not ask Ollama for
        Groq's model."""
        usual = os.getenv("ECHO_LLM_PROVIDER", "groq")
        provider = provider or usual
        own = os.getenv if provider == usual else lambda _name: None
        preset = PROVIDERS.get(provider, {})
        key_env = preset.get("key_env")
        return cls(
            provider=provider,
            model=model or own("ECHO_LLM_MODEL") or preset.get("model"),
            base_url=own("ECHO_LLM_BASE_URL") or preset.get("base_url"),
            api_key=own("ECHO_LLM_API_KEY") or (os.getenv(key_env) if key_env else None),
        )

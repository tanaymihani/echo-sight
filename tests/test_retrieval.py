import numpy as np
import pytest

from echosight import index, retrieval
from echosight.chunking import Chunk
from echosight.config import RetrievalConfig
from echosight.index import QuestionIndex, load_chunks
from echosight.retrieval import BM25Index, Retriever, saved_questions, text_key


def passage(n: int, text: str) -> Chunk:
    return Chunk(f"c{n}", text, f"RULE {n}", ("Standards of Conduct", f"RULE {n}"), n)


CHUNKS = (passage(0, "Possession of an incendiary device is prohibited."),
          passage(1, "Guests must be registered with the front desk."),
          passage(2, "Appeals are due within five business days."))


SAVED = [["can i have fireworks", "are sparklers ok"], ["can my friend stay over"], []]


class FakeEmbedder:
    """Each text's vector is written down here, so the test decides what is close to what."""
    VECTORS = {"can i have fireworks": (1, 0, 0), "are sparklers ok": (0.8, 0.6, 0), "can my friend stay over": (0, 1, 0),
               "firecrackers in my room?": (0.9, 0.1, 0)}

    def encode(self, texts, **_):
        one = isinstance(texts, str)
        found = np.array([self.VECTORS[t] for t in ([texts] if one else texts)], dtype=float)
        return found[0] if one else found


@pytest.fixture
def question_index(monkeypatch, tmp_path):
    monkeypatch.setattr(index, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(index, "embedder", lambda name: FakeEmbedder())
    return QuestionIndex(RetrievalConfig(), SAVED)


def test_a_passage_counts_as_its_closest_saved_question(question_index):
    found = question_index.search("firecrackers in my room?", 3)
    assert [i for i, _ in found] == [0, 1]                 # the passage without saved questions is never returned
    assert found[0][1] == pytest.approx(0.9)


def test_an_interrupted_build_is_finished_by_the_next_start(monkeypatch, tmp_path):
    class Interrupted(FakeEmbedder):
        def encode(self, texts, **_):
            raise KeyboardInterrupt

    monkeypatch.setattr(index, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(index, "embedder", lambda name: Interrupted())
    with pytest.raises(KeyboardInterrupt):
        QuestionIndex(RetrievalConfig(), SAVED)
    monkeypatch.setattr(index, "embedder", lambda name: FakeEmbedder())
    assert len(QuestionIndex(RetrievalConfig(), SAVED).vectors) == 3

    def half_written(self, **_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("chromadb.api.models.Collection.Collection.add", half_written)
        with pytest.raises(KeyboardInterrupt):
            QuestionIndex(RetrievalConfig(), SAVED, rebuild=True)
    assert len(QuestionIndex(RetrievalConfig(), SAVED).vectors) == 3


def test_models_on_disk_are_loaded_without_asking_the_internet():
    asked = []

    def load(name, local_files_only=False, device=None):
        asked.append(local_files_only)
        if local_files_only and name == "new":
            raise FileNotFoundError(name)
        return name

    assert index.from_disk_first(load, "known", device="cpu") == "known" and asked == [True]
    assert index.from_disk_first(load, "new", device="cpu") == "new" and asked == [True, True, False]


def test_saved_questions_belong_to_the_exact_text_of_a_passage():
    known = load_chunks(RetrievalConfig().chunk_size)
    saved = saved_questions(known)
    assert all(s["questions"] for s in saved)              # every passage of the current document has some
    assert saved_questions(CHUNKS) == [{"questions": [], "words": []}] * 3
    assert len({text_key(c) for c in known}) == len(known)


def test_everyday_words_find_a_passage_that_never_uses_them():
    saved = [{"questions": ["Can I set off fireworks?"], "words": ["sparklers"]}] + [{"questions": [], "words": []}] * 2
    question = "are fireworks or sparklers allowed"
    assert BM25Index(CHUNKS).search(question, 1)[0][1] == 0
    best, score = BM25Index(CHUNKS, saved=saved).search(question, 1)[0]
    assert best == 0 and score > 0


class Ranking:
    def __init__(self, *order):
        self.order = order

    def search(self, query, n):
        return [(i, 1.0 / (rank + 1)) for rank, i in enumerate(self.order)]


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs, activation_fn=None):
        return [self.scores[next(i for i, c in enumerate(CHUNKS) if c.text in text)] for _, text in pairs]


def fake_retriever(votes: bool) -> Retriever:
    retriever = object.__new__(Retriever)
    retriever.cfg, retriever.chunks = RetrievalConfig(rerank_votes=votes), CHUNKS
    retriever.dense, retriever.bm25, retriever.questions = Ranking(0, 1, 2), Ranking(0, 2, 1), Ranking(0, 1, 2)
    retriever.reranker, retriever.router = FakeReranker([0.1, 0.2, 0.9]), None
    return retriever


def test_the_reranker_is_one_vote_among_the_searches():
    voted = fake_retriever(votes=True).search("fireworks", k=3)
    assert [h.chunk.id for h in voted] == ["c0", "c2", "c1"]          # three searches put passage 0 first
    assert [h.score for h in voted] == [0.1, 0.9, 0.2]                # each hit keeps its own reranker probability
    alone = fake_retriever(votes=False).search("fireworks", k=3)
    assert [h.chunk.id for h in alone] == ["c2", "c1", "c0"]


def test_a_second_wording_adds_its_own_rankings():
    asked = []

    class Words(Ranking):
        def search(self, query, n):
            asked.append(query)
            return super().search(query, n)

    retriever = fake_retriever(votes=True)
    retriever.bm25 = Words(0, 2, 1)
    retriever.search("can i have sparklers", k=3)
    assert asked == ["can i have sparklers"]
    retriever.search("can i have sparklers", k=3, also="Possession of fireworks is prohibited.")
    assert asked[1:] == ["can i have sparklers", "Possession of fireworks is prohibited."]

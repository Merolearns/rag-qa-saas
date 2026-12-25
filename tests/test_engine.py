import engine


def make_chunks():
    docs = [
        (1, "Cats", "Cats are small domestic mammals. Cats sleep for twelve to sixteen hours a day. A group of cats is called a clowder."),
        (2, "Dogs", "Dogs are domestic mammals bred from wolves. Dogs need daily exercise and training. A dog's sense of smell is far stronger than a human's."),
        (3, "Birds", "Birds are warm-blooded vertebrates with feathers. Most birds can fly, but penguins and ostriches cannot. Birds lay hard-shelled eggs."),
    ]
    chunks = []
    for doc_id, name, text in docs:
        for i, piece in enumerate(engine.chunk_text(text)):
            chunks.append({"document_id": doc_id, "document_name": name,
                           "chunk_index": i, "text": piece})
    return chunks


def test_chunk_short_text_single_chunk():
    assert engine.chunk_text("Hello world. This is short.") == ["Hello world. This is short."]


def test_chunk_paragraph_aware():
    text = "Para one is here.\n\nPara two follows it.\n\nPara three ends it."
    chunks = engine.chunk_text(text, size=40)
    assert len(chunks) >= 2
    assert all(len(c) <= 40 for c in chunks)


def test_chunk_long_paragraph_splits_with_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = engine.chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_empty():
    assert engine.chunk_text("   \n\n  ") == []


def test_tokenize_removes_stopwords():
    tokens = engine.tokenize("What is the capital of France?")
    assert "what" not in tokens and "the" not in tokens
    assert "capital" in tokens and "france" in tokens


def test_bm25_ranks_relevant_first():
    index = engine.Index(make_chunks())
    hits = index.search("how long do cats sleep")
    assert hits and hits[0]["document_name"] == "Cats"
    assert hits[0]["score"] > 0


def test_bm25_no_match_returns_empty():
    index = engine.Index(make_chunks())
    assert index.search("quantum entanglement photon") == []


def test_answer_with_citations():
    result = engine.answer_question("How many hours do cats sleep?", make_chunks())
    assert result["found"] is True
    assert "Cats" in result["answer"]
    assert "\u00a7" in result["answer"]
    assert result["citations"]
    assert result["citations"][0]["document_name"] == "Cats"
    assert "score" in result["citations"][0]
    assert "snippet" in result["citations"][0]


def test_answer_below_threshold():
    result = engine.answer_question(
        "What is the GDP of Antarctica in 1902?", make_chunks())
    assert result["found"] is False
    assert result["answer"] == "" and result["citations"] == []


def test_answer_empty_corpus():
    result = engine.answer_question("Anything at all?", [])
    assert result["found"] is False


def test_render_bar_svg_escapes():
    svg = engine.render_bar_svg([("<b>x</b>", 3)])
    assert svg.startswith("<svg") and "&lt;b&gt;" in svg
    assert "<b>x</b>" not in svg


def test_render_bar_svg_empty():
    svg = engine.render_bar_svg([])
    assert "No documents yet" in svg

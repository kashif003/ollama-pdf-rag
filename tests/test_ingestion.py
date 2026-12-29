from pdf_rag import ingestion


def test_to_sentences_tidies_whitespace_and_keeps_punctuation():
    assert ingestion.to_sentences("Costs rose  3.5%\nin 2019-2020. Why?  Nobody knows.") == [
        "Costs rose 3.5% in 2019-2020.",
        "Why?",
        "Nobody knows.",
    ]


def test_empty_pages_are_skipped_but_numbering_is_kept():
    assert ingestion.chunk_pages(["One.", " \n", "Three."]) == [
        {"sentences": ["One."], "page_number": 1},
        {"sentences": ["Three."], "page_number": 3},
    ]


def test_long_pages_are_split_without_losing_words():
    sentences = ["a b c", "d e", "f g h i j k"]
    assert ingestion.group_sentences(sentences, max_words=5) == [
        ["a b c", "d e"],
        ["f g h i j"],
        ["k"],
    ]

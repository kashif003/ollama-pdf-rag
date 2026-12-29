from pdf_rag.prompts import build_prompt


def test_prompt_contains_question_page_numbers_and_text():
    chunks = [
        {"sentences": ["First.", "Second."], "page_number": 3},
        {"sentences": ["Third."], "page_number": 7},
    ]
    result = build_prompt("What happened?", chunks)
    assert "[Page 3]\nFirst. Second." in result
    assert "[Page 7]\nThird." in result
    assert "Question: What happened?" in result

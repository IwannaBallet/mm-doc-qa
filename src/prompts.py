"""One prompt for all three conditions, so only the input form changes."""

SYSTEM = (
    "You answer questions about pages from company financial reports. "
    "Read the document carefully. When the answer needs a calculation, do it step by step. "
    "Finish with one line of JSON only, in this exact form: "
    '{"answer": <answer>, "scale": "<scale>"} '
    "where <answer> is a number, a string, or a list of strings for multi-span answers, "
    'and <scale> is one of "", "thousand", "million", "billion", "percent". '
    "Do not round unless the document does."
)


def user_text(question: str, doc_text: str | None) -> str:
    if doc_text is None:  # condition C: the document arrives as images
        return f"The document pages are shown in the images.\n\nQuestion: {question}"
    return f"Document:\n{doc_text}\n\nQuestion: {question}"

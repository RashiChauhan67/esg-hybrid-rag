from PIL import Image

from src.dense_retriever import RetrievedPage


def make_page(page_id: str, rank: int, retriever: str = "dense", ocr_text: str = "") -> RetrievedPage:
    """Build a minimal RetrievedPage for tests (1x1 blank image, no PDF on disk)."""
    return RetrievedPage(
        page_id=page_id,
        company="ACME",
        year=2020,
        page_number=rank,
        pdf_path="",
        image=Image.new("RGB", (1, 1)),
        ocr_text=ocr_text,
        score=1.0 / rank,
        rank=rank,
        retriever=retriever,
    )

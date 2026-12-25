import fitz  # PyMuPDF

from app.core.config import PAGE_IMAGE_DIR
from app.services.user_storage_service import get_user_page_image_dir


def generate_page_images(
    pdf_path: str,
    doc_id: str,
    user_id: int | None = None,
    progress_callback=None,
):
    """
    Converts PDF pages into images.

    When user_id is provided, images are stored in
    that user's isolated storage directory.
    """

    doc = fitz.open(pdf_path)

    if user_id is not None:
        base_dir = get_user_page_image_dir(user_id)
    else:
        base_dir = PAGE_IMAGE_DIR

    doc_folder = base_dir / doc_id

    doc_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_paths = []

    total_pages = len(doc)
    for page_num in range(total_pages):
        page = doc.load_page(page_num)

        matrix = fitz.Matrix(2, 2)

        pix = page.get_pixmap(matrix=matrix)

        image_path = doc_folder / f"page_{page_num + 1}.png"

        pix.save(str(image_path))

        image_paths.append(
            {
                "page_number": page_num + 1,
                "image_path": str(image_path),
            }
        )
        if progress_callback is not None:
            progress_callback(page_num + 1, total_pages)

    doc.close()

    return image_paths


def indexed_preview(user_id: int, doc_id: str, number: int):
    """New uploads keep preview metadata and images with the committed index."""
    import json
    import hashlib
    import os
    import tempfile
    from pathlib import Path
    from app.services.user_storage_service import (
        get_user_storage_dir,
        get_user_upload_dir,
    )
    from app.services.vector_store_service import vectorstore_read_lock
    from app.services.pdf_service import pdf_lock, check_page_size
    from app.services.performance_service import measure

    folder = get_user_storage_dir(user_id) / "vectorstores" / doc_id
    if (
        folder.is_symlink()
        or folder.resolve().parent
        != (get_user_storage_dir(user_id) / "vectorstores").resolve()
    ):
        raise ValueError("Unavailable preview")
    if not folder.is_dir():
        return None
    with vectorstore_read_lock(user_id, doc_id):
        manifest = folder / "source.json"
        if not manifest.is_file():
            return None
        dest = folder / f"page_{number}.png"
        if dest.is_symlink() or manifest.is_symlink():
            raise ValueError("Unavailable preview")
        if dest.is_file():
            return dest.read_bytes()
        with pdf_lock, measure("preview.render", document_id=doc_id, user_id=user_id):
            if dest.is_file():
                return dest.read_bytes()
            info = json.loads(manifest.read_text())
            uploads = get_user_upload_dir(user_id).resolve()
            source = (uploads / info["file"]).resolve()
            if (
                source.parent != uploads
                or not 1 <= number <= info["result"]["total_pages"]
            ):
                raise ValueError("Unavailable preview")
            with source.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != info["sha256"]:
                    raise ValueError("Unavailable preview")
            with fitz.open(source) as pdf:
                page = pdf[number - 1]
                check_page_size(page, 2)
                data = page.get_pixmap(matrix=fitz.Matrix(2, 2)).tobytes("png")
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                try:
                    temp.write(data)
                    temp.flush()
                    os.replace(temp.name, dest)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
            return data

"""Read only the owner's document readiness for voice conversation."""
import json

from app.services.document_registry_service import document_artifacts_available
from app.services.user_storage_service import get_user_storage_dir


def voice_document_state(user_id, active):
    if active:
        return "ready" if document_artifacts_available(active, user_id)[0] else "unavailable"
    directory = get_user_storage_dir(user_id) / "upload_jobs"
    try:
        latest = max(directory.glob("*.json"), key=lambda path: path.stat().st_mtime_ns, default=None)
        if latest:
            status = json.loads(latest.read_text()).get("status")
            if status == "processing":
                # The upload worker owns this lease until completion.
                import fcntl
                with (directory.parent / ".ingestion.lock").open("a+") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return "processing"
                return "failed"
            if status == "failed":
                return "failed"
    except (OSError, ValueError, TypeError):
        pass
    return "missing"

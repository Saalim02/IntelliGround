"""Review the saved synthetic panel artifacts without repeating generation."""

import json
import os
import sys
from pathlib import Path
from run_stage3 import runtime
from app.services.evaluation.document_panel_judge import verify_panel

directory = Path(sys.argv[1])
rows = [
    json.loads(line)
    for line in (directory / "blocker_results.jsonl").read_text().splitlines()
]
evidence = [
    dict(page_number=i, chunk_id=36 + i, text=text)
    for i, text in enumerate(
        (
            "The training workshop starts at 09:17 in Room Two.",
            "Attendees must bring photo identification.",
            "The workshop concludes at 16:30.",
        ),
        1,
    )
]
for lang in sorted({r.get("language") for r in rows if r.get("language")}):
    panel = {}
    for r in rows:
        if r.get("language") == lang and r.get("status") == "success":
            panel.update(
                {
                    k: v
                    for k, v in r["output"].items()
                    if k
                    in {
                        "short_summary",
                        "detailed_summary",
                        "topics",
                        "main_conclusions",
                        "questions",
                        "evidence",
                    }
                }
            )
    if not panel:
        continue
    try:
        verify_panel(panel, evidence, lang, os.getenv("OPENAI_API_KEY", ""))
        result = dict(language=lang, status="success")
    except Exception as exc:
        result = dict(
            language=lang, status="error", category=getattr(exc, "category", None)
        )
    print(json.dumps(result), flush=True)
    with (directory / "independent_panel_review.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")

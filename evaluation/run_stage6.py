"""Paid synthetic language rendering probes, using the same provider gateway as the route."""
import time
import os
from run_stage3_blocker import runtime, trace_synthetic_provider_calls
trace_synthetic_provider_calls()
from app.services.panel_language_service import render_panel
from app.services.llm_service import get_llm
from app.services import panel_language_service
from app.services.llm.base import LLMProviderError
from app.services.language_detection_service import detect_text_language

evidence = [{"chunk_id":1,"page_number":1,"text":"The training workshop starts at 09:17 in Room Two."}]
texts = {
 "ml": ("പരിശീലന ശില്പശാല രാവിലെ 09:17 ന് മുറി രണ്ടിൽ ആരംഭിക്കും.", "ശില്പശാല എപ്പോൾ തുടങ്ങും?", "ശില്പശാലയുടെ സമയം"),
 "kn": ("ತರಬೇತಿ ಕಾರ್ಯಾಗಾರ ಬೆಳಗ್ಗೆ 09:17 ಕ್ಕೆ ಕೊಠಡಿ ಎರಡರಲ್ಲಿ ಆರಂಭವಾಗುತ್ತದೆ.", "ಕಾರ್ಯಾಗಾರ ಯಾವಾಗ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ?", "ಕಾರ್ಯಾಗಾರದ ಸಮಯ"),
 "hi": ("प्रशिक्षण कार्यशाला सुबह 09:17 बजे कमरा दो में शुरू होती है।", "कार्यशाला कब शुरू होती है?", "कार्यशाला का समय"),
 "en": ("The training workshop starts at 09:17 in Room Two.", "When does the workshop start?", "Workshop time"),
}
for src,target in [("ml","kn"),("kn","hi"),("hi","mr"),("ml","pa"),("en","ur")]:
    summary,question,title=texts[src]
    panel={"status":"success","response_language":src,"short_summary":summary,"detailed_summary":summary,"evidence":evidence,
           "topics":[{"title":title,"explanation":summary,"topic_id":"topic","question_id":"topic","canonical_question":"Workshop time","evidence":evidence}],
           "questions":[{"question":question,"question_id":"question","canonical_question":"When does the workshop start?","evidence":evidence}]}
    start=time.monotonic()
    try:
        result=render_panel(panel,evidence,target,os.environ["OPENAI_API_KEY"])
        print(src,target,round((time.monotonic()-start)*1000),result["short_summary"],result["questions"][0]["question"],result["topics"][0]["title"],flush=True)
    except Exception as e:
        print(src,target,"FAILED",type(e).__name__,getattr(e,"category",None),flush=True)

"""Opt-in voice acceptance using synthetic PDF and live semantic planning, RAG and Timbre."""
import hashlib
import os
import time
import uuid

from run_stage3_blocker import runtime, fitz, init_db, SessionLocal, User, Document, create_and_save_vectorstore, save_active_document, events
from app.models.query_models import QueryRequest
from app.services.rag_orchestration_service import run_document_query
from app.services.gnani_timbre_service import stream_speech
from app.services.language_detection_service import detect_voice_language
import asyncio

init_db()
path=runtime/"schedule.pdf"
with fitz.open() as pdf:
    pdf.new_page().insert_text((40,90),"Chapter two: The training workshop starts at 09:17 in Room Two.\nDinner is scheduled at 19:30. Bring photo identification.")
    path.write_bytes(pdf.tobytes())
with SessionLocal() as db:
    user=User(email=f"{uuid.uuid4()}@example.org",is_active=True)
    db.add(user)
    db.commit()
    uid=user.id
    context=""
    previous="en"
    cases=[
        ("no_pdf_hearing","Can you hear me?","en"),
        ("compound","Hey, hello! How are you? Can you hear me?","en"),
        ("meal","ನೀವು ಊಟ ಮಾಡಿದ್ದೀರಾ?","kn"),
        ("activity","तुम अभी क्या कर रहे हो?","hi"),
        ("dinner_schedule","What time is dinner according to the uploaded event schedule?","en"),
        ("followup","And where does the workshop take place?","en"),
    ]
    for index,(name,question,detected) in enumerate(cases):
        if index==1:
            with fitz.open(path) as pdf:
                text=pdf[0].get_text()
            create_and_save_vectorstore([Document(page_content=text,metadata=dict(doc_id="stage6-voice",file_name=path.name,page_number=1,chunk_id=1))],uid,"stage6-voice")
            save_active_document("stage6-voice",path.name,uid,evidence_language="en",response_language="ml",source_path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),total_pages=1)
        if os.getenv("VOICE_CASES") and name not in os.environ["VOICE_CASES"].split(","):
            continue
        detection=detect_voice_language(question,previous,detected)
        previous=detection["language"]
        request=QueryRequest(question=question,query_language=previous,response_language=previous,response_length="short",conversation_context=context,use_semantic_intent=True)
        request._voice_document_state="missing" if index==0 else "ready"
        start=time.monotonic()
        events.clear()
        try:
            result=run_document_query(request,user,endpoint="/api/voice")
            answer=result.get("answer") or result.get("message")
            print(name,result.get("status"),result.get("question_type"),result.get("response_language"),round((time.monotonic()-start)*1000),answer,[(e.get("page_number"),e.get("chunk_id")) for e in result.get("evidence",[])],[(e.get("provider"),e.get("fallback_triggered")) for e in events],flush=True)
            if result.get("answer"):
                context+=f"User: {question}\nAssistant: {answer}\n"
                if result.get("evidence"):
                    context+="Assistant evidence pages: 1\n"
            if name=="meal" and result.get("answer"):
                async def speech():
                    started=time.monotonic()
                    async for chunk in stream_speech(answer,language=previous):
                        if chunk.get("audio"):
                            print("Timbre first PCM",round((time.monotonic()-started)*1000),len(chunk["audio"]),flush=True)
                            break
                asyncio.run(speech())
        except Exception as exc:
            print(name,"FAILED",type(exc).__name__,getattr(exc,"category",None),flush=True)

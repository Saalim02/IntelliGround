# IntelliGround implementation progress

## Stage 1 — Evon generation and OpenAI fallback

Stage 1 implementation and live smoke verification are complete. The new Gnani key resolved the previous HTTP 403. Stages 2–4 await approval.

- Provider routing lives in `app/services/llm/`. The router distinguishes provider failures, safety refusals, and valid grounded refusals. It uses bounded retries with jitter, a process-local circuit breaker, and a single recovery probe. Candidate validation participates in routing, so fallback reuses the same prompt, evidence, conversation context, and response-language selection.
- Shared text and voice QA, intent and security classifiers, query translation, summaries, topics, suggested questions, and legacy summary and question endpoints use this gateway. Query follow-up resolution remains deterministic. Evaluation judges use their separate OpenAI `EVALUATION_MODEL` across generation providers. Only the accepted answer evaluation is persisted.
- The voice session collects provider tokens before grounding and release. A cancelled turn cannot start fallback or deliver stale results. The session serializes provider reads across turns. A TTS failure after audio begins interrupts playback through the existing WebSocket protocol. A synchronous provider read can stay active until a chunk arrives or its read timeout expires.
- Test setup creates a temporary SQLite database, storage root, and log directory before importing the app. Upload extraction uses the same AnyIO thread-pool seam as the ASGI test client, resolving the reproducible malformed-PDF hang in this environment without excluding tests.

### Gnani contract and live probe

- [Quickstart](https://docs.gnani.ai/api/LLM/quickstart) specifies `evon-v3.5`, `POST https://api.vachana.ai/v1/chat/completions`, and an LLM-scoped Gnani key. The adapter uses bearer authentication and turns thinking off for the documented default model. Gnani’s product material also describes v3.3 as an open-weight release. This deployment uses the identifier from the API reference.
- [Chat Completions](https://docs.gnani.ai/api/LLM/chat-completions), [streaming](https://docs.gnani.ai/api/LLM/streaming), and [structured output](https://docs.gnani.ai/api/LLM/structured-outputs) document role/content messages, replies in `choices`, optional token usage, SSE, JSON objects, and JSON Schema.
- [Limits](https://docs.gnani.ai/api/LLM/limits) lists 64K context on Free and Pay-as-you-go and 128K on Enterprise. The self-serve tiers document one concurrent request, 60 requests per minute, and 100,000 tokens per day. [Errors](https://docs.gnani.ai/api/LLM/errors) covers gateway and model error bodies, scope failures, quota errors, and safety refusals. The [language reference](https://docs.gnani.ai/api/LLM/indian-languages) lists Odia and omits Urdu. The registry remains authoritative for application languages.
- The initial December 17, 2026 probe returned HTTP 403 from Evon in 1,487 ms. The recheck below used the updated backend credentials.

### Live verification with the updated key — December 17, 2026

Five live requests used synthetic inputs. Latencies are wall-clock measurements from single probes.

| Check | Actual result | Latency |
| --- | --- | ---: |
| Evon v3.5 authentication, structured JSON, and multilingual generation | The production provider gateway accepted a schema-validated object from Evon. Each of the 11 fields used its expected script and matched an expected translation of “Thank you,” including Urdu. The response used 326 tokens. | 1,266 ms |
| Timbre v2.5 REST TTS | Synthesized an English sentence into a decodable, 1.12-second WAV recording. | 723 ms |
| Prisma v3.0 REST STT | Transcribed the Timbre recording with an exact word match after ignoring case and punctuation. | 570 ms |
| Automatic OpenAI fallback and citation preservation | A locally injected Evon connection failure triggered a live OpenAI answer through the shared RAG orchestration. Both providers received identical messages. The answer used the expected time from the synthetic source, retained chunk 10 and its page 2 citation and image URL, and performed one retrieval and one evaluation. The response used 475 tokens. | 2,558 ms |
| Automatic Evon recovery and live streaming | After a shortened, probe-only circuit cooldown, the next call used Evon as the half-open probe. It streamed the expected reply, received a `stop` finish reason, and closed the circuit. The response used 134 tokens. | 620 ms total, 617 ms to first token |

The outage was injected locally. The fallback and recovery completions used live providers. Retrieval data and citation fixtures were synthetic, and the evaluation seam used a deterministic check against the known source fact. Account quotas, broad multilingual accuracy, browser audio, and Prisma/Timbre WebSockets were outside this smoke run. No blocker remains for the requested Stage 1 checks.

### Resume

1. Keep an LLM-scoped Gnani key configured and retain the evaluation/fallback OpenAI key. Use `.env.example` for configuration defaults.
2. Run the isolated validation commands from the repository root.

   ```bash
   timeout 120 ./.venv/bin/python -m pytest -q tests/test_llm_providers.py tests/test_intent_orchestration.py tests/test_voice_route.py tests/test_upload_page_guardrail.py
   timeout 150 ./.venv/bin/python -m pytest -q -o faulthandler_timeout=20
   npm --prefix frontend/intelliground-web run build
   npm --prefix frontend/intelliground-web run lint
   git diff --check
   ```

3. Stage 2 can build on the existing embedding manifests, retrieval indexes, and shared RAG entry point once approved. Text requests use per-attempt HTTP timeouts. The stream checks elapsed time at chunk boundaries, and a blocked socket read is bounded by its read timeout.

### Validation

- Full isolated backend suite passed 751 tests with two dependency deprecation warnings. The four upload-page guardrail tests ran in the suite, including malformed-PDF cleanup.
- Frontend TypeScript check and Vite production build passed. Oxlint completed with 13 existing warnings. Python compilation and `git diff --check` passed.
- The Stage 1 runs left the original SQLite database and audit log timestamps unchanged. Existing tracked edits, deletions, and untracked files were preserved.

### Stage 1 files

- Routing and provider adapters in `app/services/llm/{base,evon_provider,fallback,provider_factory}.py`.
- Generation and telemetry in `app/services/{answer_service,document_intelligence_service,language_registry,question_suggestion_service,rag_orchestration_service,retrieval_service,summary_service,voice_intent_service,gnani_timbre_service}.py`, `app/services/security/semantic_guardrail.py`, and `app/services/observability/langsmith_service.py`.
- API and storage in `app/main.py`, `app/api/routes/{document_intelligence,summary,upload,voice}.py`, `app/core/{config,database}.py`, and `app/services/document_registry_service.py`.
- Test isolation and regression tests in `tests/{conftest,test_llm_providers,test_intent_orchestration,test_voice_route}.py`.
- Deployment and configuration in `docker-compose.yml`, `.env.example`, `README.md`, and this progress file.

## Conversational voice upgrade — December 17, 2026

The separately requested voice work is implemented. Subjective listening and real-room acceptance remain open. The multilingual RAG stage has not been started. Existing indexes, embeddings, evaluation configuration, provider order and database schema are unchanged.

### Diagnosis and routing

- A bare “Did you have lunch?” reproduced the generic local DOCUMENT_QUERY default. With a PDF, the old orchestration explicitly overrode semantic non-retrieval decisions for that default. Without a PDF, the same default could lead to upload guidance. Exact “Hi” already matched the local greeting rule. Another shortcut routed emotional words away from retrieval even when the utterance included a substantive question. The legacy free-form small-talk prompt could also invite general knowledge.
- Both voice transports use the same guarded QA entry point. The live voice switch now invokes a voice-only planner after input validation. Reliable, whole-utterance controls bypass the provider. Other turns use one structured Evon v3.5 decision through the existing gateway with automatic OpenAI fallback. The model selects an intent, optional greeting, cue, delivery, language change and optional social continuation. Its input includes up to three short prior questions and an evidence-presence flag. It cannot insert factual prose into a social response. Localized clauses are composed and output-checked. This intentionally limits the variety of open-ended conversation. The ordinary text routing path remains separate.
- The assistant introduces itself on connection. Reconnection reuses the session and suppresses another introduction. Social responses, upload help, live-information limits and unclear speech need no retrieval or evaluation. Document questions, topics, summaries and contextual explanations stay on authorized QA with evidence, output checks, language checks, evaluation and page citations. Summaries use the shared retrieved evidence and can miss material outside that evidence. A mixed greeting is added separately to a released answer. No unvalidated LLM stream reaches audio.
- Voice memory reads up to 16 recent user/assistant rows scoped to the owner and conversation. The last evidenced exchange anchors follow-ups across brief social detours. Repeating a grounded explanation re-runs QA, so wording and retrieved pages can change. Selected output language persists independently of input detection. Voice allows en, kn, hi, ta, te, ml, mr, gu, bn and pa. Urdu remains text-only. The provider matrix in the registry still distinguishes configured mappings from account verification.
- Automatic tone is a per-turn interpretation of text and recent context. There is no emotional profile or invented probability. Happy/excited cues favor warmth, sadness favors gentle phrasing, confusion favors short steps, and angry/frustrated cues favor calm responses. A manual style changes delivery. The system cannot produce a verified acted angry or dramatic performance. It uses a restrained substitute.

### Speech contract and verification

Checked the official [Prisma streaming reference](https://docs.gnani.ai/api/STT/stt-websocket.md), [Prisma v3](https://docs.gnani.ai/api/STT/models/prisma-v3.md), [Timbre realtime](https://docs.gnani.ai/api/TTS/tts-websocket.md), [REST](https://docs.gnani.ai/api/TTS/tts-inference.md), [voice catalogue](https://docs.gnani.ai/api/TTS/available-voices.md), [limits](https://docs.gnani.ai/api/TTS/limits.md) and [audio tags](https://docs.gnani.ai/api/TTS/tts-audio-tags.md).

- Prisma v3 accepts automatic language detection and returns VAD/segment events. Its documented realtime transcript and the live response provided no acoustic emotion, sentiment, prosody or calibrated speech confidence. The observed transcript included a segment ID, final flag, detected language, duration and latency. Optional numeric confidence below 0.5 triggers a repeat prompt when present. That cutoff is an application heuristic. The default transcribe format was retained.
- Timbre v2.5 documents 42 voices across ten languages with a preferred language per voice. The adapter validates catalogue membership and sends voice, language, model, text, audio format and an optional numeric speed within 0.85–1.15. No verified emotion, pitch, energy, emphasis, pause, SSML or custom prosody controls were found for v2.5. Audio tags are a v3 feature. No named acted emotion is certified for any voice/language pair. Only Kaveri in English was acoustically sampled here. The other combinations have catalogue and automated coverage only.
- Speech uses a cleaned copy, leaving formatted text and evidence visible. Long streaming input is divided at the 2,048-character limit. Streaming failure before audio can use REST, including a neutral retry on speed rejection. Partial audio is never replayed. If speech fails, the text remains available.
- The microphone requests echo cancellation, noise suppression and automatic gain control. The worklet gates short transients with 32 ms frames, a four-frame look-back and a speech tail. Muting sends silence. Browser playback uses a gain node, ordered scheduling, generation/phase/sequence deduplication and immediate cancellation. The server consumes finals while another turn runs, prefers segment IDs, bounds duplicate history, filters likely self-echo and cancels obsolete workers via the existing gateway. A synchronous provider read may still hold its lock until a chunk or timeout. Short speech can be missed and nearby voices can still trigger recognition.

### Measurements

These are single synthetic smoke measurements unless stated otherwise. They are not service-level estimates.

| Probe | Before | After |
| --- | --- | --- |
| Local routing, average of 1,000 calls each | Lunch 0.177 ms, greeting 0.018 ms, identity 0.050 ms | Lunch 0.108 ms, greeting 0.029 ms, identity 0.045 ms, including the new local plan |
| Kaveri normal streaming, identical English text | 681 ms first PCM, 2,010 ms complete | 658 ms first PCM, 2,276 ms complete |
| Streaming Evon, different short prompts | Stage 1 first token 617 ms, total 620 ms | 656 ms first token, total 678 ms |
| Cross-language retrieval | No comparable pre-change sample | 57.17 ms first query after indexing, 2.17 ms repeat. Cached E5 model, three English chunks, Hindi question, three dense matches, zero sparse matches, reranking off. Page 2 ranked first. A separate Evon stream returned 09:17 from that evidence. |
| End of input to final transcript | Stage 1 REST used 570 ms on a different recording | Prisma WebSocket returned an exact phrase at 879 ms after final input frame, with provider latency field 940 ms. No separate processing event, so the endpointing component could not be isolated. Configured silence is 700 ms. |
| Stop control | No comparable sample | Headless Chromium took 0.2 ms from click dispatch to calling Web Audio stop. Physical drain time and speech-onset latency remain unmeasured. |

The live Kannada meal classification took 1,432 ms. A mixed English greeting and chapter request took 588 ms and retained the question. Evon initially inferred excitement from the greeting, leading to a neutral guard. For a separate synthetic no-PDF turn, an in-process WebSocket client used a test identity, temporary SQL and storage, real Prisma, Evon with fallback disabled for attribution, and real Timbre. “Have you had anything to eat today?” initially produced WELLBEING. Tightening the semantic instructions produced MEAL on the retest, with no evidence. The first run reached transcript/text/first PCM/completion at 820/2,078/2,847/4,265 ms. The retest reached 862/1,916/2,551/4,425 ms. The retest interval from transcript to text was 1,054 ms including planning and persistence. Text to first PCM was 635 ms. The client did not play this audio through a speaker. No comparable full pre-upgrade trace exists. Browser timing logs record scheduled playback and completion, which cannot establish actual first audible sound.

Kaveri, en-IN, “We can take this one step at a time.” Streaming except where marked. The synthetic PCM was measured in memory.

| Intended wording/delivery | Speed | First audio / completion in ms | Audio seconds |
| --- | ---: | ---: | ---: |
| Neutral | default | 658 / 2276 | 1.92 |
| Cheerful | 1.04 | 641 / 2119 | 1.92 |
| Excited | 1.10 | 644 / 2086 | 1.92 |
| Gentle | 0.91 | 596 / 1918 | 2.08 |
| Serious, buffered REST | 0.96 | 1502 / 1502 | 1.92 |
| Frustration-aware | 0.93 | 556 / 2497 | 2.08 |
| Simplified | 0.87 | 690 / 2063 | 2.08 |

Some slower outputs lasted longer. Equal durations for other settings and provider acceptance do not establish perceived expression. No subjective listening pass is claimed.

### Validation and resume

- 897 backend tests passed in 18.71 s with two dependency deprecation warnings. The suite covers all configured voice languages, mixed intent, social bypass, multilingual evidence, fallback, cancellation, STT/TTS failure, authorization and memory isolation. Deterministic provider fixtures simulate failure modes. The live OpenAI fallback check is from Stage 1. No live outage was induced in this upgrade.
- TypeScript and Vite production build passed. Oxlint exited successfully with 11 warnings in App and EvaluationDrawer. Python undefined/unused-name checks for the touched services and voice route and Git whitespace checks passed.
- Headless Chromium passed with a fake microphone and synthetic backend/WebSocket events. The real React component and AudioWorklet produced PCM frames. The test exercised mute, duplicate suppression, stop, stale audio rejection, evidence display, reconnect and session reuse. It did not test a physical room or live browser-to-provider call.
- Backend files include app/api/routes/voice.py and app/services/{voice_dialogue,voice_phrases,voice_intent_service,emotion_detection_service,conversation_service,answer_service,rag_orchestration_service,gnani_timbre_service}.py. The UI is frontend/intelliground-web/src/VoiceAgent.tsx. Tests are tests/{test_voice_dialogue,test_emotion_detection,test_intent_orchestration}.py and tests/voice_browser.cjs. This file contains the handoff. No project dependency was added.

```bash
python -m pytest -q tests/test_voice*.py tests/test_intent_orchestration.py tests/test_emotion_detection.py
timeout 150 python -m pytest -q -o faulthandler_timeout=20
npm --prefix frontend/intelliground-web run build
npm --prefix frontend/intelliground-web run lint
git diff --check
npm --prefix frontend/intelliground-web run dev -- --host 127.0.0.1 --port 5278 --strictPort
```

Run the browser check from a second terminal with Playwright and Chromium installed. The smoke run used Playwright 1.66.0 in a temporary npm prefix and CHROMIUM_PATH pointing to the existing Chromium headless shell. NODE_PATH can point to that prefix’s node_modules.

```bash
node tests/voice_browser.cjs
```

### Pending manual acceptance

1. Use a test account, Kaveri, English, headphones, and a fixed volume. Generate the six comparison clips below only when ready to listen. This makes six billable REST requests and saves synthetic WAVs in a new temporary directory. Compare in shuffled order before looking at the mapping.
2. Record perceived tempo, pronunciation, intelligibility, pauses, naturalness, warmth, appropriateness and any artifacts for each clip. Repeat with a fluent listener and a preferred voice for each deployment language. Mark indistinguishable styles as unverified.
3. In voice mode, compare a neutral question, sharing good news, excitement, sadness, a serious request and frustration. Check that word choice fits the cue, corrections remain calm, and a repeated PDF explanation cites supporting pages. Verify that a spoken language switch survives a follow-up and a short social detour.
4. Repeat with speakers, normal room noise, keyboard clicks and another person speaking. Interrupt mid-answer, mute, reconnect and end. Check for self-transcription, clipped consonants, stale sound, duplicate introductions and microphone release. Measure acoustic response and interruption using synchronized microphone and speaker loopback before setting a latency target.

```bash
LANGSMITH_TRACING=false python - <<'PY'
import logging, random, tempfile
from pathlib import Path
logging.disable(logging.CRITICAL)
from app.services.gnani_timbre_service import synthesize_speech
folder = Path(tempfile.mkdtemp(prefix="ig-listen-"))
styles = ["neutral", "warm", "enthusiastic", "empathetic", "calm", "reassuring"]
random.shuffle(styles)
for i, style in enumerate(styles):
    wav, _ = synthesize_speech("We can take this one step at a time.", language="en", voice="Kaveri", emotion=style)
    (folder / f"{i}.wav").write_bytes(wav)
(folder / "mapping.txt").write_text("\n".join(f"{i} {s}" for i, s in enumerate(styles)))
print(folder)
PY
```

## Stage 2 — December 18, 2026

### Resume checkpoint 1

The original 135 deterministic cases moved from 24 failed and 111 passed to 135 passed. Chromium reproduced missing restored IDs before changes and now passes restoration, two selector changes, submission and edit invalidation. The earlier broader run found 19 compatibility failures. Next address numeric-only language validation, incomplete test document metadata, question source quotes and direct-page errors. Run from the repository root with the existing virtual environment.

```bash
d=$(cat /tmp/igvoicepath)
python -m pytest -q tests/test_stage2_languages.py
bash "$d/langbrowser"
python -m pytest -q tests/test_{stage2_languages,document_intelligence,intent_orchestration,voice_route,voice_dialogue,llm_providers}.py
```

The temporary browser harness requires Vite on 127.0.0.1 port 5278. The isolated live voice run used Gnani sample WAVs, one Prisma socket and the application stream handler. Kannada and Hindi metadata, response language and Timbre audio were observed in sequence. The Kannada clip segmented twice, so its first-audio timing is unsuitable for comparison. On Hindi, transcript, response, first PCM and completion arrived 942, 1724, 2350 and 3690 ms after input ended. Neither turn retrieved PDF evidence. No listening assessment.

### Resume checkpoint 2

The targeted command above passed 468 cases after restoring rejection of numeric-only language samples, handling incomplete legacy metadata and retaining direct page errors. The provider-switch fixture now supplies an actual matching source quote. A live synthetic PDF probe initially failed validation with the new source requirements. After specifying the internal JSON fields and using an actual allowed chunk ID in the example, Evon returned a validated Malayalam time question and English canonical form for chunk 37. The temporary script saves the panel to reuse for the answer. Inspect `tail -6 "$d/pdfres3"` before any retry. Next verify evidence reuse, degradation, isolation, wrong-language correction and real cross-script retrieval.

### Live PDF checkpoint

The isolated run created a one-page English workshop PDF, extracted it with PyMuPDF, indexed the real content with E5, FAISS and BM25, and used the document question and ask route functions with temporary SQLite history. The user was supplied directly to the routes. Evon generated “പരിശീലന ശിൽപശാല എപ്പോൾ ആരംഭിക്കുന്നു?” (English canonical “When does the training workshop begin?”). After Kannada then Punjabi selection, sending only the question ID with the original displayed question recovered page 1, chunk 37. The gateway rejected the primary output for language and automatically used OpenAI. The returned answer was “ਤਾਲੀਮ ਸ਼ਿਲਪਸ਼ਾਲਾ 09:17 ਵਜੇ ਕਮਰੇ ਦੋ ਵਿੱਚ ਸ਼ੁਰੂ ਹੁੰਦੀ ਹੈ।” The source states 09:17 in Room Two. Independent grounding scored 1.0 and status was success. Timings in ms were 1625 question generation, 2372 whole panel, 352 semantic security, 11651 cold retrieval including model load, 7745 answer including 4572 evaluation. This is one live example. No further live PDF retry needed.

### Resume checkpoint 3

560 focused tests passed including both 121-pair routing matrices, cache isolation, correction, language changes, real local retrieval and existing voice tests. The opt-in dependency for the five local retrieval cases is a cached multilingual E5 snapshot. Each fixture had three actual indexed source passages. Source/query and first/repeated retrieval times in milliseconds were English/Kannada 87.21/2.14, Kannada/English 32.68/2.35, Hindi/Tamil 56.46/2.60, English/Malayalam 36.30/2.18, English/Hindi 34.69/1.97. Page 2 ranked first in all five. Generation and judging in those five cases were injected. Same English fixture and similar Hindi query as the previous 57.17/2.17 ms sample, different run and wording. No general performance claim.

Next commands for full validation
```bash
d=$(cat /tmp/igvoicepath)
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -m pytest -q > "$d/full" 2>&1
(cd frontend/intelliground-web && npx --no-install tsc -b && npm run build && npm run lint)
bash "$d/langbrowser"
bash "$d/browser"
git diff --check
```

### Resume checkpoint 4

The first full run passed 1162 backend cases. Chromium passed fresh and restored questions, selection before and after switching, invalidation on edits, 11 selector options, New Chat during a delayed answer and voice playback interruption. One provider-only Tamil to Hindi translation attempt returned no usable copy (1062 ms). With the application gateway and explicit language/script instruction, Evon failed language validation and OpenAI returned a Hindi-script query (2712 ms). Local averages over 10,000 calls were 0.0021 ms for metadata routing and 0.0160 ms for transcript analysis. No further paid probes are needed. Three additional tests passed for REST voice switching and text-only Urdu, translation cache isolation and page/chunk pairing. Rerun checkpoint 3 commands after the final changes.

### Stage 2 engineering report

**Root causes and changes**

- The selector cleared a string lookup and regenerated panels. Restoring a conversation reduced questions to strings. The response schema also dropped semantic fields. React now retains the full record for fresh and historical panels, labels its actual display language, snapshots the selector on submit, sends the stable lookup ID with the document, conversation and displayed text, and invalidates on edits or context changes. Ordered preference writes and conversation opens plus request counters protect against late results. Panel regeneration is explicit. The frontend selector was missing Urdu and now matches the eleven backend text languages.
- The HTTP boundary checks the authenticated conversation, active document and stored question. It discards client evidence, context and canonical text. The ID binds canonical meaning, document ID and a digest of the PDF hash and original chunk IDs, pages and content. Generation checks cited IDs, answerability and a verbatim source quote. This constrains candidates but cannot prove semantic entailment on its own. An edited question, missing history, a replaced panel or a changed index falls back to ordinary retrieval. Document mismatches fail closed. Panel scope is checked before generation and again on persistence.
- Previously, a translation retry could still omit the cited chunk. Verified selections search the original and canonical queries and recover the cited BM25 records from the owner's authorized index. The records still pass through document guardrails, answer generation and independent evaluation. Text output follows the requested language. Kannada to English manual routing already passed before changes. Ordinary retrieval uses original E5 query and passage prefixes, Unicode BM25, RRF and the configured reranker. Variant rankings interleave, and a surviving branch can supply candidates when the other fails. An insufficient result or missing lexical match in a larger cross-language candidate set can trigger one source-language expansion. No translated PDF or language-driven reindex.
- Candidate caches use owner, document, file hash, index object version, embedding configuration, exact query, branch and limit. The reranker receives current settings. Only successful retrieval translations are reused for a matching owner, versioned document, source language and question. Neither generated answers nor synthesized audio are cached by these changes.
- Wrong-language document answers get one correction with the same evidence, then normal provider routing and validation. The original rejection thresholds remain. Judges explicitly compare meaning across scripts, quantities and negation. Citations check page and chunk together. Failure codes distinguish missing document, stale suggestion, retrieval, translation, insufficient evidence, provider or evaluation failure, language mismatch, review and unsupported speech. Upload progress remains job-scoped. The UI blocks submission while uploading. Missing answers remain a model judgment, not proof of absence.
- Prisma already requested automatic recognition. Both turn handlers reused the saved reply language. They now resolve each final utterance independently of chat. A deliberate spoken switch can set a voice-only preference. An explicit translation request applies to the turn. Short ambiguous speech retains prior input, and the UI suppresses false detection labels. Shared Devanagari is disambiguated using provider metadata or distinctive function words. Script and lexical checks do not establish fluency. The configured speech languages are English, Kannada, Hindi, Tamil, Telugu, Malayalam, Marathi, Gujarati, Bengali and Punjabi. Urdu remains text-only.
- [Gnani language detection](https://docs.gnani.ai/api/STT/detect-language.md) and [streaming STT](https://docs.gnani.ai/api/STT/stt-websocket.md) describe Prisma v3 automatic mode and returned language metadata. The integration uses indic-auto, transcribe and detected_language_code. Mixed utterances use a single resolved language. No calibrated language probability or per-word switching is assumed. The live socket verified two language codes, not all ten. Other speech paths include mocked STT, REST and WebSocket routing, catalogue mapping, social and document intent, interruptions and cancellation.

**Stage 2 file inventory** (relative to the existing dirty workspace)

- API and schemas in `app/api/routes/{document_intelligence,query,voice}.py`, `app/main.py` and `app/models/{document_intelligence_models,query_models}.py`.
- Under `app/services/`, `question_provenance.py`, `document_intelligence_service.py`, `document_registry_service.py`, `conversation_service.py`, `rag_orchestration_service.py`, `retrieval_service.py`, `language_registry.py`, `language_detection_service.py`, `voice_dialogue.py`, `answer_service.py`, `llm/fallback.py` and `evaluation/{answer_correctness_judge,citation_evaluator,grounding_judge,source_relevance_judge}.py`.
- `frontend/intelliground-web/src/{App,VoiceAgent}.tsx`, `tests/{test_stage2_languages,test_stage2_retrieval,test_llm_providers,test_response_length}.py`, `tests/language_browser.cjs` and this report. Existing provider and summary fixtures supply a matching quote and owned conversation respectively. A separate test rejects a mismatched conversation before provider access.

### Final validation and remaining acceptance

- **1166 passed**, zero failed or skipped, 83.46 seconds, two dependency deprecation warnings. This includes the original 897 cases, the original 135 Stage 2 regressions and 134 additional cases. The two 121-pair matrices use deterministic providers. All five real local E5 cases ran.
- Standalone TypeScript check, production build, both Chromium scripts and Git whitespace checks passed. Lint exited successfully with nine warnings and zero errors. The voice browser simulation measured about 0.4 ms from click to Web Audio stop. Chromium used mocked network responses. The live PDF and speech runs were separate from the browser runs and preceded the last prompt, error and legacy-session refinements.
- The last backend output is in `$d/verified`. Checkpoint 3 lists rerun commands. Start Vite using `npm --prefix frontend/intelliground-web run dev -- --host 127.0.0.1 --port 5278 --strictPort` before browser checks. The temporary Vite server was stopped after testing. No runtime records were used or altered. No commits, pushes or Stage 3 changes.
- **Manual acceptance remains open.** Test fresh uploads and reopened long or scanned PDFs with native speakers. Review semantic accuracy, negation, numbers, names, citations and fluency in all eleven text languages. Check microphone switching, particularly Kannada to English and Hindi to Marathi, mixed-language follow-ups, short acknowledgments, speaker echo, interruption, pacing and pronunciation for all ten configured speech languages. Confirm text-only handling of Urdu. Provider variability, dialects and ambiguous same-script phrases remain limitations. Retain OpenAI fallback for language-validation failures. No native listening, full live language matrix or production deployment was performed.

## Stage 3 — multilingual quality

Release restriction (owner instruction): all development and tests remain local until the owner personally tests the complete application and explicitly approves publication. No commits, pushes, deployments, releases, tags, pull requests, remote modifications, automatic publication, resets, stashes or discarded modifications. Recorded in repository AGENTS.md. Stage 2 baseline 1166 passing tests accepted.

### Stage 3 milestone — December 18, 2026

Changed shared answer, correction and document-intelligence instructions to require native grammar, terminology, dates, numbers, units, negation and minimal unnecessary English. The final answer prompt reiterates output language after the evidence. A separate system-message experiment failed the live Hindi probe and three security test contracts and was reverted. The bounded correction now regenerates from the original question and evidence without recycling the wrong-language draft. Hindi/Marathi disambiguation excludes ambiguous shared forms होते and होती. Transcript fallback accounts for unsupported-script letters in its confidence denominator. Added two focused regressions. The first targeted run passed 412 tests, and two full runs before the final system-message change passed 1168 tests. The final rerun includes the correction regression.

Files changed in Stage 3: AGENTS.md, IMPLEMENTATION_PROGRESS.md, app/services/answer_service.py, app/services/document_intelligence_service.py, app/services/language_registry.py, app/services/language_detection_service.py, app/services/llm/fallback.py, tests/test_language_detection.py, tests/test_stage2_languages.py, evaluation/stage3_cases.json, evaluation/run_stage3.py and evaluation/review_stage3.py.

### Live text evaluation

The compact dataset uses synthetic English source evidence (page 1, chunk 37). It exercises the answer generator with supplied evidence and the actual document-intelligence generators on a real temporary E5/FAISS/BM25 index. The generated Malayalam question was passed to the Punjabi answer generator. The earlier Stage 2 live route test separately verified stored provenance and end-to-end citations. The Stage 3 direct answer-generator probe does not exercise the HTTP route, provenance lookup or the route's independent grounding gate. No user PDFs or runtime records were used.

| Output | Task | Observed result |
|---|---|---|
| English | Kannada question | Correct 09:17, Evon |
| Kannada | English question | Correct 09:17, Evon |
| Hindi | Marathi question | Failed closed, repeated wrong-language output |
| Tamil | English question | Correct 09:17, Evon |
| Telugu | English question | Correct 09:17, Evon |
| Malayalam | Question generation | Answerable time question, validated source page 1/chunk 37, OpenAI fallback |
| Marathi | Topic explanation | Correct workshop time, page 1/chunk 37, Evon |
| Gujarati | Summary | Correct time/room, Evon |
| Bengali | Follow-up | Correct photo identification requirement, Evon |
| Punjabi | Malayalam generated question | Correct time and room, OpenAI fallback |
| Urdu | Unanswerable | Correct internal English refusal sentinel, Evon. Localized Urdu display relies on the existing route. |

Ten of eleven generation cases produced usable outputs (including the internal refusal sentinel). Eight used Evon and two used OpenAI after rate limiting. Two fallback events out of ten completed calls, plus a failed Hindi call with no accepted provider output. Repeated Hindi probes exposed actual Marathi drafts from both providers. Neither the system-message experiment nor regenerating without the rejected draft resolved this case. No further paid retries were made. Strict language rejection remains active. This is a release blocker for universal multilingual quality.

The first independent grounding calls in the live runner passed an empty evaluator credential argument. The generation results were saved but those evaluation calls raised ValueError. The runner now supplies the configured evaluator key without logging it. Reused saved outputs for an independent OpenAI structured quality review. The first large batch omitted three cases and misgraded the refusal. Smaller batches returned ten reviews, each scoring 5/5 in semantic correctness, grounding, language correctness, grammar, fluency, naturalness and completeness. Treat these as coarse automated ratings. The Urdu language rating is not credible evidence of localized Urdu because the direct generator returned the internal English sentinel. No native-speaker assessment was performed. Hindi had no accepted output to grade. Source citations for the three generated panels retained the original page/chunk pair. The simple factual fixture does not establish broader semantic accuracy or hallucination resistance.

### Live speech evaluation

Published Gnani synthetic samples from https://docs.gnani.ai/api/introduction/sample-audio.md were sent once per locale to Prisma REST with automatic detection. Each result was passed through the application language resolver with the preceding language and synthesized with Timbre using existing social reply phrases. All ten locale identifications matched, all ten resolved correctly and all ten audio outputs were valid WAV files. The consecutive calls share resolver state, not one WebSocket. Stage 2 separately verified live Kannada/Hindi switching on one socket.

| Language | Metadata/resolution | Normalized transcript character similarity | STT ms | TTS ms | Audio seconds |
|---|---|---:|---:|---:|---:|
| English | en-IN / en | 1.000 | 803 | 661 | 1.76 |
| Kannada | kn-IN / kn | 1.000 | 1725 | 1022 | 2.24 |
| Hindi | hi-IN / hi | 0.976 | 1634 | 2065 | 2.40 |
| Tamil | ta-IN / ta | 0.989 | 1302 | 1041 | 1.92 |
| Telugu | te-IN / te | 0.993 | 1341 | 938 | 3.04 |
| Malayalam | ml-IN / ml | 1.000 | 1206 | 976 | 1.92 |
| Marathi | mr-IN / mr | 1.000 | 1212 | 732 | 1.92 |
| Gujarati | gu-IN / gu | 1.000 | 1146 | 949 | 1.92 |
| Bengali | bn-IN / bn | 1.000 | 1522 | 1202 | 2.24 |
| Punjabi | pa-IN / pa | 0.993 | 5061 | 923 | 2.08 |

Similarity is Python SequenceMatcher ratio against the documented transcript after Unicode NFC, case folding, punctuation removal and whitespace normalization. It is not WER or a native-listener score. Response samples are in /tmp/intelliground-stage3-erlonw9r/*-response.wav. Raw synthetic evaluation JSONL and quality JSON are in the same directory. The samples demonstrate audio generation and locale compatibility. Listening acceptance, pronunciation, pauses, rhythm, real microphone acoustics, conversation continuity under noisy conditions and emotion-aware delivery remain manual tests. No explicit expressive synthesis controls were added.

### Resume and reproducibility

Run .venv/bin/python evaluation/run_stage3.py for a new paid evaluation, or append --voice-only or --text-only to limit it. The runner prints a fresh temporary directory. Run .venv/bin/python evaluation/review_stage3.py /path/to/that/directory to review existing generated text and retry a failed Hindi probe. Avoid unnecessary repeat live calls. The final backend command is HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q (output /tmp/ig-stage3-verified-final.log). Frontend type check, build and lint passed (nine warnings). Both Chromium checks passed, including simulated interruption at 0.3 ms. Native acceptance and the persistent Hindi cross-language defect remain open. Release restriction remains in force.

### Final local verification

The final suite passed **1168 tests, zero failures or skips, two dependency warnings, 32.01 seconds**. Type checking, build, lint (nine warnings), both Chromium checks and whitespace checks passed. The temporary Vite server was stopped. Universal text-language quality remains unaccepted because the Marathi question to Hindi answer live case failed. The user must decide stage progression after addressing the defect and completing manual acceptance. No Git publication or Stage 4 work occurred.

### Stage 3 blocker resolution — diagnostic milestone

Reproduced the precise failed Marathi question with the original synthetic English evidence (page 1, chunk 37), no history, and Hindi selection. Captured synthetic Chat Completions message payloads and response bodies in isolated /tmp/intelliground-stage3-q89_6v8_/diagnostic.json. Both api.vachana.ai (evon-v3.5) and api.openai.com (gpt-4o-mini) received Hindi (hi) output instructions. Evon first replied “कार्यशाळा सकाळी ०९:१७ वाजता सुरू होते.”, its correction repeated Marathi, and OpenAI returned “कार्यशाळा 09:17 वाजता रूम टू मध्ये सुरू होते।” The existing distinctive-word validator correctly identified Marathi in each case. No conversation context or retrieval translation participated in this reproduction. The verified failure is input-language influence in generation, even with the intended provider/model and selected-language instructions. Direct Marathi-to-Hindi translation in an isolated prompt also failed on both providers. In contrast, Evon translated that draft to “The workshop starts at 09:17 AM.” and rendered an independent English answer in Hindi as “कार्यशाला का आरंभ 09:17 बजे होता है।” The probes support separating semantic normalization and target rendering. The recovery implementation is under test; it retains the existing source and final grounding checks.

### Stage 3 blocker resolution — route-level verification milestone

Implemented bounded recovery in the existing provider gateway. A direct answer still runs on Evon first and retains ordinary provider fallback. For a safely generated draft rejected for language, the provider gets an isolated translation request containing only the draft, normalizes to English if needed, and renders the selected language from that neutral representation. The original question, evidence, source citations, conversation and retrieval state stay intact. An independent evaluator checks semantic equivalence (including numbers, names, formulas and citations), support from original evidence and the question. A separate language-only review sees the final prose and requested language, avoiding the source-language bias observed during combined evaluation. The existing route also performs its normal independent evaluation of the final answer before persistence. Each provider can attempt recovery once, with at most two rendering calls per attempt. Cancellation prevents further generation or review. No additional retrieval or index is needed for language repair.

Two additional defects were verified during live tests. The initial Hindi candidate “कार्यशाळेसाठी तुम्हाला फोटो ओळखपत्र आणावे लागेल।” is Marathi despite its punctuation. Expanded distinctive vocabulary and morphological signals and required independent review when the shared-script result was ambiguous. A combined fidelity/language judge accepted meaning but returned a false language rejection for “कार्यशाला दो नंबर कमरे में 09:17 पर शुरू होती है।” because it preferred a different Hindi word order. The isolated language judge correctly accepted that prose as Hindi. The direct location answer also retained a Marathi spelling (कार्यशाळा) within Hindi syntax, so Hindi candidates containing the Marathi-associated lateral ळ now require semantic review; proper names and quotations are allowed. These changes preserve fail-closed validation and avoid treating Unicode script as language identity.

On isolated actual ask-route tests using an extracted synthetic English PDF and a real E5/FAISS/BM25 index, the original Marathi time question returned “कार्यशाला दो नंबर कमरे में 09:17 पर शुरू होती है।” and the distinct Marathi question “कार्यशाळेसाठी मला काय आणावे लागेल?” returned “आपको कार्यशाला के लिए एक फोटो आईडी लानी होगी।” Both had 1.0 independent grounding, correctness and citation quality with page 1, chunk 37. OpenAI rendered the final answer after Evon rate limiting. Intermediate/rendering fidelity and isolated language reviews passed. Marathi→English returned the correct time with citation directly from Evon. Follow-up with the real persisted conversation returned Hindi location information with 1.0 grounding/correctness/citation and review-recommended status. A previous exact location wording was independently blocked by the semantic security classifier (false-positive prompt injection/security bypass); the natural equivalent wording reached generation. The security gate was kept intact. The targeted test harness records both failures and successes rather than filtering them out.

The first route fixture run also verified Hindi→Marathi, Hindi→Kannada, Kannada→Hindi, Punjabi→Hindi, a positive English→Urdu grounded answer, actual generated Malayalam suggestion→Punjabi with verified provenance, Hindi summary and Marathi topics. Each successful answer had 1.0 grounding, correctness and citation quality. Summary/topic citations preserved page 1/chunk 37. The live results are in /tmp/intelliground-stage3-flzpyxwj/blocker_results.jsonl and the subsequent successful time/ID/English/follow-up run in the directory printed in /tmp/ig-stage3-blocker-live3.log. Raw traces contain only synthetic fixture data. Run .venv/bin/python evaluation/run_stage3_blocker.py --case mr-hi-time --trace for a targeted repeat, or omit --case for the complete paid route test. Each run uses fresh temporary storage and DB. No speech API calls were repeated. Before final verification, targeted suites passed 391 and 319 tests, a cancellation-focused suite passed 56, and full runs passed 1183 and 1185 tests. Final count will reflect the additional cancellation and mixed-prose regressions.

### Stage 3 continuation — cited semantic representation

At the last saved checkpoint, the location answer was already valid Hindi (“कार्यशाला कक्ष दो में आयोजित की जाएगी।”); the combined recovery review and independent language review passed, but the ordinary grounding judge assigned 0.0 because the evidence contained a room without a street address. This was a verified evaluation-scope error. The grounding, correctness and relevance prompts now distinguish claim support from completeness and evaluate the actual question's level of specificity. Existing thresholds and independent evaluators are unchanged.

Proactive shared-script construction now produces a structured English semantic representation directly from the original question, context and authorized PDF evidence. Each claim contains subject, explicit relationship, object, qualifications and exact verbatim evidence quote with page/chunk pair. Quote and pair validation is deterministic. All wrong-language recovery, including other script combinations, independently constructs the same representation from the source evidence rather than translating the rejected draft. If a planned representation is malformed, one bounded reconstruction is permitted. Final rendering sees only the neutral relationships, so source-language wording is isolated. Independent review checks semantic equivalence, all roles, qualifications, completeness, grounding and citation identity, followed by a separate language-only check and the normal route evaluation. The direct fast path remains for correctly generated ordinary answers. No retrieval repetition.

Priority location live route passed with Evon on the first run, no provider fallback. “प्रशिक्षण कार्यशाला 09:17 पर शुरू होती है और यह कमरा दो में होती है।” explicitly preserves the location as Room Two. The exact original evidence quote was present in both claims, page 1/chunk 37. Independent meaning and Hindi language review, ordinary grounding, answer correctness and citation quality all passed (the three numeric scores are 1.0). Generation including evaluation took 10667 ms, retrieval 72 ms in one call, total 13679 ms. Full synthetic artifact/trace directory /tmp/intelliground-stage3-ddemvmwe. The targeted regression suite passed 374 tests. The time and ID cases also passed in the structured path with Evon, three scores of 1.0, one retrieval, generation 9572 and 8980 ms respectively. Reverse direction and cross-script checks are running. All verification uses fresh temporary accounts, storage and databases.

### Final Stage 3 semantic blocker acceptance — local engineering verification

The structured representation supersedes the earlier draft-translation experiments. Shared-script cross-language requests construct the cited semantic representation as their initial generation. Any other wrong-language response triggers independent reconstruction from the original question, authorized PDF evidence and resolution context. A rejected draft is not the source of facts. Relationships and qualifiers are explicitly included; exact source quote and page/chunk pairs are checked before rendering. The renderer receives only the neutral semantic claims. Independent meaning/relationship, completeness and evidence review is followed by independent target-language identification and the normal route evaluation. The ordinary correct-language fast path continues without semantic construction. The existing grounding thresholds, provider fallback, security and user authorization are retained. Each provider may reconstruct at most once and perform one target rendering; configured transport retry bounds continue to apply. Cancellation is checked around all generation and judge calls. Exhausted content recovery raises LANGUAGE_RECOVERY_FAILED with a localized retry message instead of an absent-answer sentinel.

Final measured live route results, with synthetic extracted English PDF and actual E5/FAISS/BM25 retrieval, configured generation providers and independent evaluators. All citations below are original PDF page 1, chunk 37.

| Input → output / fact | Answer | Grounding | Correctness | Citation quality | Final provider / fallback | Semantic rendering | Generation and evaluation ms | Retrieval ms |
|---|---|---:|---:|---:|---|---|---:|---:|
| Marathi → Hindi, location | प्रशिक्षण कार्यशाला 09:17 पर शुरू होती है और यह कमरा दो में होती है। | 1.0 | 1.0 | 1.0 | evon / none | yes | 8701 | 50 |
| Marathi → Hindi, time | प्रशिक्षण कार्यशाला 09:17 पर शुरू होती है, जो कमरा दो में होती है। | 1.0 | 1.0 | 1.0 | evon / none | yes | 9572 | 41 |
| Marathi → Hindi, requirement | सभी उपस्थित लोगों को फोटो पहचान पत्र लाना होगा। | 1.0 | 1.0 | 1.0 | evon / none | yes | 8980 | 97 |
| Hindi → Marathi | प्रशिक्षण कार्यशाळा ०९:१७ वाजता सुरू होते, हे रूम टू मध्ये घडते. | 1.0 | 1.0 | 1.0 | evon / none | yes | 8068 | 59 |
| Kannada → Hindi | कार्यागार 09:17 बजे कमरे दो में प्रारंभ होता है। | 1.0 | 1.0 | 1.0 | openai / rate_limited | no | 6032 | 143 |

The final location run retained explicit claim subject "training workshop", relationship "location", object "Room Two", plus the supported time relationship at 09:17. Both claims carry the exact quote "The training workshop starts at 09:17 in Room Two." from page 1/chunk 37. The final Hindi answer says the workshop takes place in Room Two. The independent semantic review and Hindi identity review both passed. No fallback occurred. Answer generation including normal evaluation was 8701 ms, with 3647.5 ms specifically spent in rendering and independent recovery review, excluding the ordinary final validator. The initial semantic construction and ordinary answer evaluation are included in the remaining time. This is an actual single-run measurement rather than a controlled equivalent direct-answer overhead benchmark. Total request time 10491 ms and one retrieval (50 ms). All five final cases used one retrieval each. The earlier English→Urdu positive answer, Marathi→English, Punjabi→Hindi, Hindi→Kannada, verified Malayalam suggestion→Punjabi and summary/topic/follow-up paths passed in this blocker-resolution round before the semantic representation revision. Their successful calls were not repeated unnecessarily. The latest two targeted suites passed 374 and 385 cases respectively.

Final artifacts (temporary synthetic data, no credentials):
- Location: /tmp/intelliground-stage3-4nnsu_hr/blocker_results.jsonl and synthetic_provider_trace.jsonl.
- Time, ID, reverse and cross-script: /tmp/intelliground-stage3-l83gmqf4/blocker_results.jsonl and synthetic_provider_trace.jsonl.
- Opt-in reproduction: .venv/bin/python evaluation/run_stage3_blocker.py --case mr-hi-room --trace. Complete fixture suite by omitting --case.

Changes for the full blocker resolution and continuation: app/services/answer_service.py, app/services/language_recovery_service.py, app/services/language_registry.py, app/services/llm/base.py, app/services/llm/fallback.py, app/services/observability/langsmith_service.py, app/services/evaluation/grounding_judge.py, app/services/evaluation/answer_correctness_judge.py, app/services/evaluation/source_relevance_judge.py, app/main.py, tests/test_language_recovery.py, tests/test_stage2_languages.py, evaluation/run_stage3_blocker.py and IMPLEMENTATION_PROGRESS.md. No changes to the voice architecture or supported language registry. No runtime users, PDFs or conversations were changed.

Final full backend suite **1205 passed, zero failures or skips, two dependency deprecation warnings, 36.04 seconds**. Frontend TypeScript, production build, lint (nine warnings, zero errors), both Chromium tests and tracked/new-file whitespace checks passed. The two 121-case routing matrices remain intact. Voice browser interruption simulated 0.3 ms. Existing ten-language live STT/TTS verification was reused. The known location generation blocker is resolved in the measured live case, and the time and identification regressions and reverse/cross-script cases passed. Remaining limitations: native-speaker fluency and physical microphone acceptance, provider variability and rate limiting, and a previous semantic-security false positive on an alternative Marathi location phrasing (security preserved). Planned semantic construction that cannot establish supported claims fails safely in the requested language; ordinary direct out-of-document behavior remains. Automated evidence verifies the specific acceptance scenarios, not universal linguistic perfection. User personal acceptance and explicit publication approval remain required. Stage 4 is untouched.

## Stage 4 — complete multilingual document intelligence

Local release restriction in AGENTS.md remains in force. Stage 3 baseline 1205 passing tests.

### Implementation and verification milestones

- Topic records now retain the same document/content-bound ID scheme used for saved questions, canonical semantic topic, localized title, original chunk/page hints and version. The owned conversation lookup resolves topics from saved topic and summary panels and rejects edits or changed identity. The shared RAG query explicitly explains the verified canonical topic, recovers original source chunks and preserves the currently selected output language. Frontend fresh and historical topic buttons submit their stored lookup IDs; language selection leaves the displayed topic and source association intact. Older records without IDs still work as ordinary typed topics.
- Panel candidates now undergo independent semantic, answerability, language and canonical-meaning review with the configured evaluator before provider gateway acceptance. On invalid language or grounding, a bounded recovery reconstructs neutral panel content from original authorized evidence and translates only the user-facing strings keyed by their stable field paths. Source quotes, canonical content and citations are protected from translation. Final review and original schema checks run again. The existing provider preferences and safe failure categories remain. A deterministic regression forces a wrong-language panel through neutral reconstruction and validates preserved references.
- Original evidence sampling is ordered by physical page/chunk and distributed from the first through last available records. Summary generation requests supporting references, and fallback uses validated conclusion/topic citations or distributed source evidence. Long documents remain a bounded sample (up to 24 chunks), so exhaustive coverage of every fact in very long or scanned documents has not been established. No re-indexing or broad performance redesign.
- The previous Marathi false positive was caused by the semantic classifier misinterpreting a benign location query. Clarified meaning-based multilingual classification and document event scope. Actual exact Marathi question and equivalent Hindi/Kannada questions returned ALLOW. Existing deterministic and semantic gates remain intact; malicious decisions are still rejected. Added a regression showing the actual phrase still passes through the semantic classifier and a BLOCK result fails closed.
- Existing 121-pair text matrices and voice tests reused. Added 11 registry-driven topic provenance/explanation tests, panel recovery/review tests, page sampling test and extended Chromium topic selection after language switch. No voice provider calls or architecture changes.

### Live panel matrix

One isolated three-page English synthetic PDF was extracted and indexed once per probe runtime. Summary generation returns both summaries and topics in one request. First pass Tamil, Bengali and Punjabi summary/topic generation failed validation; targeted runs with the new independent reviewer and bounded panel recovery passed. Saved successful original panels were independently reviewed without repeating generation, all 11 language reviews passed for the available panel types; the three replacement summaries passed the integrated reviewer separately. Final Malayalam panels also passed integrated review. Durations include provider routing and validation and, for Malayalam summary in this harness, a topic explanation; these are single fixture observations under changing quota conditions.

| Language | Summary/topics status | Topics | Summary/topic ms | Questions status | Questions | Question generation ms |
|---|---|---:|---:|---|---:|---:|
| en | success | 2 | 8786 | success | 3 | 1936 |
| kn | success | 2 | 8715 | success | 3 | 1714 |
| hi | success | 2 | 5285 | success | 3 | 1768 |
| ta | success | 2 | 15624 | success | 3 | 4274 |
| te | success | 3 | 6751 | success | 3 | 4628 |
| ml | success | 2 | 26219 | success | 3 | 13020 |
| mr | success | 2 | 5292 | success | 3 | 5118 |
| gu | success | 2 | 7015 | success | 3 | 4776 |
| bn | success | 2 | 8247 | success | 3 | 5548 |
| pa | success | 2 | 8602 | success | 3 | 5373 |
| ur | success | 3 | 7433 | success | 3 | 4728 |

Actual cross-language topic explanation English PDF → Malayalam topic → Kannada: success, 9,050 ms, verified stored provenance and independent grounding 1.0, original page/chunk pairs (1,37), (3,39), (2,38). Earlier probe was also successful at 50,229 ms during provider rate/quota issues. Actual Malayalam suggested question → Punjabi: success, 7,063 ms, verified provenance, grounding 1.0 and original citations. This reuses selected source identity after switching output. Existing Stage 3 positive Urdu and Hindi/Marathi QA and ten-language live voice verification were retained. Final contextual follow-up and exact Marathi location results recorded below.

Provider behavior: many initial panels routed to OpenAI because of Evon quota exhaustion, invalid candidate grounding or open circuit. Tamil summary recovered with neutral rendering on OpenAI, generation and review succeeded at 15,624 ms. Bengali and Punjabi summary regeneration passed directly on OpenAI at 8,247 and 8,602 ms. Primary Evon and automatic fallback policy remain unchanged. These observations do not establish general provider availability or all-domain fluency.

Cache/performance: local E5/FAISS/BM25 five representative first/repeated retrievals (ms) were English/Kannada 41.70/2.73, Kannada/English 63.89/2.00, Hindi/Tamil 43.64/3.12, English/Malayalam 58.63/3.41, English/Hindi 47.96/2.66. Five correct passages ranked first in both runs. Mocked Chromium two selector changes 60 ms, no automatic panel regeneration or indexing, restored topic/question selection IDs retained. Existing document/owner/version keyed evidence cache unchanged. Latest generated panels persist in the owned conversation with their generation language and document identity. No additional generated-answer cache was introduced. Manual QA timing from prior Stage 3 E5 fixture is superseded for the actual Stage 4 follow-up/location sample below. Synthetic browser is not a live latency measurement.

Files modified in Stage 4: app/models/document_intelligence_models.py, app/services/document_intelligence_service.py, app/services/question_provenance.py, app/services/rag_orchestration_service.py, app/services/security/semantic_guardrail.py, app/services/llm/fallback.py, app/services/evaluation/document_panel_judge.py, frontend/intelliground-web/src/App.tsx, tests/test_llm_providers.py, tests/test_stage4_topics.py, tests/test_semantic_guardrail.py, tests/language_browser.cjs, evaluation/run_stage4.py, evaluation/review_stage4.py and this report.

Live artifacts (synthetic evidence only):
- live: /tmp/intelliground-stage3-keqfyzl6/blocker_results.jsonl
- recovery-live: /tmp/intelliground-stage3-bmjjkdyc/blocker_results.jsonl
- final-live: /tmp/intelliground-stage3-97m2ix99/blocker_results.jsonl
- Independent review: /tmp/intelliground-stage3-keqfyzl6/independent_panel_review.jsonl

Reproduction: .venv/bin/python evaluation/run_stage4.py runs the full paid panel verification. STAGE4_LANGUAGES=ta,bn,pa STAGE4_SUMMARY_ONLY=1 restricts to selected summaries. STAGE4_LANGUAGES=ml tests the cross-language topic and question selection. .venv/bin/python evaluation/review_stage4.py /path/to/runtime reviews saved synthetic results without repeating generation. All tests use isolated temporary records.

### Final local acceptance

- topic_followup, Explain that more simply. → ur: success. Answer “ورکشاپ صبح 09:17 پر کمرہ دو میں شروع ہوگی اور 16:30 پر ختم ہوگی۔ شرکاء کو اپنی تصویر والی شناختی کارڈ لانا ہوگا۔”. Grounding 1.0, correctness 1.0, citation quality 1.0, source page/chunk pairs [[1, 37], [3, 39], [2, 38]]. Total 21318 ms, provider openai, fallback reason quota_exhausted, semantic recovery False.
- marathi_room, कार्यशाळा कोणत्या खोलीत आहे? → hi: success. Answer “प्रशिक्षण कार्यशाला "कमरा दो" में स्थित है।”. Grounding 1.0, correctness 1.0, citation quality 1.0, source page/chunk pairs [[1, 37], [3, 39], [2, 38]]. Total 12896 ms, provider openai, fallback reason circuit_open, semantic recovery True.

The exact previously blocked Marathi phrasing succeeds through the actual secured route with a Hindi answer identifying Room Two. A persisted Malayalam topic explanation in Kannada was simplified in Urdu with supporting original citations. The language-only question selection and topic explanation used verified provenance. Final full suite **1220 passed, zero failures or skips, two dependency warnings, 30.48 seconds**. Frontend TypeScript, build, lint (nine warnings and zero errors), Chromium fresh/restored topic and question selection, edited input invalidation, late-response protection and voice interruption checks passed. The temporary Vite server was stopped. Git whitespace checks passed. All live work remained in isolated synthetic fixtures. Stage 4 engineering acceptance of the observed compact fixture and regression cases is established. Required human testing remains open, particularly native-speaker fluency, longer documents with unsampled content, pronunciation, microphones and spontaneous multilingual conversation. No production-readiness claim, release action or Stage 5 work.

## Stage 5 — local performance and hardening

### Baseline checkpoint

Local only under AGENTS.md. No publication or Stage 6. Reproduce with .venv/bin/python evaluation/run_stage5.py (isolated synthetic PDFs, OMP 2, cached multilingual E5, reranker disabled by the Stage 3 harness). Initial raw results /tmp/ig5before. CPU 8 logical, 15 GiB RAM, torch CUDA unavailable and nvidia-smi driver inaccessible. Warm retrieval n=30 p50/p95 47.73/70.12 ms, repeat 4.19/5.37, panel evidence 6.29/11.90. Synchronous response and ready times matched. Large 120 pages 7503.43 ms including 4945.72 ms previews, 2292.24 ms embeddings. Paid synthetic baseline evaluation/live_stage5.py and --voice with a public Hindi WAV returned no successful turns (/tmp/ig5live1, /tmp/ig5voice1). Reuse successful historical data separately. Resume with bounded upload worker, transactional preview metadata, evidence selection/cache, voice, focused and full checks.

### Ingestion checkpoint

A second isolated live baseline succeeded after the initial connection failures. Evon returned quota exhaustion and OpenAI served all seven recorded gateway operations. /tmp/ig5baseline and /tmp/ig5vb include the previously missing page-60 fact (omitted in baseline summary), direct and recovery scores and Hindi PCM timings. New opt-in deferred upload worker, staged summary and source descriptor, lazy preview, cancellation and same-active-document reuse implemented. Initial 74 upload/PDF/vector/auth tests passed. Resume with evaluation concurrency, validated panel reuse and selection, voice, Stage 5-specific and full regression tests. Keep local only.

### Retrieval, panels and voice checkpoint

61 retrieval/evaluation tests, 147 panel/provider tests and 260 voice/rate tests passed before the final benchmark. Reuse immutable index records and validated panels with document, configuration and language isolation. Three independent judges now run concurrently. Preserve E5/FAISS/BM25/RRF/reranking, distinct original page citations and the original semantic recovery checks. The worklet now retains two pre-roll frames and filters impulsive peaks. Resume with evaluation/run_stage5.py --deferred, opt-in evaluation/live_stage5.py and --voice on the public Hindi WAV, node tests/stage5_audio.cjs, Stage 5 tests then full local checks. Avoid repeating successful paid calls.

### Stage 5 continuation — English recovery and relationships

Local synthetic live inspection, /tmp/ig5review (evaluation/review_stage5.py). Injected the previously observed wrong-language draft at the provider boundary. The real independent OpenAI reviewer rejected it. The configured OpenAI fallback model rebuilt English directly from evidence with no second translation. Total 6580 ms, bounded recovery 3038.4 ms. Returned text “The project began on March 12. The inspection found 17 defects. The final repair budget was 450 dollars.” Project Start Date, Defects Found and Final Repair Budget each had the correct matching explanation, original canonical source excerpt and page/chunk pairs 1/1, 60/60 and 120/120. No unsupported causation. Explicit negative live controls for causation and swapped topic citation both returned invalid_grounding. The independent LLM missed an omitted key finding in a negative control. Added a deterministic pre-review coverage check and prompt guidance for a small number of distinct exceptions among repeated templates. No claim of exhaustive coverage. The 10 per minute panel quota initially caused four HTTP 429 failures in the language matrix. Adjusted to 20 per route per minute. Next run focused tests and final regression, reuse previous performance data, verify coverage gate with the synthetic evidence. Browser scheduling and performance logs are in /tmp/ig5schedule, /tmp/ig5chromium, /tmp/ig5before, /tmp/ig5after, /tmp/ig5live2, /tmp/ig5bound and /tmp/ig5voice2. All work local only.

### Stage 5 verification checkpoint

Replayed three saved synthetic 120-page indexes, including the mixed scan, against the final coverage check (/tmp/ig5replay). All three findings, source quotes, topic relationships and citations matched. Each of nine single-finding deletions was rejected without provider calls. The focused 124 and 33 test sets passed. First complete regression run had 1240 passes and two rate-limit failures. Different users authenticated through the test dependency shared the same pre-authentication IP bucket. Moved panel limits to the authenticated user and endpoint boundary and added a regression for independent quotas. Keep the 20 per minute limit. Recheck affected tests then full backend. Final TypeScript/build passed and lint has eight warnings, no errors. Chromium passed upload, language selection, voice stop and scheduling. Local Vite process stopped.

### Stage 5 engineering report — measurements

All changes are local. Owner testing and explicit publication approval remain required. No Stage 6. The comparison uses the same temporary-storage harness and CPU E5 with two OpenMP threads, a local model snapshot, real FAISS, BM25 and RRF, and the optional reranker disabled in the benchmark. No change to the application reranking selection. The environment exposed eight CPUs and about 15 GiB RAM. CUDA was unavailable to PyTorch and the NVIDIA driver was inaccessible. No GPU utilization figure or GPU acceleration claim. No driver changes.

#### PDF and resource results

One observation per row, times in milliseconds. The original handler responded at readiness. New acknowledgement is the deferred route's return after receipt of the multipart file, including validation, saving and hashing. The ready time includes acknowledgement and the worker barrier, excludes browser polling and network transfer. Cold means first embedding initialization in a fresh process with local model files, not a cold OS disk cache. Warm used a newly serialized PDF. The duplicate reused the identical mixed file bytes. These are short-content synthetic pages, not dense textbook pages.

| Fixture | PDF bytes | Old ready/ack | New ack | New ready | First preview / repeat | Process CPU % before → after | Peak RSS MiB before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 text, cold | 1378 | 3684.69 | 17.62 | 2818.06 | 43.18 / 0.39 | 103 → 103 | 1389 → 1389 |
| 2 text, warm | 1378 | 194.74 | 3.00 | 72.30 | 33.87 / 0.27 | 140 → 168 | 1389 → 1401 |
| 24 text | 10846 | 1602.86 | 3.66 | 420.37 | 38.48 / 0.32 | 124 → 188 | 1401 → 1412 |
| 120 text | 52489 | 7503.43 | 5.16 | 2073.10 | 46.38 / 0.43 | 129 → 191 | 1445 → 1456 |
| 2 scanned | 45506 | 2404.51 | 5.19 | 1869.33 | 63.62 / 0.26 | 38 → 33 | 1546 → 1507 |
| 6 mixed, one scan | 27704 | 1387.39 | 5.21 | 1350.78 | 77.92 / 0.48 | 58 → 41 | 1546 → 1507 |
| Identical mixed repeat | 27704 | 1370.69 | 7.17 | 14.01 | already cached | 68 → 101 | 1553 → 1507 |
| 120 mixed, three scans | 118067 | — | 4.85 | 6579.67 | 71.37 / 0.31 | — → 90 | — → 1510 |

CPU is process time divided by elapsed time, 100% equals one logical core. Child Tesseract CPU is excluded. RSS is cumulative process high-water memory. The higher CPU percentage on native text coincided with less rendering time. Peak memory on 120 text pages rose 11 MiB. No system-wide or multiworker memory claim. Preview costs moved to the first authenticated request. The 120-page baseline spent 4945.72 ms rendering all previews. Time to readiness fell 72.4%. The small files met the processing and acknowledgement targets in this environment. Large file transfer, full-size scans and sustained load remain unmeasured.

| Fixture | Extraction incl. OCR | OCR only | Chunk metadata | E5 init | Encoding | FAISS construction overhead | BM25 build + save |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | 12.57 → 10.20 | — | 3.49 → 0.71 | 3391.23 → 2682.24 | 87.38 → 56.45 | 36.86 → 35.58 | 0.34 → 0.35 |
| Warm | 3.70 → 3.68 | — | 1.26 → 0.81 | 0.05 → 0.04 | 80.14 → 46.63 | 0.42 → 0.35 | 0.59 → 0.34 |
| 24 text | 46.00 → 24.36 | — | 6.77 → 5.10 | 0.04 → 0.03 | 428.08 → 362.34 | 1.46 → 1.05 | 4.05 → 2.05 |
| 120 text | 135.49 → 72.81 | — | 48.16 → 32.10 | 0.09 → 0.02 | 2292.24 → 1894.19 | 5.19 → 5.20 | 16.10 → 12.78 |
| Scanned | 2208.13 → 1795.25 | 2090.03 → 1718.94 | 1.33 → 0.93 | 0.12 → 0.03 | 58.50 → 49.78 | 0.74 → 0.40 | 0.75 → 0.74 |
| Mixed | 986.24 → 1187.90 | 925.09 → 1124.81 | 1.96 → 4.08 | 0.03 → 0.03 | 128.09 → 123.18 | 0.50 → 0.54 | 1.08 → 0.99 |
| Mixed repeat | 897.38 → 0 | 826.79 → 0 | 1.71 → 0 | 0.04 → 0.05 | 158.84 → 0 | 0.60 → 0 | 1.28 → 0 |
| Long mixed, after | 4314.59 | 4061.24 | 44.05 | 0.03 | 2129.88 | 6.67 | 16.51 |

FAISS overhead is measured from_documents minus encoding, excludes index serialization. New 120 text FAISS serialization took 1.64 ms. OCR used explicit English, excluding auto script selection. OCR variability dominates mixed pages. Stage timings overlap and should not be summed. Absolute E5 startup and OCR changes are single-run differences. Duplicate OCR and encoding were demonstrably eliminated on the matched upload.

#### Retrieval and provider results

Thirty distinct queries and thirty matching repeats on the 120-page text index. Warm distinct retrieval p50/p95 fell from 47.73/70.12 to 36.70/46.39 ms. First lookup 59.52 → 40.90. Repeated retrieval 4.19/5.37 → 3.15/4.80. Panel evidence access 6.29/11.90 → 0.20/0.57 across thirty reads. Both retrieval targets met. All 30 repeats were intentional repeated queries, not an estimate of production hit rate. Reuse ranking candidates, then redo fusion and reranking. No generated chat answer cache. The independent judges run concurrently with six shared worker slots, copied cancellation context and a bounded judge timeout. Every result remains required. Existing LangChain transport reuse, provider retry limits, circuit breaker, validated streaming and shared-script semantic recovery remain in place.

The initial network failures returned no usable results. A later minimal probe observed HTTP 429 from Evon V3.5, with OpenAI available. In the paired successful synthetic application runs, OpenAI served 7/7 recorded baseline gateway operations and 6/6 optimized operations, including the panel summary, questions and the guardrail and generation operations for the two queries. Quota exhaustion or the open circuit triggered every recorded fallback. Topics after summary needed zero calls. Independent reviews use the separate OpenAI judge. The isolated final summary also used OpenAI fallback after Evon quota exhaustion. The English recovery control deliberately used the configured fallback directly after an injected incorrect draft. No inference about relative Evon performance. These are single live observations with variable network and provider time. The exact circuit state differed. No paid rerun of the eleven-language matrix.

| Operation | Before ms | After ms | Interpretation |
|---|---:|---:|---|
| English summary, 120 pages | 10165.31 | 5411.85 | Baseline missed page 60. Final source-bound findings include pages 1, 60 and 120. The later stricter review was exercised in the recovery control. |
| English questions | 5676.71 | 6711.48 | Two then three accepted questions. Slower uncached run. |
| English topics after summary | 9031.82 | 23.97 | Three topics reused, including persistence. No separate cold topics speedup claimed. |
| Direct workshop answer, route | 6310.45 | 4367.65 | Generation including evaluation 4772.81 → 2599.45. First internal streamed token 675.6 → 804.3, never released directly. |
| Direct grounding and citation validation | 3896.94 | 1700.66 | Source relevance, correctness and grounding all required. |
| Marathi question → Hindi location, route | 12201.27 | 8139.24 | Generation including evaluation 10244.19 → 6689.55. Semantic recovery portion 3999.0 → 3733.2. |
| Location grounding and citation validation | 4534.68 | 1629.28 | Both chat cases retained grounding and citation quality 1.0 before and after. |

Direct answer “The workshop starts at 09:17 in Room Two.” Actual Hindi “प्रशिक्षण कार्यशाला "कमरा दो" में स्थित है और यह 09:17 बजे शुरू होती है।” One retrieval per query. The 1–3 second normal route and sub-5-second recovery goals remain unmet. Provider guardrails, rendering and validation dominate. Earlier Stage 3 Evon generation of 8701 ms is not a like-for-like baseline.

#### Voice

One real public Hindi sample per measured run, raw 16 kHz PCM paced in 32 ms frames into the local WebSocket handler with a synthetic session. Real Prisma and Timbre. Hindi output, no document evidence. Times relative to the final supplied input frame, not acoustic speech cessation. Final transcript 1075 → 1064 ms, text 3139 → 3027, transcript-to-text 2064 → 1963 including persistence, TTS first PCM after text 465 → 509, first received PCM 3604 → 3536, audio completion 4872 → 4807. Optimized internal planner 1892.75 ms and first TTS audio 508.58 ms. The voice harness did not retain the planning LLM identity on those two runs. No provider attribution assumed for that step. The 68 ms difference is inconclusive. The 1.5 second goal remains unmet. No validated document-audio timing inferred from this social turn.

Independent Chromium mock PCM receipt to scheduling call 47.1 ms, scheduled lead 10 ms, reported AudioContext base latency 11.61 ms. Stop click to Web Audio stop 0.4 ms and 0.2 ms across two runs. Previous Stage 3 mock 0.3 ms. Synthetic sustained interruption meets the two-frame trigger at 128 ms compared with 160 ms implied by the former gate. First confirmed frame 96 ms and gate deassertion 64 ms after sustained speech ends. Public Hindi WAV passed the local worklet with 90 confirmed frames. Synthetic silence, fan, impulsive typing, quiet musical tones, attenuated speech, residual echo, short acknowledgement and consecutive turns passed. Browser and backend tests cover stale audio suppression and disconnects. These are distinct tests, not an end-to-end acoustic measurement. Physical microphone, playback, echo, ambient music, other speakers and user-perceived barge-in remain manual.

### Stage 5 final local verification

**The observed unsupported causal link and wrong-language English recovery were resolved on the inspected fixture.** A prose-only prompt change previously failed twice. The new sampled summary is composed from single-source, independently checked findings with verbatim source excerpts. Each topic uses its finding and source citation. The retrieval canonical value is taken from the source excerpt. English recovery now rebuilds directly once from authorized evidence. Non-English recovery retains the neutral rendering path. The reviewer identifies the actual prose language, validates each topic against its own citation and checks for missing findings and invented links. The coverage check acts before the reviewer when repeated forms have a small number of distinctive passages. Verified controls and observed mistakes are recorded above. This cannot guarantee detection of every omission or causal inference. Coverage remains representative at up to 24 selected chunks and is reported to the UI. Each chunk uses the existing page-aware limits. Distinctive passages outside the sample or numerical changes within otherwise identical templates may still be missed. The final English control used actual paid generation and evaluation after an injected bad draft. Positive findings and omissions were then replayed locally through the additional coverage gate.

- Final targeted tests **118 passed** including response-length regeneration and quota isolation. Complete backend **1243 passed**, zero failures or skips, 26.26 s, two dependency deprecation warnings. Stage 4's 1220 baseline plus 23 additional cases. Existing multilingual selection, provenance, contextual answers, Marathi/Hindi semantic recovery, Urdu text, provider fallback, voice and security suites passed. Eleven text languages and ten voice languages remain unchanged. No new live all-language claims.
- TypeScript and production build passed. Lint **eight warnings, zero errors** compared with nine before. Remaining warnings cover unused declarations, effect dependencies, state updates in effects and component exports. Chromium passed deferred lifecycle, no premature readiness, cancel, failure and explicit retry, fresh and restored question/topic selection, late responses, all language options and voice scheduling/interruption. Chromium backend traffic was mocked. Git diff whitespace and new Stage 5 source whitespace checks passed. The temporary Vite process was stopped.
- The worker uses one ingestion thread, at most three outstanding submissions per process and one file lease per account. Job polling is owner scoped. Cancellation is cooperative through extraction and embedding checkpoints before installation. An in-flight Tesseract or inference call can still finish. An orphaned job is reported as interrupted on polling once its lease is free. This is not durable resumption after a crash. The worker uses a separate database session for historical restoration. The synchronous endpoint remains available. Index sidecars, manifest and dense row count are checked before installation, with summary source and preview metadata staged alongside them. Failure and concurrent-owner tests verified rollback, isolated uploads and no staged files after missing BM25 output.
- Unchanged-document reuse requires the same authenticated owner, active PDF, filename, OCR selection, matching file digests, source descriptor version, compatible indexes and metadata. A missing index triggers rebuilding. Pre-existing documents and legacy preview files remain readable. No cross-owner global PDF deduplication. Size checking during upload still enforces the configured 200 MiB file limit, with early declared-body rejection above multipart allowance. Added extracted text and raster safety budgets. Very large pages can require reformatting. Encrypted or malformed inputs fail. Abrupt process termination may leave orphan files that require administrative cleanup. No existing user data was cleaned.
- E5 model creation and inference are synchronized, repeated identical passages are embedded once per build, and the application uses a bounded shared retrieval pool. Eight dense and eight sparse indexes can be retained per process. Panel cache holds up to 64 accepted results for ten minutes with per-key locking, private copies, authorization on every request, document/hash/index version, language, length, model and task scoping. Contextual chat and voice answers are not cached. Sparse evidence records are versioned and selected records are reused. Latency samples, cache counters, provider metadata, job and request IDs are process-local. Multiple processes would duplicate model memory, caches and in-memory limits.
- New rate limits cover authenticated panels and selected voice POST routes. Existing authentication, WebSocket token and conversation checks, semantic security gates, provider fallback and independent validation remain. Speech buffering and first-message waits are bounded, REST audio reads limited and transcribing offloaded. Upstream STT bodies and user filenames were removed from rejection logs. No secrets or private document content were used in the benchmark report. No external security testing. Local tests do not certify production security.

#### Files touched for Stage 5

- API and types — app/main.py, app/api/routes/upload.py, app/api/routes/page_images.py, app/api/routes/document_intelligence.py, app/api/routes/voice.py, app/models/document_intelligence_models.py.
- Ingestion — app/utils/file_handler.py, app/services/pdf_service.py, app/services/pdf_image_service.py, app/services/upload_progress_service.py, app/services/summary_storage_service.py, app/services/vector_store_service.py, app/services/embedding_service.py.
- Retrieval, validation and observability — app/services/retrieval_service.py, app/services/page_retrieval_service.py, app/services/reranker_service.py, app/services/performance_service.py, app/services/document_intelligence_service.py, app/services/panel_cache.py, app/services/evaluation/evaluation_service.py, app/services/evaluation/judge_service.py, app/services/evaluation/document_panel_judge.py.
- Voice and frontend — app/services/voice_dialogue.py, app/services/gnani_prisma_service.py, frontend/intelliground-web/src/App.tsx and frontend/intelliground-web/src/VoiceAgent.tsx.
- Tests and evidence — tests/test_stage5.py, tests/stage5_upload.cjs, tests/stage5_audio.cjs, tests/voice_browser.cjs, evaluation/run_stage5.py, evaluation/live_stage5.py, evaluation/review_stage5.py and IMPLEMENTATION_PROGRESS.md.

#### Manual acceptance and reproduction

1. Sign in as two users. Upload text, scanned and mixed PDFs, open late-page citations, switch documents, repeat a PDF, cancel during OCR and retry. Check historical restoration and access boundaries.
2. Compare summaries with a known long document, especially conditions, exceptions and rare findings. Check native wording in all selected languages, suggested topics and questions before and after language changes and contextual follow-ups.
3. Test all configured voices with a physical microphone and speakers. Try quiet rooms, fans, typing, music, nearby speech and echo. Include short acknowledgements, fast interruptions, reconnects and spoken language switches. Check natural pacing, emotion, pronunciation, actual audible latency and that stale audio stops.
4. When provider quota permits, measure Evon-primary latency and sustained multi-user load on intended hardware. Keep GPU and CPU results separate. Long dense PDFs, prolonged sessions, cold starts and production-scale concurrency still need hardware-specific acceptance.

Local evidence logs include /tmp/ig5full2, /tmp/ig5quota, /tmp/ig5target, /tmp/ig5ts-final, /tmp/ig5build-final, /tmp/ig5lint-final, /tmp/ig5schedule, /tmp/ig5chromium and /tmp/ig5replay. Logs in /tmp are ephemeral. Reproduce from the repository root with HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q and .venv/bin/python evaluation/run_stage5.py --deferred. The before run used the pre-optimization handler. Running the current synchronous path will not recreate the old code. Run node tests/stage5_audio.cjs with an optional public WAV path. Frontend checks from frontend/intelliground-web use npx --no-install tsc -b, npm run build and npm run lint. Chromium scripts run from root with the local Vite server on 127.0.0.1 port 5278 and the local Playwright NODE_PATH and CHROMIUM_PATH. The opt-in evaluation/live_stage5.py and evaluation/review_stage5.py scripts incur provider charges and should not be repeated without need.

Local verification is finished for the reported cases. Owner acceptance, provider availability and physical device checks remain open. No publication, release or Stage 6 work is authorized.

## Stage 6 — global document intelligence language synchronization

Owner acceptance reported that changing the chat language only persisted the preference. Generated sections kept their original prose and the generation buttons had to be used again. Added a conversation-scoped render endpoint for each saved panel and a shared frontend synchronization flow. Restored panels participate in the same flow. The source panel is retained internally so switching repeatedly does not translate successive translations. The current selected question is updated by stable ID if the composer text has not been edited. Existing chat history is preserved. Topic explanations embedded in the suggested topics panel are rendered along with their titles.

The render endpoint reads the authenticated conversation's original panel, checks the active PDF hash, retrieves exact references from the committed sparse index and verifies saved item identity. Only prose fields are replaced. Canonical questions, IDs, citation text, chunk/page coordinates and document versions remain intact. Independent semantic equivalence, completeness and grounding review are required. The existing gateway provides bounded recovery and fallback. Wrong-language source copying appeared in initial live attempts even when the independent reviewer returned positive flags. Added checks on each prose field using the registry, explicit detected-language review and evidence-bound English intermediate rendering on recovery. No input from a client-generated panel is trusted. The panel cache keys include user, document/hash/index version, source panel digest, target language and provider/evaluation configuration. Cache copies are independent and bounded (64 combined entries, ten-minute TTL). The original language can be restored directly from the saved source without generation. The endpoint persists only while the selected language, source and document still match. Language preference and final panel persistence are serialized per user within the process.

The frontend automatically refreshes only existing sections, using up to three independent requests, pending states, per-section errors/retry, and abort signals and conversation/language guards. Existing messages remain in their original languages. Voice selection/detection paths were untouched. Already running synchronous upstream requests may continue after browser abort, but their results cannot update a superseded selector. Separate generated chat answers explaining topics remain historical chat messages, while the inline topic explanations synchronize.

### Live and automated evidence

The opt-in evaluation/run_stage6.py uses a synthetic panel containing the workshop time, Room Two, a question and topic explanation, with exact original evidence. It exercises the shared rendering service, not a live browser with production users. Initial attempts failed or falsely accepted copied source-language text. Final results in /tmp/ig6live4 (one sample each, milliseconds) were inspected directly and passed the language/semantic and grounding reviewers:

| Direction | Final provider | Elapsed ms | Actual final prose |
|---|---|---:|---|
| Malayalam → Kannada | OpenAI fallback | 14342 | ಶಿಕ್ಷಣ ಕಾರ್ಯಾಗಾರವು 09:17 ಕ್ಕೆ ರೂಮ್ ಟುನಲ್ಲಿ ಆರಂಭವಾಗುತ್ತದೆ. |
| Kannada → Hindi | OpenAI fallback | 7374 | प्रशिक्षण कार्यशाला सुबह 09:17 बजे कमरे दो में शुरू होगी। |
| Hindi → Marathi | Evon | 3921 | प्रशिक्षण कार्यशाळा सकाळी ०९:१७ वाजता खोली दोन मध्ये सुरू होते. |
| Malayalam → Punjabi | OpenAI fallback | 9203 | ਤਾਲੀਮ ਵਰਕਸ਼ਾਪ ਸਵੇਰੇ 09:17 ਵਜੇ ਕਮਰੇ ਦੋ ਵਿੱਚ ਸ਼ੁਰੂ ਹੋਵੇਗੀ। |
| English → Urdu | Evon | 3923 | تدریسی ورکشاپ کا آغاز 09:17 پر روم ٹو میں ہوتا ہے۔ |

The fixture used synthetic original page/chunk 1/1 throughout. Returned questions asked when the workshop starts and topics retained workshop timing. The final trace contains eight Evon generation responses and sixteen OpenAI responses including independent reviews and recovery. Fallback was content-driven in this run, with no observed HTTP failure. The actual return-to-cached-language path was verified locally through the real route with injected generation, not a paid request. The 121-pair matrix uses mocked providers and checks structure, preservation and language routing, not native fluency. The route test creates an isolated E5-compatible synthetic index and SQL conversation, switches Kannada → Hindi → Kannada, observes only two generation calls, verifies unchanged identity and original evidence, and rejects a different account. The source-preserving cache and matrix were tested separately from live rendering. No re-indexing is performed by switching.

Chromium /tmp/ig6browser3 passed automatic restoration and synchronization of all three panels, rapid consecutive changes, partial failure and retry, updated pending question identity, edited draft invalidation and New Chat. Voice smoke passed (0.3 ms simulated click to Web Audio stop). TypeScript/build passed; lint six warnings, zero errors. Targeted tests /tmp/ig6route 123 passed. The earlier complete run passed 1365 tests before the additional real-route regression. Final full suite results recorded below.

Files touched: app/services/panel_language_service.py, app/services/panel_cache.py, app/services/question_provenance.py, app/api/routes/document_intelligence.py, frontend/intelliground-web/src/App.tsx, tests/test_stage6.py, tests/language_browser.cjs, evaluation/run_stage6.py, IMPLEMENTATION_PROGRESS.md.

Remaining acceptance: verify all panels and native-language wording personally on representative PDFs, including historical restoration and rapid switching under real provider latency. Uncached sections incur independent rendering/review calls and can be slow during fallback, while cache hits avoid those calls. No general fluency or exhaustive live language matrix claim. Existing Stage 5 performance limitations remain. Local development only, no Git publication action.

Final verification /tmp/ig6complete: **1366 passed**, zero failures/skips, two dependency warnings in 30.40 seconds. Stage 5 upload Chromium and deterministic audio smoke also passed. Git whitespace checks passed. All changes remain local. Stage 6 personal acceptance remains open.

## Stage 6 — natural multilingual document-grounded voice acceptance

The owner accepted text chat, document intelligence and panel language synchronization and requested a voice-only refinement. The supplied brief ended after the beginning of the conversational-continuity section. All changes remain local under AGENTS.md.

Existing architecture diagnosis: the semantic planner provided one primary speech act and limited continuations. Compound greetings could omit hearing or wellbeing confirmation. Assistant-activity and acknowledgement turns lacked specific response paths. Social replies could imply readiness before checking the committed document indexes. The streaming route could accept detected Urdu even though speech support is unavailable. Short English acknowledgements could change the prior spoken language. Historical context was already preserved through recent evidenced exchanges.

Implementation: expanded the voice planner's structured social acts and current-utterance flags, introduced localized bounded response composition for greetings, hearing confirmation, assistant activity/body questions, brief acknowledgements and document readiness. Exact common utterances retain the fast path. Other utterances use the existing semantic planner and provider gateway. Substantive sentences cannot be silently discarded as brief acknowledgements, silence or noise. The optional structured-result validator runs at the gateway provider boundary so invalid plans can trigger OpenAI fallback. Previous-turn greeting/hearing flags are filtered from unrelated current requests. Ordinary social replies are composed from trusted localized phrases and context-dependent continuations, with no PDF retrieval. The assistant makes no claims of eating, sleeping, having a body or assessing microphone quality.

The new voice-only document status helper checks the authorized committed index and source when a document exists, or the owner's latest upload job and worker lease when no document exists. It distinguishes missing, preparing, failed and unavailable states. The voice session and existing status badge use the backend readiness result. Social conversation remains available during preparation or after failed upload. Document requests receive the appropriate localized guidance without retrieval when the document is unavailable. Existing conversation ownership and binding remain enforced. If a different PDF becomes active while a voice session is open, reopen the voice session for that document. Existing active-document and global text-language preference are not changed by voice turns.

Automatic selection retains the prior supported language for ambiguous acknowledgements, and recognizes a confidently detected new language even after an explicit spoken language request. The interactive WebSocket responds politely in the last supported language for unsupported spoken languages, including Urdu, without sending unsupported speech to Timbre. The older REST endpoint's Urdu text-only return contract remains compatible, with an explicit unavailable-audio message and the previous supported speech language retained. Explicit unsupported provider locale takes precedence over ambiguity. Existing provider classification, voice RAG, independent evaluation, citations, cancellation, emotion, pacing and ten configured voice languages remain intact. A voice-only missing-evidence message now also applies to low-confidence retrieval, while translation failure and invalid page have separate categories.

### Live verification

Opt-in evaluation/run_stage6_voice.py creates a fresh synthetic PDF, database and user and uses actual semantic planning, configured gateway, local retrieval, independent reviewers and Timbre. First live run /tmp/ig6voicelive exposed Evon misrouting the Kannada meal, Hindi assistant activity and document requests as acknowledgements. Added structured plan validation, then verified fallback and corrected stale greeting/hearing flags (/tmp/ig6voicelive2). Final targeted run /tmp/ig6voicelive3 used synthetic transcripts and spoken-language metadata with direct shared voice orchestration. No physical microphone or audible playback. Results:

| Case | Language | Result | Latency ms | Provider |
| --- | --- | --- | ---: | --- |
| Hearing check without PDF | en | Hearing confirmed, upload invitation, no evidence | 4 | Local |
| Compound greeting, hearing and wellbeing with PDF | en | All three acknowledged, document invitation, no evidence | 1745 | Evon |
| Personal meal | kn | “ನಾನು ಊಟ ಮಾಡುವುದಿಲ್ಲ. ಕೇಳಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದ! ನಿಮ್ಮ ಊಟ ಆಯಿತೇ? ನಿಮ್ಮ ದಾಖಲೆಯ ಬಗ್ಗೆ ಕೇಳಿ. ಯಾವ ಭಾಗ ನೋಡೋಣ?” No evidence | 4384 | OpenAI fallback |
| Assistant activity | hi | “मैं दस्तावेज़ समझने और प्रमाण के साथ समझाने में आपकी मदद के लिए यहाँ हूँ। अपने दस्तावेज़ के बारे में पूछिए। कौन सा हिस्सा देखें?” No evidence | 2242 | OpenAI fallback |
| Dinner according to PDF | en | Dinner is scheduled at 19:30 according to the uploaded event schedule. Page/chunk 1/1 | 3969 | Evon |
| Contextual workshop location | en | The workshop takes place in Room Two according to the uploaded event schedule. Page/chunk 1/1 | 3475 | Evon |

Both actual RAG answers independently scored grounding 1.0, correctness 1.0 and citation quality 1.0, AUTO_APPROVE, in the isolated evaluation records. Kannada Timbre first PCM arrived in 807 ms after TTS began (3840 bytes), separately from planning and delivery. The fallback meal and activity paths incurred more latency than local fast responses. No general latency improvement is claimed. Real Prisma REST on existing public Kannada and Hindi WAVs, /tmp/ig6voicestt, returned kn-IN and hi-IN respectively, with detection selecting kn then hi, 1695 and 1467 ms. That probe used separate prerecorded requests with retained prior-language state, not a physical conversation or a single live STT socket. Prior all-ten-language STT/TTS verification is retained. Current live testing is representative, not exhaustive native-language verification.

### Regression results and remaining acceptance

Targeted baseline voice/provider/language tests 452 passed after preserving the REST Urdu text-only contract. Final targeted voice tests 454 passed. Entire backend suite /tmp/ig6voiceactualfull **1402 passed**, zero failures/skips, two dependency warnings in 28.87 seconds. This is 36 additional cases beyond the accepted 1366 baseline. New tests cover compound social acts with and without a PDF across all ten configured spoken languages, ready/processing/failed/unavailable guidance, short ambiguities, explicit unsupported locale, resuming auto detection, interrupted upload lease, meaning-sensitive routing and rejecting an invalid plan through actual gateway fallback. Frontend TypeScript and production build passed, lint six warnings and no errors. Chromium voice /tmp/ig6voicebrowser verifies the processing badge, simulated stale audio cancellation (0.2 ms to Web Audio stop), and existing playback paths. Global language/panel browser regression /tmp/ig6voicelangbrowser passed. Existing UI design was preserved except accurate status text. Git whitespace checks passed.

Files changed: app/services/voice_dialogue.py, app/services/voice_phrases.py, app/services/voice_document_state.py, app/services/language_detection_service.py, app/services/llm/fallback.py, app/models/query_models.py, app/services/rag_orchestration_service.py, app/api/routes/voice.py, frontend/intelliground-web/src/VoiceAgent.tsx, tests/test_stage6_voice.py, tests/voice_browser.cjs, evaluation/run_stage6_voice.py and this report.

Remaining limitations: the semantic planner has probabilistic behavior and the validation catches obvious discarded substantive speech, not every possible semantic misclassification. Social variation uses bounded local phrase composition rather than arbitrary free-form model responses. Native-speaker fluency, natural code-switching in physical conversation, microphone acoustics, speaker playback, spontaneous interruptions and full personal acceptance remain open. The existing Stage 5 provider-dependent latency limitations remain. Continue to preserve previous stage functionality, test locally and obtain explicit owner approval before publication. No release actions performed.

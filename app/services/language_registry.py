"""Authoritative application and provider language registry."""

import re

LANGUAGE_REGISTRY = {
    "en": {"name": "English", "locale": "en-IN"},
    "kn": {"name": "Kannada", "locale": "kn-IN"},
    "hi": {"name": "Hindi", "locale": "hi-IN"},
    "ta": {"name": "Tamil", "locale": "ta-IN"},
    "te": {"name": "Telugu", "locale": "te-IN"},
    "ml": {"name": "Malayalam", "locale": "ml-IN"},
    "mr": {"name": "Marathi", "locale": "mr-IN"},
    "gu": {"name": "Gujarati", "locale": "gu-IN"},
    "bn": {"name": "Bengali", "locale": "bn-IN"},
    "pa": {"name": "Punjabi", "locale": "pa-IN"},
    # Retained in the application/text registry. Current verified Gnani voice
    # mappings do not include Urdu, so voice requests fail explicitly rather
    # than silently speaking English.
    "ur": {"name": "Urdu", "locale": "ur-IN"},
}

LANGUAGE_CODES = frozenset(LANGUAGE_REGISTRY)

def generation_unavailable(language: str | None) -> str:
    messages = {
        "en": "The language model service is temporarily unavailable. Please try again later.",
        "kn": "ಭಾಷಾ ಮಾದರಿ ಸೇವೆ ತಾತ್ಕಾಲಿಕವಾಗಿ ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
        "hi": "भाषा मॉडल सेवा अस्थायी रूप से उपलब्ध नहीं है। कृपया बाद में फिर प्रयास करें।",
        "ta": "மொழி மாதிரிச் சேவை தற்காலிகமாகக் கிடைக்கவில்லை. பின்னர் மீண்டும் முயலவும்.",
        "te": "భాషా మోడల్ సేవ తాత్కాలికంగా అందుబాటులో లేదు. దయచేసి తర్వాత మళ్లీ ప్రయత్నించండి.",
        "ml": "ഭാഷാ മോഡൽ സേവനം താൽക്കാലികമായി ലഭ്യമല്ല. ദയവായി പിന്നീട് വീണ്ടും ശ്രമിക്കുക.",
        "mr": "भाषा मॉडेल सेवा तात्पुरती अनुपलब्ध आहे. कृपया नंतर पुन्हा प्रयत्न करा.",
        "gu": "ભાષા મોડેલ સેવા અસ્થાયી રીતે ઉપલબ્ધ નથી. કૃપા કરીને પછી ફરી પ્રયાસ કરો.",
        "bn": "ভাষা মডেল পরিষেবা সাময়িকভাবে অনুপলব্ধ। অনুগ্রহ করে পরে আবার চেষ্টা করুন।",
        "pa": "ਭਾਸ਼ਾ ਮਾਡਲ ਸੇਵਾ ਅਸਥਾਈ ਤੌਰ 'ਤੇ ਉਪਲਬਧ ਨਹੀਂ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਬਾਅਦ ਵਿੱਚ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।",
        "ur": "زبان کے ماڈل کی خدمت عارضی طور پر دستیاب نہیں ہے۔ براہ کرم بعد میں دوبارہ کوشش کریں۔",
    }
    return messages.get(language, messages["en"])


LANGUAGE_NAMES = {code: item["name"] for code, item in LANGUAGE_REGISTRY.items()}

TEXT_MESSAGES = {
    "en": {"summary": "Grounded multilingual summary generated successfully.", "questions": "Grounded multilingual questions generated successfully.", "conversation": "Conversational response generated.", "success": "Answer generated successfully.", "review": "Answer generated, but additional human review is recommended.", "human_review": "Human review is required before this answer can be released.", "unknown": "An unrecognized evaluation decision was returned. Human review is required."},
    "hi": {"summary": "प्रमाणित बहुभाषी सारांश सफलतापूर्वक तैयार किया गया।", "questions": "प्रमाणित बहुभाषी प्रश्न सफलतापूर्वक तैयार किए गए।", "conversation": "बातचीत का उत्तर तैयार किया गया।", "success": "उत्तर सफलतापूर्वक तैयार किया गया।", "review": "उत्तर तैयार है, लेकिन अतिरिक्त मानवीय समीक्षा की सलाह दी जाती है।", "human_review": "यह उत्तर जारी करने से पहले मानवीय समीक्षा आवश्यक है।", "unknown": "अज्ञात मूल्यांकन निर्णय मिला। मानवीय समीक्षा आवश्यक है।"},
    "kn": {"summary": "ಆಧಾರಿತ ಬಹುಭಾಷಾ ಸಾರಾಂಶವನ್ನು ಯಶಸ್ವಿಯಾಗಿ ರಚಿಸಲಾಗಿದೆ.", "questions": "ಆಧಾರಿತ ಬಹುಭಾಷಾ ಪ್ರಶ್ನೆಗಳನ್ನು ಯಶಸ್ವಿಯಾಗಿ ರಚಿಸಲಾಗಿದೆ.", "conversation": "ಸಂಭಾಷಣೆಯ ಉತ್ತರವನ್ನು ರಚಿಸಲಾಗಿದೆ.", "success": "ಉತ್ತರವನ್ನು ಯಶಸ್ವಿಯಾಗಿ ರಚಿಸಲಾಗಿದೆ.", "review": "ಉತ್ತರವನ್ನು ರಚಿಸಲಾಗಿದೆ, ಆದರೆ ಹೆಚ್ಚುವರಿ ಮಾನವ ಪರಿಶೀಲನೆ ಶಿಫಾರಸು ಮಾಡಲಾಗಿದೆ.", "human_review": "ಈ ಉತ್ತರವನ್ನು ಬಿಡುಗಡೆ ಮಾಡುವ ಮೊದಲು ಮಾನವ ಪರಿಶೀಲನೆ ಅಗತ್ಯವಿದೆ.", "unknown": "ಗುರುತಿಸಲಾಗದ ಮೌಲ್ಯಮಾಪನ ನಿರ್ಧಾರ ಬಂದಿದೆ. ಮಾನವ ಪರಿಶೀಲನೆ ಅಗತ್ಯವಿದೆ."},
    "ta": {"summary": "ஆதாரமுள்ள பன்மொழிச் சுருக்கம் வெற்றிகரமாக உருவாக்கப்பட்டது.", "questions": "ஆதாரமுள்ள பன்மொழிக் கேள்விகள் வெற்றிகரமாக உருவாக்கப்பட்டன.", "conversation": "உரையாடல் பதில் உருவாக்கப்பட்டது.", "success": "பதில் வெற்றிகரமாக உருவாக்கப்பட்டது.", "review": "பதில் உருவாக்கப்பட்டது; கூடுதல் மனித மதிப்பாய்வு பரிந்துரைக்கப்படுகிறது.", "human_review": "இந்தப் பதிலை வெளியிடுவதற்கு முன் மனித மதிப்பாய்வு தேவை.", "unknown": "அறியப்படாத மதிப்பீட்டு முடிவு கிடைத்தது. மனித மதிப்பாய்வு தேவை."},
    "te": {"summary": "ఆధారాలతో కూడిన బహుభాషా సారాంశం విజయవంతంగా రూపొందించబడింది.", "questions": "ఆధారాలతో కూడిన బహుభాషా ప్రశ్నలు విజయవంతంగా రూపొందించబడ్డాయి.", "conversation": "సంభాషణ సమాధానం రూపొందించబడింది.", "success": "సమాధానం విజయవంతంగా రూపొందించబడింది.", "review": "సమాధానం రూపొందించబడింది, కానీ అదనపు మానవ సమీక్ష సిఫార్సు చేయబడింది.", "human_review": "ఈ సమాధానాన్ని విడుదల చేయడానికి ముందు మానవ సమీక్ష అవసరం.", "unknown": "గుర్తించని మూల్యాంకన నిర్ణయం వచ్చింది. మానవ సమీక్ష అవసరం."},
    "ml": {"summary": "തെളിവ് അടിസ്ഥാനമാക്കിയ ബഹുഭാഷാ സംഗ്രഹം വിജയകരമായി തയ്യാറാക്കി.", "questions": "തെളിവ് അടിസ്ഥാനമാക്കിയ ബഹുഭാഷാ ചോദ്യങ്ങൾ വിജയകരമായി തയ്യാറാക്കി.", "conversation": "സംഭാഷണ മറുപടി തയ്യാറാക്കി.", "success": "മറുപടി വിജയകരമായി തയ്യാറാക്കി.", "review": "മറുപടി തയ്യാറാക്കി, എന്നാൽ അധിക മനുഷ്യപരിശോധന ശുപാർശ ചെയ്യുന്നു.", "human_review": "ഈ മറുപടി നൽകുന്നതിന് മുമ്പ് മനുഷ്യപരിശോധന ആവശ്യമാണ്.", "unknown": "തിരിച്ചറിയാത്ത മൂല്യനിർണയ തീരുമാനം ലഭിച്ചു. മനുഷ്യപരിശോധന ആവശ്യമാണ്."},
    "mr": {"summary": "पुराव्यावर आधारित बहुभाषिक सारांश यशस्वीपणे तयार करण्यात आला.", "questions": "पुराव्यावर आधारित बहुभाषिक प्रश्न यशस्वीपणे तयार करण्यात आले.", "conversation": "संवादाचे उत्तर तयार करण्यात आले.", "success": "उत्तर यशस्वीपणे तयार करण्यात आले.", "review": "उत्तर तयार करण्यात आले, परंतु अतिरिक्त मानवी पुनरावलोकनाची शिफारस आहे.", "human_review": "हे उत्तर देण्यापूर्वी मानवी पुनरावलोकन आवश्यक आहे.", "unknown": "अज्ञात मूल्यमापन निर्णय मिळाला. मानवी पुनरावलोकन आवश्यक आहे."},
    "gu": {"summary": "પુરાવા આધારિત બહુભાષી સારાંશ સફળતાપૂર્વક બનાવવામાં આવ્યો.", "questions": "પુરાવા આધારિત બહુભાષી પ્રશ્નો સફળતાપૂર્વક બનાવવામાં આવ્યા.", "conversation": "વાતચીતનો જવાબ બનાવવામાં આવ્યો.", "success": "જવાબ સફળતાપૂર્વક બનાવવામાં આવ્યો.", "review": "જવાબ બનાવવામાં આવ્યો છે, પરંતુ વધારાની માનવીય સમીક્ષા ભલામણ કરવામાં આવે છે.", "human_review": "આ જવાબ આપવા પહેલાં માનવીય સમીક્ષા જરૂરી છે.", "unknown": "અજાણ્યો મૂલ્યાંકન નિર્ણય મળ્યો. માનવીય સમીક્ષા જરૂરી છે."},
    "bn": {"summary": "প্রমাণভিত্তিক বহুভাষিক সারাংশ সফলভাবে তৈরি হয়েছে।", "questions": "প্রমাণভিত্তিক বহুভাষিক প্রশ্ন সফলভাবে তৈরি হয়েছে।", "conversation": "কথোপকথনের উত্তর তৈরি হয়েছে।", "success": "উত্তর সফলভাবে তৈরি হয়েছে।", "review": "উত্তর তৈরি হয়েছে, তবে অতিরিক্ত মানবীয় পর্যালোচনার পরামর্শ দেওয়া হচ্ছে।", "human_review": "এই উত্তর প্রকাশের আগে মানবীয় পর্যালোচনা প্রয়োজন।", "unknown": "অজ্ঞাত মূল্যায়ন সিদ্ধান্ত পাওয়া গেছে। মানবীয় পর্যালোচনা প্রয়োজন।"},
    "pa": {"summary": "ਸਬੂਤ-ਅਧਾਰਿਤ ਬਹੁਭਾਸ਼ੀ ਸਾਰ ਸਫਲਤਾਪੂਰਵਕ ਤਿਆਰ ਕੀਤਾ ਗਿਆ।", "questions": "ਸਬੂਤ-ਅਧਾਰਿਤ ਬਹੁਭਾਸ਼ੀ ਸਵਾਲ ਸਫਲਤਾਪੂਰਵਕ ਤਿਆਰ ਕੀਤੇ ਗਏ।", "conversation": "ਗੱਲਬਾਤ ਦਾ ਜਵਾਬ ਤਿਆਰ ਕੀਤਾ ਗਿਆ।", "success": "ਜਵਾਬ ਸਫਲਤਾਪੂਰਵਕ ਤਿਆਰ ਕੀਤਾ ਗਿਆ।", "review": "ਜਵਾਬ ਤਿਆਰ ਕੀਤਾ ਗਿਆ ਹੈ, ਪਰ ਵਾਧੂ ਮਨੁੱਖੀ ਸਮੀਖਿਆ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਹੈ।", "human_review": "ਇਹ ਜਵਾਬ ਜਾਰੀ ਕਰਨ ਤੋਂ ਪਹਿਲਾਂ ਮਨੁੱਖੀ ਸਮੀਖਿਆ ਲੋੜੀਂਦੀ ਹੈ।", "unknown": "ਅਣਪਛਾਤਾ ਮੁਲਾਂਕਣ ਫੈਸਲਾ ਮਿਲਿਆ। ਮਨੁੱਖੀ ਸਮੀਖਿਆ ਲੋੜੀਂਦੀ ਹੈ."},
    "ur": {"summary": "ثبوت پر مبنی کثیر لسانی خلاصہ کامیابی سے تیار کیا گیا۔", "questions": "ثبوت پر مبنی کثیر لسانی سوالات کامیابی سے تیار کیے گئے۔", "conversation": "گفتگو کا جواب تیار کیا گیا۔", "success": "جواب کامیابی سے تیار کیا گیا۔", "review": "جواب تیار کیا گیا ہے، لیکن اضافی انسانی جائزے کی سفارش ہے۔", "human_review": "یہ جواب جاری کرنے سے پہلے انسانی جائزہ ضروری ہے۔", "unknown": "نامعلوم تشخیصی فیصلہ موصول ہوا۔ انسانی جائزہ ضروری ہے۔"},
}


def localized_text_message(code: str | None, key: str) -> str:
    language = (code or "en").strip().lower()
    return TEXT_MESSAGES.get(language, TEXT_MESSAGES["en"]).get(key, TEXT_MESSAGES["en"]["success"])

# These are script families, not language detectors.  Hindi and Marathi both
# use Devanagari, while Urdu uses an Arabic-derived script and Punjabi uses
# Gurmukhi.  Keeping this mapping here prevents each generator from inventing
# a different language/script policy.
LANGUAGE_SCRIPT_GROUPS = {
    "en": "latin",
    "hi": "devanagari",
    "mr": "devanagari",
    "bn": "bengali",
    "gu": "gujarati",
    "pa": "gurmukhi",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
    "ml": "malayalam",
    "ur": "arabic",
}

SCRIPT_RANGES = {
    "latin": ((0x0041, 0x005A), (0x0061, 0x007A)),
    "devanagari": ((0x0900, 0x097F),),
    "bengali": ((0x0980, 0x09FF),),
    "gujarati": ((0x0A80, 0x0AFF),),
    "gurmukhi": ((0x0A00, 0x0A7F),),
    "tamil": ((0x0B80, 0x0BFF),),
    "telugu": ((0x0C00, 0x0C7F),),
    "kannada": ((0x0C80, 0x0CFF),),
    "malayalam": ((0x0D00, 0x0D7F),),
    "arabic": ((0x0600, 0x06FF),),
}


def language_script_group(code: str) -> str:
    """Return the canonical script family for a registered text language."""
    return LANGUAGE_SCRIPT_GROUPS[validate_language(code)]


def devanagari_language(text: str):
    """Identify distinctive vocabulary and inflections in shared Devanagari."""
    words = set(re.findall(r"[ऀ-ॣॱ-ॿ]+", text))
    marathi_words = {
        "आहे", "आहेत", "आहेस", "कधी", "मला", "काय", "आणि", "मध्ये",
        "करा", "नाही", "कसे", "हीच", "कुठे", "वाजता", "तुम्हाला", "तुम्ही",
        "आम्हाला", "आम्ही", "त्यांना", "लागेल", "आणावे", "कोणत्या", "कोणते",
        "येथे", "त्यामुळे", "यामुळे", "असल्यास", "सकाळी", "ओळखपत्र",
    }
    hindi_words = {
        "है", "हैं", "में", "मुझे", "कब", "क्या", "और", "नहीं", "करें", "कहाँ",
        "आपको", "आपका", "आपके", "चाहिए", "होगा", "होगी", "होगे", "लाना",
        "लिए", "इसलिए", "क्योंकि", "बजे", "पहले", "सुबह", "प्रतिभागियों",
    }
    mr = bool(words & marathi_words) or any(
        word.endswith(("साठी", "मध्ये", "ण्यासाठी", "ण्यास")) for word in words
    )
    hi = bool(words & hindi_words)
    if mr != hi:
        return "mr" if mr else "hi"
    return None


def shares_script_with_other_language(source: str | None, target: str | None) -> bool:
    """Whether differing registered languages use the same written script."""
    return bool(
        source in LANGUAGE_SCRIPT_GROUPS
        and target in LANGUAGE_SCRIPT_GROUPS
        and source != target
        and LANGUAGE_SCRIPT_GROUPS[source] == LANGUAGE_SCRIPT_GROUPS[target]
    )


def needs_semantic_language_check(text: str, language: str) -> bool:
    """Ask for a semantic check when shared script and vocabulary are ambiguous."""
    group = language_script_group(language)
    shared = sum(script == group for script in LANGUAGE_SCRIPT_GROUPS.values()) > 1
    if not shared:
        return False
    if group == "devanagari":
        # The retroflex lateral ळ is common in Marathi. Hindi can contain
        # it in a proper noun or quotation, so ask the semantic reviewer
        # instead of automatically rejecting the spelling.
        return devanagari_language(text) is None or (language == "hi" and "ळ" in text)
    return False


def output_instruction(language: str) -> str:
    script = language_script_group(language)
    return (f"Write fluent {LANGUAGE_NAMES[language]} ({language}) in its native {script} script. "
            "Use natural vocabulary and grammar for that language even when another "
            "language shares the script. Prefer idiomatic native expressions and avoid unnecessary English mixing. "
            "Preserve names, dates, numbers, formulas, technical terminology, quantities, units and negation. "
            "Keep necessary original quotations exact and distinguish them from your explanation.")


def is_language_supported_text(text: str, code: str) -> bool:
    """Validate generated text without confusing script with language.

    Latin technical terms and punctuation are neutral in Indic output.  The
    validator therefore requires meaningful target-script content rather than
    requiring every character to belong to that script.  Hindi/Marathi share
    a script. Distinctive function words help disambiguate clear cases.
    """
    language = validate_language(code)
    prose = re.sub(r'“[^”]+”|"[^"]+"|`[^`]+`', '', text)
    if any(c.isalpha() for c in prose):
        text = prose
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    if language in {"mr", "hi"} and devanagari_language(text) not in {None, language}:
        return False
    group = LANGUAGE_SCRIPT_GROUPS[language]
    ranges = SCRIPT_RANGES[group]

    def in_group(char: str) -> bool:
        point = ord(char)
        return any(start <= point <= end for start, end in ranges)

    target_count = sum(in_group(char) for char in letters)
    if group == "latin":
        return target_count / len(letters) > 0.5

    # Latin technical terms, acronyms, product names, dates, and numbers are
    # neutral in Indic output. Do not let a long ``API/PDF/NREGA`` token make
    # otherwise valid selected-language prose fail its script check. Other
    # non-target scripts remain disallowed, and target-script prose is still
    # required so an English-only answer cannot pass for an Indic language.
    neutral_latin = sum(
        (0x0041 <= ord(char) <= 0x005A) or (0x0061 <= ord(char) <= 0x007A)
        for char in letters
    )
    non_neutral_letters = len(letters) - neutral_latin
    if target_count == 0:
        return False
    if len(letters) <= 12:
        minimum = 1
    else:
        minimum = max(2, min(8, round(non_neutral_letters * 0.20)))
    return target_count >= minimum and target_count * 2 > non_neutral_letters

# Configured current Prisma/Timbre languages. Urdu is intentionally
# absent until the configured provider account/model confirms it.
GNANI_VOICE_LANGUAGE_CODES = {
    code: item["locale"] for code, item in LANGUAGE_REGISTRY.items() if code != "ur"
}

# A locale mapping is configuration, not proof that the provider account and
# selected model can actually transcribe or synthesize that language.  Keep
# this distinction explicit so callers never silently substitute English.
PROVIDER_CAPABILITIES = {
    "prisma_stt": {
        **{code: "unverified" for code in GNANI_VOICE_LANGUAGE_CODES},
        "ur": "unsupported",
    },
    "timbre_tts": {
        **{code: "unverified" for code in GNANI_VOICE_LANGUAGE_CODES},
        "ur": "unsupported",
    },
}


def language_capabilities(code: str):
    from app.services.voice_catalogue import available_voices

    voice = code in GNANI_VOICE_LANGUAGE_CODES
    return dict(text=code in LANGUAGE_CODES, stt=voice, tts=voice,
                auto_detection=voice, streaming=voice,
                catalogue=[v["id"] for v in available_voices() if any(lang["code"] == code for lang in v["languages"])] if voice else [])


def provider_capability(provider: str, code: str | None) -> str:
    normalized = (code or "").strip().lower()
    return PROVIDER_CAPABILITIES.get(provider, {}).get(normalized, "unsupported")


def validate_language(code: str | None, *, voice: bool = False) -> str:
    normalized = (code or "").strip().lower()
    allowed = GNANI_VOICE_LANGUAGE_CODES if voice else LANGUAGE_REGISTRY
    if normalized not in allowed:
        scope = "voice" if voice else "text"
        raise ValueError(f"Unsupported {scope} language '{code}'.")
    return normalized


# Ordered explicitly to keep message translations independent of UI ordering.
_ERROR_LANGUAGES = "en kn hi ta te ml mr gu bn pa ur".split()
_FAILURES = {
    "wrong_language": (
        "I couldn't produce an answer in the selected language. Please try again.|"
        "ಆಯ್ಕೆ ಮಾಡಿದ ಭಾಷೆಯಲ್ಲಿ ಉತ್ತರಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.|"
        "चुनी हुई भाषा में उत्तर नहीं दे पाया। कृपया फिर कोशिश करें।|"
        "தேர்ந்தெடுத்த மொழியில் பதிலளிக்க முடியவில்லை. மீண்டும் முயலவும்.|"
        "ఎంచుకున్న భాషలో సమాధానం ఇవ్వలేకపోయాను. మళ్లీ ప్రయత్నించండి.|"
        "തിരഞ്ഞെടുത്ത ഭാഷയിൽ മറുപടി നൽകാനായില്ല. വീണ്ടും ശ്രമിക്കുക.|"
        "निवडलेल्या भाषेत उत्तर देता आले नाही. पुन्हा प्रयत्न करा.|"
        "પસંદ કરેલી ભાષામાં જવાબ આપી શકાયો નથી. ફરી પ્રયાસ કરો.|"
        "নির্বাচিত ভাষায় উত্তর দিতে পারিনি। আবার চেষ্টা করুন।|"
        "ਚੁਣੀ ਭਾਸ਼ਾ ਵਿੱਚ ਜਵਾਬ ਨਹੀਂ ਦੇ ਸਕਿਆ। ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।|"
        "منتخب زبان میں جواب نہیں دے سکا۔ دوبارہ کوشش کریں۔"
    ),
    "translation_failure": (
        "I couldn't translate the question for search. Try rephrasing it.|"
        "ಹುಡುಕಾಟಕ್ಕಾಗಿ ಪ್ರಶ್ನೆಯನ್ನು ಅನುವಾದಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಬೇರೆ ರೀತಿಯಲ್ಲಿ ಕೇಳಿ.|"
        "खोज के लिए प्रश्न का अनुवाद नहीं हो पाया। कृपया दूसरे शब्दों में पूछें।|"
        "தேடலுக்காகக் கேள்வியை மொழிபெயர்க்க முடியவில்லை. வேறு விதமாகக் கேளுங்கள்.|"
        "శోధన కోసం ప్రశ్నను అనువదించలేకపోయాను. మరోలా అడగండి.|"
        "തിരയാൻ ചോദ്യം വിവർത്തനം ചെയ്യാനായില്ല. മറ്റൊരു രീതിയിൽ ചോദിക്കൂ.|"
        "शोधासाठी प्रश्नाचे भाषांतर करता आले नाही. वेगळ्या शब्दांत विचारा.|"
        "શોધ માટે પ્રશ્નનો અનુવાદ થઈ શક્યો નથી. બીજી રીતે પૂછો.|"
        "খোঁজার জন্য প্রশ্নটি অনুবাদ করতে পারিনি। অন্যভাবে জিজ্ঞাসা করুন।|"
        "ਖੋਜ ਲਈ ਸਵਾਲ ਦਾ ਅਨੁਵਾਦ ਨਹੀਂ ਹੋ ਸਕਿਆ। ਹੋਰ ਤਰੀਕੇ ਨਾਲ ਪੁੱਛੋ।|"
        "تلاش کے لیے سوال کا ترجمہ نہیں ہو سکا۔ دوسرے الفاظ میں پوچھیں۔"
    ),
    "retrieval_failure": (
        "I couldn't search the PDF. Please try again.|PDF ಹುಡುಕಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.|"
        "PDF में खोज नहीं हो पाई। फिर कोशिश करें।|PDF இல் தேட முடியவில்லை. மீண்டும் முயலவும்.|"
        "PDFలో వెతకలేకపోయాను. మళ్లీ ప్రయత్నించండి.|PDF തിരയാനായില്ല. വീണ്ടും ശ്രമിക്കുക.|"
        "PDF मध्ये शोध घेता आला नाही. पुन्हा प्रयत्न करा.|PDFમાં શોધ થઈ શકી નથી. ફરી પ્રયાસ કરો.|"
        "PDF-এ খুঁজতে পারিনি। আবার চেষ্টা করুন।|PDF ਵਿੱਚ ਖੋਜ ਨਹੀਂ ਹੋ ਸਕੀ। ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।|"
        "پی ڈی ایف میں تلاش نہیں ہو سکی۔ دوبارہ کوشش کریں۔"
    ),
}
_FAILURE_MESSAGES = {
    key: dict(zip(_ERROR_LANGUAGES, messages.split("|"), strict=True))
    for key, messages in _FAILURES.items()
}


def failure_message(language: str | None, code: str) -> str:
    if code == "language_recovery_failed":
        code = "wrong_language"
    if code == "invalid_grounding":
        return localized_text_message(language, "human_review")
    if code in _FAILURE_MESSAGES:
        return _FAILURE_MESSAGES[code].get(language, _FAILURE_MESSAGES[code]["en"])
    return generation_unavailable(language)

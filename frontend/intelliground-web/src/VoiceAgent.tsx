import { useCallback, useEffect, useRef, useState } from 'react'

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api'
const apiOrigin = API.replace(/\/api\/?$/, '')
const imageUrl = (path?: string) =>
  path ? (path.startsWith('http') ? path : `${apiOrigin}${path}`) : ''
const api = async (path: string, init: RequestInit = {}) => {
  const headers =
    init.body instanceof FormData
      ? init.headers
      : { 'Content-Type': 'application/json', ...(init.headers || {}) }
  const response = await fetch(API + path, {
    ...init,
    headers,
    credentials: 'include',
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok)
    throw Error(
      data.detail || data.message || `Request failed (${response.status})`,
    )
  return data
}
const withTimeout = <T,>(
  promise: Promise<T>,
  ms: number,
  label = 'Operation',
) =>
  new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(
      () =>
        reject(
          Error(`${label} timed out after ${Math.round(ms / 1000)} seconds.`),
        ),
      ms,
    )
    promise.then(
      (value) => {
        window.clearTimeout(timer)
        resolve(value)
      },
      (cause) => {
        window.clearTimeout(timer)
        reject(cause)
      },
    )
  })
type VoiceDocument = { filename: string; document_available?: boolean }
type VoiceEvidence = {
  page_number?: number
  snippet?: string
  image_path?: string
  chunk_id?: number
  citation?: string
}
type VoiceEvaluation = {
  evaluation_id?: string
  decision?: string
  overall_confidence?: number
}
type StudioLanguage = { code: string; name: string }
type StudioVoice = {
  id: string
  name: string
  model: string
  gender?: 'Female' | 'Male'
  best_for?: string
  style?: string
  description: string
  use_case?: string
  languages: StudioLanguage[]
}
type VoiceState =
  | 'IDLE'
  | 'INITIALIZING'
  | 'CONNECTING'
  | 'LISTENING'
  | 'USER_SPEAKING'
  | 'TRANSCRIBING'
  | 'PROCESSING'
  | 'RETRIEVING'
  | 'SPEAKING'
  | 'INTERRUPTED'
  | 'ERROR'
  | 'RECONNECTING'
  | 'ENDING'
const MIC_TIMEOUT_MS = 10000
const SOCKET_TIMEOUT_MS = 12000
const VOICE_LANGUAGE_NAMES: Record<string, string> = {
  kn: 'Kannada',
  te: 'Telugu',
  ta: 'Tamil',
  hi: 'Hindi',
  en: 'English',
  ml: 'Malayalam',
  bn: 'Bengali',
  gu: 'Gujarati',
  pa: 'Punjabi',
  mr: 'Marathi',
}
const DEFAULT_RESPONSE_EMOTIONS = ['AUTO']
const Mark = () => (
  <span className="mark small">
    <i />
    <i />
    <i />
  </span>
)
const voiceLog = (event: string, details?: Record<string, unknown>) =>
  console.info(`[VoiceAgent] ${event}`, details || '')

const previewScript = (voiceName: string, language: string) =>
  (
    ({
      en: `Hello, I am ${voiceName}, your assistant. I help you understand documents and answer questions. Shall we explore your document together? I hope you like my voice.`,
      kn: `ನಮಸ್ಕಾರ, ನಾನು ${voiceName}, ನಿಮ್ಮ ಸಹಾಯಕ. ನಿಮ್ಮ ದಾಖಲೆಗಳನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಮತ್ತು ಪ್ರಶ್ನೆಗಳಿಗೆ ಉತ್ತರಿಸಲು ನಾನು ಸಹಾಯ ಮಾಡುತ್ತೇನೆ. ನಾವು ನಿಮ್ಮ ದಾಖಲೆಯನ್ನು ಒಟ್ಟಿಗೆ ಅನ್ವೇಷಿಸೋಣವೇ? ನನ್ನ ಧ್ವನಿ ನಿಮಗೆ ಇಷ್ಟವಾಗುತ್ತದೆ ಎಂದು ಭಾವಿಸುತ್ತೇನೆ.`,
      hi: `नमस्ते, मैं ${voiceName}, आपका सहायक हूँ। मैं आपके दस्तावेज़ों को समझने और प्रश्नों के उत्तर देने में आपकी सहायता करता हूँ। क्या हम आपके दस्तावेज़ को साथ मिलकर देखें? आशा है आपको मेरी आवाज़ पसंद आएगी।`,
      ta: `வணக்கம், நான் ${voiceName}, உங்கள் உதவியாளர். உங்கள் ஆவணங்களைப் புரிந்துகொண்டு கேள்விகளுக்குப் பதிலளிக்க நான் உதவுகிறேன். உங்கள் ஆவணத்தை நாம் ஒன்றாக ஆராயலாமா? என் குரல் உங்களுக்கு பிடிக்கும் என்று நம்புகிறேன்.`,
      te: `నమస్కారం, నేను ${voiceName}, మీ సహాయకుడిని. మీ పత్రాలను అర్థం చేసుకోవడంలో మరియు ప్రశ్నలకు సమాధానాలు ఇవ్వడంలో నేను మీకు సహాయం చేస్తాను. మనం మీ పత్రాన్ని కలిసి పరిశీలిద్దామా? నా స్వరం మీకు నచ్చుతుందని ఆశిస్తున్నాను.`,
      ml: `നമസ്കാരം, ഞാൻ ${voiceName}, നിങ്ങളുടെ സഹായി. നിങ്ങളുടെ രേഖകൾ മനസ്സിലാക്കാനും ചോദ്യങ്ങൾക്ക് ഉത്തരം നൽകാനും ഞാൻ നിങ്ങളെ സഹായിക്കും. നമുക്ക് നിങ്ങളുടെ രേഖ ഒരുമിച്ച് പരിശോധിക്കാമോ? എന്റെ ശബ്ദം നിങ്ങൾക്ക് ഇഷ്ടപ്പെടുമെന്ന് പ്രതീക്ഷിക്കുന്നു.`,
      mr: `नमस्कार, मी ${voiceName}, तुमचा सहाय्यक आहे. तुमची कागदपत्रे समजून घेण्यास आणि प्रश्नांची उत्तरे देण्यास मी तुम्हाला मदत करतो. आपण तुमचे कागदपत्र एकत्र पाहूया का? माझा आवाज तुम्हाला आवडेल अशी आशा आहे.`,
      bn: `নমস্কার, আমি ${voiceName}, আপনার সহকারী। আপনার নথি বুঝতে এবং প্রশ্নের উত্তর দিতে আমি আপনাকে সাহায্য করি। আমরা কি আপনার নথিটি একসঙ্গে দেখে নিতে পারি? আশা করি আমার কণ্ঠ আপনার ভালো লাগবে।`,
      gu: `નમસ્તે, હું ${voiceName}, તમારો સહાયક છું. તમારા દસ્તાવેજોને સમજવામાં અને પ્રશ્નોના જવાબ આપવામાં હું તમને મદદ કરું છું. શું આપણે તમારો દસ્તાવેજ સાથે મળીને તપાસીએ? આશા છે કે તમને મારો અવાજ ગમશે.`,
      pa: `ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ ${voiceName}, ਤੁਹਾਡਾ ਸਹਾਇਕ ਹਾਂ। ਮੈਂ ਤੁਹਾਡੇ ਦਸਤਾਵੇਜ਼ ਸਮਝਣ ਅਤੇ ਸਵਾਲਾਂ ਦੇ ਜਵਾਬ ਦੇਣ ਵਿੱਚ ਤੁਹਾਡੀ ਮਦਦ ਕਰਦਾ ਹਾਂ। ਕੀ ਅਸੀਂ ਤੁਹਾਡੇ ਦਸਤਾਵੇਜ਼ ਨੂੰ ਮਿਲ ਕੇ ਵੇਖੀਏ? ਮੈਨੂੰ ਉਮੀਦ ਹੈ ਕਿ ਤੁਹਾਨੂੰ ਮੇਰੀ ਆਵਾਜ਼ ਪਸੰਦ ਆਵੇਗੀ।`,
    }) as Record<string, string>
  )[language] ||
  `Hello, I am ${voiceName}, your assistant. I help you understand documents and answer questions. Shall we explore your document together? I hope you like my voice.`

function microphoneError(cause: unknown) {
  if (cause instanceof DOMException) {
    if (
      cause.name === 'NotAllowedError' ||
      cause.name === 'PermissionDeniedError'
    )
      return 'Microphone permission was denied. Allow microphone access in your browser and retry.'
    if (cause.name === 'NotFoundError')
      return 'No microphone was found. Connect a microphone and retry.'
    if (cause.name === 'NotReadableError')
      return 'The microphone is busy or unavailable. Close other apps using it and retry.'
    if (cause.name === 'SecurityError')
      return 'Microphone access is blocked. Use HTTPS or localhost and retry.'
  }
  return cause instanceof Error
    ? cause.message
    : 'Microphone access could not be initialized.'
}

const WORKLET_SOURCE = `class PCM16Processor extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buffer = new Float32Array(512)
    this.offset = 0
    this.noiseFloor = .008
    this.activeFrames = 0
    this.pending = []
    this.tail = 0
  }
  emitFrame() {
    let sum = 0, peak = 0
    const pcm = new Int16Array(512)
    for (let i=0; i<512; i++) {
      const sample = Math.max(-1, Math.min(1, this.buffer[i]))
      sum += sample*sample
      peak = Math.max(peak, Math.abs(sample))
      pcm[i] = sample<0 ? sample*32768 : sample*32767
    }
    const rms = Math.sqrt(sum/512)
    const threshold = Math.max(.018, this.noiseFloor*2.6, this.noiseFloor+.009)
    // Reject isolated high-crest clicks. Keep pre-roll for speech consonants.
    const impulse = peak > rms*9
    const candidate = rms>threshold && !impulse
    this.activeFrames = candidate ? Math.min(6,this.activeFrames+1) : Math.max(0,this.activeFrames-2)
    if (!candidate && !impulse) this.noiseFloor = this.noiseFloor*.985+rms*.015
    const confirmed = this.activeFrames>=3
    this.pending.push(pcm)
    if (confirmed) this.tail=9
    const previous = this.pending.length>2 ? this.pending.shift() : null
    const frame = previous && this.tail>0 ? previous : new Int16Array(512)
    if (this.tail) this.tail--
    this.port.postMessage({buffer:frame.buffer,level:confirmed?Math.max(rms,.07):0,raw_level:rms,speech_confirmed:confirmed},[frame.buffer])
  }
  process(inputs, outputs) {
    const input = inputs[0]?.[0]
    let index=0
    while (input && index<input.length) {
      const count=Math.min(input.length-index,512-this.offset)
      this.buffer.set(input.subarray(index,index+count),this.offset)
      this.offset+=count
      index+=count
      if (this.offset===512) { this.emitFrame(); this.offset=0 }
    }
    outputs[0]?.[0]?.fill(0)
    return true
  }
}
registerProcessor('pcm16-processor',PCM16Processor)`

export default function VoiceAgent({
  document,
  language,
  responseLength = 'medium',
  onClose,
  onTurn,
}: {
  document: VoiceDocument
  language: string
  responseLength?: 'short' | 'medium' | 'large'
  onClose: () => void
  onTurn?: (
    question: string,
    answer: string,
    evidence?: VoiceEvidence[],
    evaluation?: VoiceEvaluation | null,
  ) => void
}) {
  const [state, setState] = useState<VoiceState>('IDLE'),
    [transcript, setTranscript] = useState(''),
    [answer, setAnswer] = useState(''),
    [evidence, setEvidence] = useState<VoiceEvidence[]>([]),
    [evaluation, setEvaluation] = useState<VoiceEvaluation | null>(null),
    [emotion, setEmotion] = useState<any>({
      emotion: 'NEUTRAL',
      intensity: 0,
      avatar: 'neutral',
    }),
    [error, setError] = useState(''),
    [muted, setMuted] = useState(false),
    [turns, setTurns] = useState(0),
    [audioLevel, setAudioLevel] = useState(0),
    [voiceInputLanguage, setVoiceInputLanguage] = useState(''),
    [voiceResponseLanguage, setVoiceResponseLanguage] = useState('Auto')
  const [documentState, setDocumentState] = useState(document.filename === 'No PDF uploaded' ? 'missing' : document.document_available === false ? 'unavailable' : 'ready')
  const [documentName, setDocumentName] = useState(document.filename)
  const documentStatus = ({ready:'● Ready',missing:'Voice',processing:'Processing',failed:'Upload failed',unavailable:'Unavailable'} as Record<string,string>)[documentState] || 'Voice'
  const [outputMuted, setOutputMuted] = useState(false)
  const [studioOpen, setStudioOpen] = useState(false),
    [voices, setVoices] = useState<StudioVoice[]>([]),
    [savedVoice, setSavedVoice] = useState<string | null>(null),
    [draftVoice, setDraftVoice] = useState<string | null>(null),
    [responseEmotion, setResponseEmotion] = useState('AUTO'),
    [supportedEmotions, setSupportedEmotions] = useState(
      DEFAULT_RESPONSE_EMOTIONS,
    ),
    [voiceFilter, setVoiceFilter] = useState('all'),
    [voiceSearch, setVoiceSearch] = useState(''),
    [languageFilter, setLanguageFilter] = useState('all'),
    [studioLoading, setStudioLoading] = useState(false),
    [studioError, setStudioError] = useState(''),
    [previewing, setPreviewing] = useState<string | null>(null),
    [savingVoice, setSavingVoice] = useState(false)
  const mounted = useRef(true),
    active = useRef(false),
    languageRef = useRef(language),
    mutedRef = useRef(false),
    sending = useRef(false),
    stateRef = useRef<VoiceState>('IDLE'),
    transcriptRef = useRef(''),
    stream = useRef<MediaStream | null>(null),
    context = useRef<AudioContext | null>(null),
    worklet = useRef<AudioWorkletNode | null>(null),
    socket = useRef<WebSocket | null>(null),
    socketTimer = useRef<number | null>(null),
    heartbeat = useRef<number | null>(null),
    audio = useRef<HTMLAudioElement | null>(null),
    audioUrl = useRef<string | null>(null),
    audioGeneration = useRef(0),
    responseGeneration = useRef(-1),
    playbackContext = useRef<AudioContext | null>(null),
    playbackNextTime = useRef(0),
    playbackSources = useRef(new Set<AudioBufferSourceNode>()),
    audioComplete = useRef(false),
    initializeRef = useRef<() => void>(() => {})
  const outputMutedRef = useRef(false)
  const previewRequest = useRef<AbortController | null>(null)
  const previewAudio = useRef<HTMLAudioElement | null>(null),
    previewUrl = useRef<string | null>(null)
  const stopPreview = useCallback(() => {
    previewRequest.current?.abort()
    previewAudio.current?.pause()
    previewAudio.current = null
    if (previewUrl.current) {
      URL.revokeObjectURL(previewUrl.current)
      previewUrl.current = null
    }
    setPreviewing(null)
  }, [])
  const openStudio = useCallback(async () => {
    setStudioOpen(true)
    setStudioError('')
    setStudioLoading(true)
    try {
      const [catalogue, preference] = await Promise.all([
        api('/voice/voices'),
        api('/voice/preferences'),
      ])
      const nextVoices = Array.isArray(catalogue.voices) ? catalogue.voices : []
      const nextEmotions =
        Array.isArray(preference.delivery_styles) &&
        preference.delivery_styles.length
          ? preference.delivery_styles
          : DEFAULT_RESPONSE_EMOTIONS
      setVoices(nextVoices)
      setSupportedEmotions(nextEmotions)
      setSavedVoice(preference.voice_id || null)
      setDraftVoice(preference.voice_id || nextVoices[0]?.id || null)
      setResponseEmotion(
        nextEmotions.includes(preference.response_emotion)
          ? preference.response_emotion
          : 'AUTO',
      )
    } catch (cause) {
      setStudioError(
        cause instanceof Error
          ? cause.message
          : 'Voice catalogue could not be loaded.',
      )
    } finally {
      setStudioLoading(false)
    }
  }, [])
  const closeStudio = useCallback(() => {
    stopPreview()
    setStudioOpen(false)
  }, [stopPreview])
  const previewVoice = useCallback(
    async (voice: StudioVoice) => {
      if (previewing) return
      stopPreview()
      const controller = new AbortController()
      previewRequest.current = controller
      const previewLanguage =
        languageFilter === 'all'
          ? languageRef.current === 'auto'
            ? 'en'
            : languageRef.current
          : languageFilter
      setStudioError('')
      setPreviewing(voice.id)
      try {
        const response = await fetch(`${API}/voice/voices/preview`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          signal: controller.signal,
          body: JSON.stringify({
            voice_id: voice.id,
            language: previewLanguage,
            text: previewScript(voice.name, previewLanguage),
          }),
        })
        if (!response.ok) {
          const data = await response.json().catch(() => ({}))
          throw Error(data.detail || 'Voice preview failed.')
        }
        const blob = await response.blob()
        if (controller.signal.aborted || !mounted.current) return
        const url = URL.createObjectURL(blob)
        previewUrl.current = url
        const player = new Audio(url)
        previewAudio.current = player
        player.onended = stopPreview
        await player.play()
      } catch (cause) {
        if (controller.signal.aborted) return
        setStudioError(
          cause instanceof Error ? cause.message : 'Voice preview failed.',
        )
        setPreviewing(null)
      }
    },
    [languageFilter, previewing, stopPreview],
  )
  const saveVoice = useCallback(async () => {
    if (!draftVoice) return
    setSavingVoice(true)
    setStudioError('')
    try {
      const saved = await api('/voice/preferences', {
        method: 'PUT',
        body: JSON.stringify({
          voice_id: draftVoice,
          language:
            languageRef.current === 'auto' ? undefined : languageRef.current,
          response_emotion: responseEmotion,
        }),
      })
      setSavedVoice(saved.voice_id)
      closeStudio()
    } catch (cause) {
      setStudioError(
        cause instanceof Error
          ? cause.message
          : 'Voice preference could not be saved.',
      )
    } finally {
      setSavingVoice(false)
    }
  }, [closeStudio, draftVoice, responseEmotion])
  const filteredVoices = voices.filter(
    (voice) =>
      (voiceFilter === 'all' || voice.gender?.toLowerCase() === voiceFilter) &&
      (!voiceSearch ||
        voice.name.toLowerCase().includes(voiceSearch.toLowerCase()) ||
        voice.description.toLowerCase().includes(voiceSearch.toLowerCase())) &&
      (languageFilter === 'all' ||
        voice.languages.some((language) => language.code === languageFilter)),
  )
  const studioLanguages = voices[0]?.languages || []
  useEffect(
    () => () => {
      stopPreview()
    },
    [stopPreview],
  )
  useEffect(() => {
    languageRef.current = language
  }, [language])
  useEffect(() => {
    api('/voice/preferences')
      .then((preference) => {
        const nextEmotions =
          Array.isArray(preference.delivery_styles) &&
          preference.delivery_styles.length
            ? preference.delivery_styles
            : DEFAULT_RESPONSE_EMOTIONS
        setSupportedEmotions(nextEmotions)
        setResponseEmotion(
          nextEmotions.includes(preference.response_emotion)
            ? preference.response_emotion
            : 'AUTO',
        )
      })
      .catch(() => {})
  }, [])
  useEffect(() => {
    const current = socket.current
    if (current?.readyState === WebSocket.OPEN)
      current.send(
        JSON.stringify({ type: 'config', response_emotion: responseEmotion }),
      )
  }, [responseEmotion])
  const epoch = useRef(0),
    session = useRef(''),
    reconnectTimer = useRef(0)
  const gain = useRef<GainNode | null>(null)
  const seen = useRef(new Set<string>()),
    speakingStarted = useRef(0),
    speechEnd = useRef(0)
  const previewActive = useRef(false)
  useEffect(() => {
    previewActive.current = studioOpen
  }, [studioOpen])
  const releaseAudio = useCallback(() => {
    audioGeneration.current++
    const player = audio.current
    if (player) {
      player.onplay = null
      player.onended = null
      player.onerror = null
      player.pause()
      player.removeAttribute('src')
      player.load()
    }
    audio.current = null
    if (audioUrl.current) URL.revokeObjectURL(audioUrl.current)
    audioUrl.current = null
    playbackSources.current.forEach((source) => {
      source.onended = null
      source.stop()
      source.disconnect()
    })
    playbackSources.current.clear()
    playbackNextTime.current = 0
    audioComplete.current = false
    speakingStarted.current = 0
  }, [])
  const closeSocket = useCallback(() => {
    window.clearTimeout(reconnectTimer.current)
    if (socketTimer.current !== null) window.clearTimeout(socketTimer.current)
    if (heartbeat.current !== null) window.clearInterval(heartbeat.current)
    const ws = socket.current
    socket.current = null
    if (ws) {
      ws.onmessage = null
      ws.onclose = null
      if (ws.readyState === WebSocket.OPEN)
        ws.send(JSON.stringify({ type: 'end' }))
      ws.close()
    }
  }, [])
  const cleanup = useCallback(() => {
    active.current = false
    epoch.current++
    sending.current = false
    closeSocket()
    if (worklet.current) {
      worklet.current.port.onmessage = null
      worklet.current.disconnect()
    }
    worklet.current = null
    stream.current?.getTracks().forEach((track) => track.stop())
    stream.current = null
    context.current?.close().catch(() => {})
    context.current = null
    releaseAudio()
    playbackContext.current?.close().catch(() => {})
    playbackContext.current = null
    gain.current = null
  }, [closeSocket, releaseAudio])
  const ready = useCallback(() => {
    if (active.current) setState(mutedRef.current ? 'IDLE' : 'LISTENING')
  }, [])
  const interrupt = useCallback(() => {
    const start = performance.now()
    const generation = responseGeneration.current
    if (socket.current?.readyState !== WebSocket.OPEN) return
    socket.current.send(JSON.stringify({ type: 'interrupt', generation }))
    responseGeneration.current++
    seen.current.clear()
    releaseAudio()
    setState('INTERRUPTED')
    voiceLog('interrupt_stop_issued', { ms: performance.now() - start })
  }, [releaseAudio])
  useEffect(() => {
    if (
      studioOpen &&
      ['SPEAKING', 'PROCESSING', 'RETRIEVING'].includes(stateRef.current)
    )
      interrupt()
  }, [studioOpen, interrupt])
  const finished = useCallback(() => {
    if (speechEnd.current)
      voiceLog('turn_playback_finished', {
        ms: performance.now() - speechEnd.current,
      })
    speakingStarted.current = 0
    ready()
  }, [ready])
  const playbackStart = useCallback((delay = 0) => {
    if (!speakingStarted.current) {
      speakingStarted.current = performance.now()
      if (speechEnd.current)
        voiceLog('scheduled_first_audio', {
          ms: speakingStarted.current - speechEnd.current + delay,
        })
    }
    setState('SPEAKING')
  }, [])
  const playAudio = useCallback(
    (message: any) => {
      const token = audioGeneration.current
      const bytes = Uint8Array.from(atob(message.audio_base64), (c) =>
        c.charCodeAt(0),
      )
      if (message.type === 'audio') {
        const url = URL.createObjectURL(
          new Blob([bytes], { type: message.content_type || 'audio/wav' }),
        )
        audioUrl.current = url
        const player = new Audio(url)
        audio.current = player
        player.muted = outputMutedRef.current
        player.onplay = () => playbackStart()
        player.onended = () => {
          if (token === audioGeneration.current) {
            releaseAudio()
            finished()
          }
        }
        const failed = () => {
          if (token === audioGeneration.current) {
            releaseAudio()
            setError('Playback failed. Your answer is available as text.')
            ready()
          }
        }
        player.onerror = failed
        void player.play().catch(failed)
        return
      }
      const ctx =
        playbackContext.current ||
        (playbackContext.current = new AudioContext())
      if (ctx.state === 'suspended') void ctx.resume()
      if (!gain.current) {
        gain.current = ctx.createGain()
        gain.current.connect(ctx.destination)
      }
      gain.current.gain.value = outputMutedRef.current ? 0 : 1
      const pcm = new Int16Array(bytes.buffer)
      const buffer = ctx.createBuffer(
        1,
        pcm.length,
        message.sample_rate || 48000,
      )
      const channel = buffer.getChannelData(0)
      for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768
      const source = ctx.createBufferSource()
      source.buffer = buffer
      source.connect(gain.current)
      const start = Math.max(ctx.currentTime + 0.01, playbackNextTime.current)
      playbackNextTime.current = start + buffer.duration
      playbackSources.current.add(source)
      source.onended = () => {
        playbackSources.current.delete(source)
        if (
          token === audioGeneration.current &&
          audioComplete.current &&
          !playbackSources.current.size
        )
          finished()
      }
      source.start(start)
      playbackStart((start - ctx.currentTime + ctx.baseLatency) * 1000)
    },
    [finished, playbackStart, ready, releaseAudio],
  )
  const handleMessage = useCallback(
    (message: any) => {
      const { type, generation } = message
      if (Number.isInteger(generation)) {
        if (generation < responseGeneration.current) return
        if (generation > responseGeneration.current) {
          releaseAudio()
          seen.current.clear()
          responseGeneration.current = generation
        }
        const key = [type, message.phase, message.sequence].join('/')
        if (seen.current.has(key)) return
        seen.current.add(key)
      }
      const reportedDocumentState = message.document_state || message.result?.document_state
      if (reportedDocumentState) setDocumentState(reportedDocumentState)
      if (type === 'listening') {
        sending.current = true
        ready()
      } else if (type === 'transcript') {
        transcriptRef.current = message.text
        setTranscript(message.text)
        if (!speakingStarted.current) setState('TRANSCRIBING')
      } else if (type === 'processing') {
        setAnswer('')
        setEvidence([])
        setEvaluation(null)
        setError('')
        setState('PROCESSING')
        if (message.text) {
          transcriptRef.current = message.text
          setTranscript(message.text)
        } else {
          transcriptRef.current = ''
          setTranscript('')
        }
      } else if (type === 'retrieving') setState('RETRIEVING')
      else if (type === 'processing_progress')
        setEmotion({ emotion: 'THINKING', avatar: 'thinking' })
      else if (type === 'speaking' || type === 'answer') {
        releaseAudio()
        const result = message.result || message
        const response =
          result.voice_response_language ||
          result.response_language ||
          languageRef.current
        const value = result.answer || result.message || ''
        const sources = result.evidence || [],
          rating = result.evaluation || null
        if (!message.initial) setVoiceInputLanguage(result.voice_input_language || '')
        setVoiceResponseLanguage(response)
        languageRef.current = response
        setAnswer(value)
        setEvidence(sources)
        setEvaluation(rating)
        const delivery = result.response_tone || 'neutral'
        setEmotion({ emotion: delivery.toUpperCase(), avatar: delivery })
        if (!message.initial && transcriptRef.current) {
          setTurns((n) => n + 1)
          onTurn?.(transcriptRef.current, value, sources, rating)
          window.dispatchEvent(
            new CustomEvent('voice-turn', {
              detail: {
                question: transcriptRef.current,
                answer: value,
                evidence: sources,
                evaluation: rating,
                responseLanguage: response,
              },
            }),
          )
        }
        setState('PROCESSING')
      } else if (type === 'audio_chunk' || type === 'audio') {
        if (!audioComplete.current) playAudio(message)
      } else if (type === 'audio_complete') {
        audioComplete.current = true
        if (!playbackSources.current.size) finished()
      } else if (type === 'interrupted') {
        releaseAudio()
        ready()
      } else if (type === 'speech_unavailable') {
        releaseAudio()
        setError('Speech unavailable. The text above is still available.')
        ready()
      } else if (type === 'error') {
        releaseAudio()
        setError(message.message || 'Voice session failed.')
        setState('ERROR')
      }
    },
    [finished, onTurn, playAudio, ready, releaseAudio],
  )
  const initialize = useCallback(async () => {
    cleanup()
    const id = epoch.current
    const current = () => active.current && epoch.current === id
    active.current = true
    setError('')
    setState('INITIALIZING')
    const fail = (message: string) => {
      if (current()) {
        cleanup()
        setError(message)
        setState('ERROR')
      }
    }
    const connect = (attempt: number) => {
      if (!current()) return
      closeSocket()
      releaseAudio()
      sending.current = false
      seen.current.clear()
      responseGeneration.current = 0
      setState(attempt ? 'RECONNECTING' : 'CONNECTING')
      const protocol = apiOrigin.startsWith('https:') ? 'wss' : 'ws'
      const ws = new WebSocket(
        protocol +
          '://' +
          new URL(apiOrigin).host +
          '/api/voice/sessions/' +
          session.current +
          '/stream',
      )
      socket.current = ws
      let connected = false
      socketTimer.current = window.setTimeout(
        () => ws.close(),
        SOCKET_TIMEOUT_MS,
      )
      ws.onopen = () => {
        if (socket.current !== ws) return
        ws.send(
          JSON.stringify({
            type: 'auth',
            response_length: responseLength,
            welcome: !attempt && !answerRef.current,
          }),
        )
        heartbeat.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN)
            ws.send(JSON.stringify({ type: 'ping' }))
        }, 15000)
      }
      ws.onmessage = (event) => {
        if (!current() || socket.current !== ws) return
        let message
        try {
          message = JSON.parse(event.data)
        } catch {
          return
        }
        if (message.type === 'listening' && !connected) {
          connected = true
          if (socketTimer.current !== null)
            window.clearTimeout(socketTimer.current)
          setError('')
        }
        if (message.type === 'speaking' || message.type === 'answer')
          answerRef.current = true
        handleMessage(message)
      }
      ws.onclose = (event) => {
        if (!current() || socket.current !== ws) return
        closeSocket()
        releaseAudio()
        sending.current = false
        if (event.code === 1008 || attempt >= 3) {
          fail(
            event.code === 1008
              ? 'Voice session authorization failed. Sign in again.'
              : 'Voice connection lost. Check the network and retry.',
          )
          return
        }
        setState('RECONNECTING')
        reconnectTimer.current = window.setTimeout(
          () => connect(attempt + 1),
          400 * 2 ** attempt,
        )
      }
    }
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw Error('Microphone access requires HTTPS or localhost.')
      const pending = navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })
      void pending.then(
        (tracks) => {
          if (!current()) tracks.getTracks().forEach((track) => track.stop())
        },
        () => {},
      )
      const acquired = await withTimeout(
        pending,
        MIC_TIMEOUT_MS,
        'Microphone permission',
      )
      if (!current()) return
      stream.current = acquired
      acquired.getAudioTracks().forEach((track) => {
        track.enabled = !mutedRef.current
      })
      const ctx = new AudioContext({ sampleRate: 16000 })
      context.current = ctx
      const url = URL.createObjectURL(
        new Blob([WORKLET_SOURCE], { type: 'application/javascript' }),
      )
      try {
        await ctx.audioWorklet.addModule(url)
      } finally {
        URL.revokeObjectURL(url)
      }
      if (!current()) return
      await ctx.resume()
      if (!current()) return
      const node = new AudioWorkletNode(ctx, 'pcm16-processor')
      worklet.current = node
      ctx.createMediaStreamSource(acquired).connect(node)
      node.connect(ctx.destination)
      let voiced = false,
        frames = 0
      node.port.onmessage = ({ data }) => {
        const ws = socket.current
        if (!current() || !sending.current || ws?.readyState !== WebSocket.OPEN)
          return
        if (mutedRef.current || previewActive.current) {
          if (ws.bufferedAmount < 8192) ws.send(new ArrayBuffer(1024))
          voiced = false
          frames = 0
          return
        }
        const level = data.level
        setAudioLevel(Math.min(1, level * 4))
        frames = level > 0.06 ? frames + 1 : 0
        if (!voiced && level) {
          voiced = true
          if (stateRef.current === 'LISTENING') setState('USER_SPEAKING')
        }
        if (
          frames === 2 &&
          ['SPEAKING', 'PROCESSING', 'RETRIEVING'].includes(stateRef.current)
        )
          interrupt()
        if (voiced && !level) {
          voiced = false
          speechEnd.current = performance.now()
          if (stateRef.current === 'USER_SPEAKING') ready()
        }
        if (ws.bufferedAmount < 8192) ws.send(data.buffer)
      }
      setState('CONNECTING')
      if (!session.current) {
        const created = await withTimeout(
          api('/voice/sessions', {
            method: 'POST',
            body: JSON.stringify({
              response_language: 'auto',
              speech_input_language: 'auto',
              speech_output_language: 'auto',
              response_length: responseLength,
            }),
          }),
          SOCKET_TIMEOUT_MS,
          'Voice session',
        )
        if (!current()) return
        if (!created.id) throw Error('Unable to start a voice session.')
        session.current = created.id
        if (created.document_state) setDocumentState(created.document_state)
        if (created.document_name) setDocumentName(created.document_name)
      }
      connect(0)
    } catch (cause) {
      fail(microphoneError(cause))
    }
  }, [
    cleanup,
    closeSocket,
    handleMessage,
    interrupt,
    ready,
    releaseAudio,
    responseLength,
  ])
  const answerRef = useRef(false)
  useEffect(() => {
    stateRef.current = state
  }, [state])
  useEffect(() => {
    initializeRef.current = () => void initialize()
  }, [initialize])
  useEffect(() => {
    mounted.current = true
    // Let StrictMode finish its initial cleanup before requesting a microphone.
    const start = window.setTimeout(() => void initialize(), 0)
    return () => {
      window.clearTimeout(start)
      mounted.current = false
      cleanup()
    }
  }, [cleanup, initialize])
  function toggleMute() {
    mutedRef.current = !mutedRef.current
    setMuted(mutedRef.current)
    stream.current?.getAudioTracks().forEach((track) => {
      track.enabled = !mutedRef.current
    })
    if (['IDLE', 'USER_SPEAKING', 'LISTENING'].includes(stateRef.current))
      ready()
  }
  function toggleOutput() {
    const next = !outputMutedRef.current
    outputMutedRef.current = next
    setOutputMuted(next)
    if (audio.current) audio.current.muted = next
    if (gain.current) gain.current.gain.value = next ? 0 : 1
  }
  function end() {
    setState('ENDING')
    cleanup()
    onClose()
  }
  const languageIndicator = voiceInputLanguage
    ? `Auto-detect ON — Last detected ${VOICE_LANGUAGE_NAMES[voiceInputLanguage] || voiceInputLanguage}`
    : 'Auto-detect ON'
  const status =
    (state === 'INITIALIZING' || state === 'CONNECTING'
      ? 'Connecting…'
      : state === 'RECONNECTING'
        ? 'Reconnecting…'
        : state === 'RETRIEVING'
          ? 'Retrieving document evidence…'
          : state === 'TRANSCRIBING'
            ? 'Transcribing…'
            : state === 'PROCESSING'
              ? 'Understanding and routing…'
              : state === 'LISTENING' || state === 'USER_SPEAKING'
                ? 'Listening…'
                : state === 'SPEAKING'
                  ? 'Speaking…'
                  : state === 'INTERRUPTED'
                    ? 'Interrupted — listening…'
                    : state === 'ERROR'
                      ? error
                      : state === 'IDLE'
                        ? muted
                          ? 'Microphone muted'
                          : 'Ready. Start speaking.'
                        : 'Ending conversation…') + ` · ${languageIndicator}`
  const evidencePanel = evidence.length > 0 && (
    <details className="voice-evidence">
      <summary>Supporting Evidence ({evidence.length} sources)</summary>
      {evidence.map((item, index) => (
        <article
          key={`${item.page_number || 'page'}-${item.chunk_id || index}`}
        >
          <b>Page {item.page_number || '—'}</b>
          {item.citation && <small>{item.citation}</small>}
          <p>{item.snippet || 'Original evidence paragraph unavailable.'}</p>
          {item.image_path && (
            <a
              href={imageUrl(item.image_path)}
              target="_blank"
              rel="noreferrer"
            >
              View Page
            </a>
          )}
        </article>
      ))}
    </details>
  )
  return (
    <div className="voice-screen">
      <div className="voice-grid-glow" aria-hidden="true" />
      <header className="voice-head">
        <div className="voice-brand">
          <Mark />
          <div>
            <b>IntelliGround Voice</b>
            <span>AI Powered Voice Agent</span>
          </div>
        </div>
        <div className="voice-document-pill">
          <span className="document-icon">▣</span>
          <strong>{documentName}</strong>
          <span className="ready-pill">
            {documentStatus}
          </span>
        </div>
        <div className="voice-head-actions">
          <span className="head-signal">▮▮▮</span>
          <button
            className="head-voice-button"
            onClick={openStudio}
            aria-label="Open Voice Studio"
          >
            ♧ <span>Voice: {savedVoice || 'Default'}</span>⌄
          </button>
        </div>
      </header>
      <div className="voice-layout">
        <aside className="voice-sidebar">
          <div className="sidebar-label">Session</div>
          <div className="sidebar-item active">
            <span>♩</span>Voice Conversation
          </div>
          <div className="sidebar-item">
            <span>☷</span>Conversation History
          </div>
          <button className="sidebar-item sidebar-button" onClick={openStudio}>
            <span>☷</span>Voice Settings
          </button>
          <div className="sidebar-foot">
            <span className="online-dot" />
            Secure document-grounded session
          </div>
        </aside>
        <main className="voice-main">
          <div className="voice-state-pill">
            <span>♩</span>
            <b>
              {state === 'ERROR'
                ? 'Attention'
                : state === 'USER_SPEAKING'
                  ? 'Listening'
                  : state.charAt(0) +
                    state.slice(1).toLowerCase().replace('_', ' ')}
            </b>
            <span className="mini-bars">▮▮▮</span>
          </div>
          <div className="voice-conversation">
            {transcript && (
              <div className="voice-transcript">
                <small>You</small>
                <p>{transcript}</p>
              </div>
            )}
            {answer && (
              <div className="voice-answer">
                <small>IntelliGround</small>
                <p>{answer}</p>
                {evidencePanel}
                {evaluation && (
                  <small className="voice-evaluation">
                    {evaluation.decision === 'AUTO_APPROVE'
                      ? 'Verified against document'
                      : 'Evaluation available'}
                  </small>
                )}
              </div>
            )}
          </div>
          <div className="voice-visual">
            <div className={`voice-emotion ${emotion.avatar}`}>
              <b>{emotion.emotion}</b>
            </div>
            <button
              className={`voice-orb ${state.toLowerCase()}`}
              style={{ '--voice-level': audioLevel } as React.CSSProperties}
              aria-label="Toggle microphone"
              onClick={toggleMute}
            >
              <div className="orb-core">
                <span className="orb-face">⌣</span>
              </div>
              <div className="orb-ring one" />
              <div className="orb-ring two" />
            </button>
          </div>
          <div className="voice-status">
            {status}
            {error && state !== 'ERROR' && <small>{error}</small>}
            {turns > 0 && (
              <small>
                {' '}
                · {turns} turn{turns === 1 ? '' : 's'}
              </small>
            )}
            {state === 'ERROR' && (
              <button
                className="voice-retry"
                onClick={() => initializeRef.current()}
              >
                Retry
              </button>
            )}
          </div>
          <div className="voice-waveform" aria-label="Live audio activity">
            {Array.from({ length: 25 }, (_, index) => (
              <i
                key={index}
                style={
                  {
                    '--bar-height': `${Math.max(10, Math.round((index % 5 === 0 ? 1 : 0.55) * Math.max(0.12, audioLevel) * 54))}px`,
                  } as React.CSSProperties
                }
              />
            ))}
          </div>
          <div className="voice-meta">
            <span className="emotion-chip">☺ {emotion.emotion}</span>
            <span>
              {!voiceInputLanguage
                ? 'Auto-detect On'
                : VOICE_LANGUAGE_NAMES[voiceInputLanguage] ||
                  voiceInputLanguage}
            </span>
            <b>·</b>
            <span>
              {VOICE_LANGUAGE_NAMES[voiceResponseLanguage] ||
                voiceResponseLanguage}
            </span>
          </div>
          <div className="voice-controls">
            <button
              onClick={toggleOutput}
              aria-label={
                outputMuted ? 'Unmute audio output' : 'Mute audio output'
              }
            >
              {outputMuted ? '◖×' : '◖))'}
            </button>
            <button
              onClick={toggleMute}
              aria-label={muted ? 'Unmute microphone' : 'Mute microphone'}
            >
              {muted ? '♩̸' : '♩'}
            </button>
            <button
              className="mic-control"
              onClick={toggleMute}
              aria-label={muted ? 'Unmute microphone' : 'Mute microphone'}
            >
              ♩
            </button>
            <button onClick={interrupt} aria-label="Stop voice response">
              Ⅱ
            </button>
            <button
              className="end-call"
              onClick={end}
              aria-label="End conversation"
            >
              ⌕
            </button>
          </div>
        </main>
        <aside className="voice-info-panel">
          <section className="info-card">
            <div className="info-card-title">
              <b>◈</b>
              <strong>Active Document</strong>
              <span className="check-mark">✓</span>
            </div>
            <div className="info-document">
              <span className="pdf-tile">PDF</span>
              <div>
                <b>{documentName}</b>
                <small>
                  {documentState === 'ready' ? 'Document ready · Grounded' : documentState === 'missing' ? 'Conversation available' : documentStatus}
                </small>
              </div>
            </div>
            <div className="info-divider" />
            <div className="info-row">
              <span>Mode</span>
              <b>Conversation + PDF</b>
            </div>
            <div className="info-row">
              <span>Language</span>
              <b>
                {VOICE_LANGUAGE_NAMES[voiceResponseLanguage] ||
                  voiceResponseLanguage}
              </b>
            </div>
          </section>
          <section className="info-card">
            <div className="info-card-title">
              <b>▮▮▮</b>
              <strong>Voice Agent</strong>
              <span className="info-mark">ⓘ</span>
            </div>
            <div className="info-row">
              <span>Mode</span>
              <b>Conversation + PDF</b>
            </div>
            <div className="info-row">
              <span>Language</span>
              <b>
                {VOICE_LANGUAGE_NAMES[voiceResponseLanguage] ||
                  voiceResponseLanguage}{' '}
                (Response)
              </b>
            </div>
            <div className="info-row">
              <span>Delivery</span>
              <b className="emotion-value">☺ {emotion.emotion}</b>
            </div>
            <div className="grounding-note">
              ♢ <span>Factual answers require document evidence.</span>
            </div>
          </section>
        </aside>
      </div>
      <label
        className={`voice-emotion-picker ${studioOpen ? 'in-settings' : 'hidden'}`}
      >
        Delivery style
        <select
          value={responseEmotion}
          onChange={(event) => setResponseEmotion(event.target.value)}
          aria-label="Delivery style"
        >
          {supportedEmotions.map((value) => (
            <option value={value} key={value}>
              {value === 'AUTO' ? 'Auto' : value}
            </option>
          ))}
        </select>
        <small>
          Styles adjust wording and pace. Timbre v2.5 does not offer acted
          emotions.
        </small>
      </label>
      {studioOpen && (
        <div className="voice-studio-backdrop" onMouseDown={closeStudio}>
          <section
            className="voice-studio"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <div className="voice-studio-head">
              <div>
                <span className="studio-kicker">Voice Studio</span>
                <h2>Choose a voice for responses</h2>
              </div>
              <button
                className="studio-close"
                onClick={closeStudio}
                aria-label="Close Voice Studio"
              >
                ×
              </button>
            </div>
            {studioLoading ? (
              <div className="studio-state">Loading available voices…</div>
            ) : (
              <>
                <div className="studio-filters">
                  <button
                    className={voiceFilter === 'all' ? 'active' : ''}
                    onClick={() => setVoiceFilter('all')}
                  >
                    All voices
                  </button>
                  <button
                    className={voiceFilter === 'female' ? 'active' : ''}
                    onClick={() => setVoiceFilter('female')}
                  >
                    Female
                  </button>
                  <button
                    className={voiceFilter === 'male' ? 'active' : ''}
                    onClick={() => setVoiceFilter('male')}
                  >
                    Male
                  </button>
                </div>
                <div className="studio-search">
                  <input
                    value={voiceSearch}
                    onChange={(event) => setVoiceSearch(event.target.value)}
                    placeholder="Search voices"
                    aria-label="Search voices"
                  />
                  <select
                    value={languageFilter}
                    onChange={(event) => setLanguageFilter(event.target.value)}
                    aria-label="Filter by language"
                  >
                    <option value="all">All languages</option>
                    {studioLanguages.map((language) => (
                      <option key={language.code} value={language.code}>
                        {language.name}
                      </option>
                    ))}
                  </select>
                </div>
                <p className="studio-note">
                  {voices.length} Timbre v2.5 voices · {filteredVoices.length}{' '}
                  shown
                </p>
                <div className="voice-list">
                  {filteredVoices.map((voice) => (
                    <div
                      className={`voice-card ${draftVoice === voice.id ? 'selected' : ''}`}
                      key={voice.id}
                    >
                      <button
                        className="preview-button"
                        onClick={() => previewVoice(voice)}
                        disabled={!!previewing}
                        aria-label={`Preview ${voice.name}`}
                      >
                        {previewing === voice.id ? 'Ⅱ' : '▶'}
                      </button>
                      <div className="voice-card-copy">
                        <div>
                          <strong>{voice.name}</strong>
                          <span className="voice-gender">{voice.gender}</span>
                          {draftVoice === voice.id && (
                            <span className="selected-pill">Selected</span>
                          )}
                        </div>
                        <p>{voice.description}</p>
                        <small>
                          {voice.style} · Best for {voice.best_for} ·{' '}
                          {voice.languages.map((item) => item.name).join(' · ')}
                        </small>
                      </div>
                      <button
                        className="voice-card-select"
                        onClick={() => setDraftVoice(voice.id)}
                        aria-label={`Select ${voice.name}`}
                      >
                        {draftVoice === voice.id ? '✓' : '○'}
                      </button>
                    </div>
                  ))}
                </div>
                {studioError && (
                  <div className="studio-error">{studioError}</div>
                )}
                <div className="studio-actions">
                  <button
                    className="studio-preview"
                    onClick={() => {
                      const selected = voices.find(
                        (voice) => voice.id === draftVoice,
                      )
                      if (selected) void previewVoice(selected)
                    }}
                    disabled={!draftVoice || !!previewing}
                  >
                    {previewing ? 'Previewing…' : '▶  Preview'}
                  </button>
                  <button
                    className="studio-save"
                    onClick={() => void saveVoice()}
                    disabled={!draftVoice || savingVoice}
                  >
                    {savingVoice ? 'Saving…' : 'Save voice'}
                  </button>
                </div>
              </>
            )}
          </section>
        </div>
      )}
    </div>
  )
}

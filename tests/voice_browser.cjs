// Run against local Vite. All backend traffic uses synthetic fixtures.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
;(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      '--autoplay-policy=no-user-gesture-required',
    ],
  })
  try {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', (e) => errors.push(e.name))
    let sessions = 0
    await page.route('**/api/**', (route) => {
      if (route.request().url().endsWith('/sessions')) sessions++
      return route.fulfill({ json: { id: 'test-session', document_state:'processing' } })
    })
    await page.route('**/src/main.tsx*', async (route) => {
      const response = await route.fetch()
      const body = (await response.text())
        .replace('/src/App.tsx', '/src/VoiceAgent.tsx')
        .replace(
          '_jsxDEV(App, {},',
          '_jsxDEV(App, {document:{filename:"No PDF uploaded"},language:"en",onClose:()=>{}},',
        )
      await route.fulfill({ response, body })
    })
    await page.addInitScript(() => {
      const Original = window.WebSocket
      window.sockets = []
      window.started = 0
      window.stopped = 0
      document.addEventListener(
        'click',
        (event) => {
          if (event.target.closest('[aria-label="Stop voice response"]'))
            window.clicked = performance.now()
        },
        true,
      )
      for (const [op, field] of [
        ['start', 'started'],
        ['stop', 'stopped'],
      ]) {
        const fn = AudioBufferSourceNode.prototype[op]
        AudioBufferSourceNode.prototype[op] = function (...args) {
          window[field]++
          if (op === 'stop') window.stopTime = performance.now()
          if (op === 'start' && window.pcmAt && !window.scheduled) {
            window.scheduled = {dispatch: performance.now()-window.pcmAt,
              lead: (args[0]-this.context.currentTime)*1000,
              baseLatency: this.context.baseLatency*1000}
          }
          return fn.apply(this, args)
        }
      }
      window.WebSocket = class extends Original {
        constructor(url, ...args) {
          if (!url.includes('/voice/sessions/')) {
            super(url, ...args)
            return
          }
          const fake = {
            readyState: 1,
            bufferedAmount: 0,
            controls: [],
            frames: 0,
            send(msg) {
              if (typeof msg === 'string') this.controls.push(JSON.parse(msg))
              else if (msg.byteLength === 1024) this.frames++
            },
            receive(msg) {
              this.onmessage({ data: JSON.stringify(msg) })
            },
            close() {
              this.readyState = 3
              this.onclose?.({ code: 1006 })
            },
          }
          window.sockets.push(fake)
          setTimeout(() => fake.onopen(), 5)
          return fake
        }
      }
    })
    page.setDefaultTimeout(6000)
    await page.goto(process.env.VOICE_TEST_URL || 'http://127.0.0.1:5278')
    await page.waitForFunction(() => window.sockets[0]?.controls.length)
    await page.locator('.ready-pill').getByText('Processing',{exact:true}).waitFor()
    await page.evaluate(() => window.sockets[0].receive({ type: 'listening' }))
    await page.waitForFunction(() => window.sockets[0].frames > 2)
    await page.getByLabel('Toggle microphone').click()
    await page.evaluate(() => {
      const ws = window.sockets[0]
      ws.receive({ type: 'transcript', text: 'Hi' })
      ws.receive({ type: 'processing', generation: 1, text: 'Hi' })
      ws.receive({ type: 'speaking', generation: 1, answer: 'Hello!' })
      window.chunk = {
        type: 'audio_chunk',
        generation: 1,
        sequence: 0,
        audio_base64: btoa('\0'.repeat(192000)),
        sample_rate: 48000,
      }
      window.pcmAt=performance.now()
      ws.receive(window.chunk)
      ws.receive(window.chunk)
    })
    await page.getByText('Hello!', { exact: true }).waitFor()
    assert.equal(await page.locator('.voice-evidence').count(), 0)
    await page.getByLabel('Stop voice response').click()
    const result = await page.evaluate(() => {
      const ws = window.sockets[0]
      ws.receive({ ...window.chunk, sequence: 1 })
      ws.receive({ type: 'interrupted', generation: 2 })
      ws.receive({
        type: 'processing',
        generation: 3,
        text: 'Explain page two',
      })
      ws.receive({ type: 'retrieving', generation: 3 })
      return [window.started, window.stopped, ws.controls.at(-1).generation]
    })
    assert.deepEqual(result, [1, 1, 1])
    console.log('PCM scheduling ms',await page.evaluate(()=>window.scheduled))
    console.log(
      'click to Web Audio stop ms',
      await page.evaluate(() => window.stopTime - window.clicked),
    )
    await page.getByText(/Retrieving document/).waitFor()
    await page.evaluate(() => {
      const ws = window.sockets[0]
      ws.receive({
        type: 'speaking',
        generation: 3,
        answer: 'Grounded',
        evidence: [{ page_number: 2 }],
      })
      ws.close()
    })
    await page.waitForFunction(() => window.sockets[1]?.controls.length)
    assert.equal(
      await page.evaluate(() => window.sockets[1].controls[0].welcome),
      false,
    )
    await page.evaluate(() => window.sockets[1].receive({ type: 'listening' }))
    await page.locator('.voice-evidence summary').click()
    await page.getByText('Page 2', { exact: true }).waitFor()
    await page.getByLabel('End conversation').click()
    assert.equal(sessions, 1)
    assert.deepEqual(errors, [])
    console.log('Chromium voice smoke passed')
  } finally {
    await browser.close()
  }
})().catch((err) => {
  console.error(err)
  process.exitCode = 1
})

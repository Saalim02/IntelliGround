const { chromium } = require('playwright')
const assert = require('node:assert/strict')
;(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH})
  try {
    const page=await browser.newPage()
    page.setDefaultTimeout(7000)
    const doc={active_doc_id:'d',active_filename:'training.pdf',evidence_language:'en',response_language:'ml'}
    const calls=[],asks=[]
    let fail=true, release
    const delayed=new Promise(resolve=>{release=resolve})
    const panel=(kind,lang)=>({
      status:'success',conversation_id:'c',response_language:lang,response_length:'medium',
      ...(kind==='summary'?{detailed_summary:lang+' summary',evidence:[{page_number:3}]}:
        kind==='topics'?{topics:[{title:lang+' topic',explanation:lang+' explanation',question_id:'topic-stable',topic_id:'topic-stable',document_id:'d'}]}:
        {questions:[{question:lang+' question',question_id:'stable',document_id:'d'}]})
    })
    await page.route('**/api/**',async route=>{
      const req=route.request(),url=new URL(req.url()).pathname
      let json={}
      if(url.endsWith('/current'))json={document:doc}
      if(url.endsWith('/conversations'))json={conversations:[{id:'c'}]}
      if(url.endsWith('/conversations/c'))json={id:'c',document_id:'d',document_name:doc.active_filename,document:doc,response_language:'ml',
        intelligence:Object.fromEntries(['summary','topics','questions'].map(k=>[k,panel(k,'ml')]))}
      const match=url.match(/\/document\/(summary|topics|questions)\/language$/)
      if(match){
        const lang=req.postDataJSON().response_language
        calls.push([match[1],lang])
        if(lang==='kn')await delayed
        if(lang==='hi'&&match[1]==='questions'&&fail){fail=false;return route.fulfill({status:503,json:{detail:'Retry questions'}})}
        json=panel(match[1],lang)
      }
      if(url.endsWith('/ask')){asks.push(req.postDataJSON());json={conversation_id:'c',answer:'answer',response_language:req.postDataJSON().response_language}}
      await route.fulfill({json}).catch(()=>{})
    })
    await page.goto(process.env.VOICE_TEST_URL||'http://127.0.0.1:5278')
    const lang=page.getByLabel('Response language',{exact:true}), input=page.getByLabel('Document question')
    await page.getByText('ml summary',{exact:true}).waitFor()
    await page.getByLabel('Suggested questions').getByRole('button').click()
    await lang.selectOption('kn')
    await lang.selectOption('hi')
    await page.getByText('hi summary',{exact:true}).waitFor()
    await page.getByText('Retry questions',{exact:true}).waitFor()
    await page.getByRole('button',{name:'↻ Suggested Questions'}).click()
    await page.getByText('hi question',{exact:true}).waitFor()
    assert.equal(await input.inputValue(),'hi question')
    await lang.selectOption('ta')
    await page.getByText('ta summary',{exact:true}).waitFor()
    await page.getByRole('button',{name:'ta question',exact:true}).waitFor()
    await page.getByText('ta topic — ta explanation',{exact:true}).waitFor()
    release()
    assert.equal(await page.getByText('kn summary',{exact:true}).count(),0)
    await input.press('Enter')
    await page.waitForFunction(()=>document.querySelector('select[aria-label="Response language"]')?.disabled===false)
    assert.equal(asks[0].response_language,'ta')
    assert.equal(asks[0].suggestion_provenance.question_id,'stable')
    await page.getByLabel('Suggested topics').getByRole('button').click()
    await input.fill('edited topic')
    await input.press('Enter')
    await page.waitForFunction(()=>document.querySelector('select[aria-label="Response language"]')?.disabled===false)
    assert.equal(asks[1].suggestion_provenance,undefined)
    await lang.selectOption('ml')
    await page.getByText('ml summary',{exact:true}).waitFor()
    await page.getByText('ml topic — ml explanation',{exact:true}).waitFor()
    assert.equal(await lang.locator('option').count(),11)
    await page.locator('button.new').click()
    assert.equal(await page.locator('.suggested-question').count(),0)
    console.log('Automatic summary/questions/topics switching, rapid changes, partial failure/retry, selected question identity and New Chat passed',calls.length)
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

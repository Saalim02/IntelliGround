const { chromium } = require('playwright')
const assert = require('node:assert/strict')
;(async () => {
  const browser = await chromium.launch({ executablePath:process.env.CHROMIUM_PATH })
  try {
    const page = await browser.newPage()
    page.setDefaultTimeout(6500)
    let stage = 'Extracting PDF', status = 'processing', submissions=0, cancelled=false
    const doc = {status:'success',active_doc_id:'new',filename:'report.pdf',total_pages:120,evidence_language:'en'}
    await page.route('**/api/**', async route => {
      const req=route.request(), path=new URL(req.url()).pathname
      let json={}
      if(path.endsWith('/upload-pdf')){
        submissions++
        assert.match(req.postData(), /name="deferred"/)
        json={status:'processing',job_id:'local'}
      } else if(path.endsWith('/progress')){
        json={status,stage,percentage:status==='completed'?100:20,result:status==='completed'?doc:null,error:'Unable to process PDF'}
      } else if(path.endsWith('/cancel')){
        cancelled=true
        json={status:'cancelled'}
      }
      await route.fulfill({json})
    })
    await page.goto('http://127.0.0.1:5278')
    const submit=()=>page.locator('input[type=file]').setInputFiles({name:'report.pdf',mimeType:'application/pdf',buffer:Buffer.from('%PDF-')})
    const notice=page.locator('.upload-status')
    await submit()
    for(const text of ['Extracting PDF','OCR processing','Indexing PDF']){
      stage=text
      await notice.getByText(text,{exact:true}).waitFor()
      assert.equal(await page.locator('.document-status').count(),0)
    }
    await page.getByLabel('Cancel upload').click()
    await notice.waitFor({state:'hidden'})
    assert(cancelled)
    status='failed'
    await submit()
    await page.getByText('Unable to process PDF').waitFor()
    status='completed'
    await page.getByText('Retry upload',{exact:true}).click()
    await page.getByText('✓ Document Loaded').waitFor()
    assert.equal(submissions,3)
    console.log('Deferred upload stages, no early ready, cancellation, failure and explicit retry passed')
  } finally { await browser.close() }
})().catch(e=>{console.error(e);process.exitCode=1})

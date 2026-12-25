// Run the actual AudioWorklet on deterministic 16 kHz mono samples.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const source = fs.readFileSync('frontend/intelliground-web/src/VoiceAgent.tsx','utf8').match(/const WORKLET_SOURCE = `([\s\S]*?)`/)[1]
let Processor
vm.runInNewContext(source,{
  AudioWorkletProcessor: class {},
  registerProcessor: (_, value) => Processor = value,
})
const tone = (i,hz) => Math.sin(2*Math.PI*i*hz/16000)
const voiced = i => (.11*tone(i,185)+.08*tone(i,370)+.04*tone(i,740))*(.8+.2*tone(i,6))
function frames(signal,n=40){
  const p=new Processor(), messages=[]
  p.port={postMessage:x=>messages.push(x)}
  for(let i=0;i<512*n;i+=128)
    p.process([[Float32Array.from({length:128},(_,j)=>signal(i+j))]],[[new Float32Array(128)]])
  return messages
}
for(const [name,sig] of Object.entries({
  silence:()=>0,
  fan:i=>.014*tone(i,80)+.005*tone(i,160),
  keyboard:i=>i%512===13?.86:0,
  music:i=>.009*(tone(i,261.6)+tone(i,329.6)+tone(i,392)),
  distant:i=>voiced(i)*.07,
  residualEcho:i=>i>1024?voiced(i-1024)*.09:0,
})){
 const m=frames(sig)
 assert(!m.some(x=>x.speech_confirmed || new Int16Array(x.buffer).some(Boolean)),name)
}
const speech=frames(i=>i<512*3?voiced(i):0)
assert(speech[2].speech_confirmed && new Int16Array(speech[2].buffer).some(Boolean))
const rapid=frames(i=>(i<512*7||i>=512*23&&i<512*30)?voiced(i):0)
assert(rapid[3].speech_confirmed && !rapid[20].speech_confirmed && rapid[26].speech_confirmed)
console.log('Synthetic noise, short acknowledgement and rapid speech passed. First voiced frame at 96 ms, second at 128 ms.')
const sustained=frames(i=>i<512*18?voiced(i):0)
const end=sustained.findIndex((m,i)=>i>=18&&!m.speech_confirmed)
assert.equal(end,19)
console.log('Worklet gate deasserted',32*(end-17),'ms after sustained speech ended')
if(process.argv[2]){
 const data=require('node:child_process').execFileSync('ffmpeg',['-loglevel','quiet','-i',process.argv[2],'-f','f32le','-ac','1','-ar','16000','pipe:1'])
 const pcm=new Float32Array(data.buffer,data.byteOffset,data.length/4)
 const f=frames(i=>pcm[i]||0,Math.ceil(pcm.length/512)+12)
 const speech=f.filter(x=>x.speech_confirmed)
 assert(speech.length>2)
 console.log('Public sample',Math.round(pcm.length/16),'ms, confirmed frames',speech.length,'first at',(1+f.indexOf(speech[0]))*32,'ms')
}

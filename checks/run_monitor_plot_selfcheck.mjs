import assert from 'node:assert/strict'
import {test} from 'node:test'
import {advancePlayback,PLAYBACK_SECONDS,nearestFrame,decodeBasis,component,extent,projection,bestPlane,fmtBound,fmtSpan,degenerateScale} from '../web/run_monitor/plot.js'

test('one eight-second playback convention, independent of simulation time',()=>{
  assert.equal(PLAYBACK_SECONDS,8)
  assert.deepEqual(advancePlayback(0,4000,false),{fraction:.5,playing:true})
  assert.deepEqual(advancePlayback(0,8000,false),{fraction:1,playing:false})
  assert.deepEqual(advancePlayback(.75,4000,true),{fraction:.25,playing:true})
  assert.equal(nearestFrame([0,1,9],.5),1)
  assert.equal(nearestFrame([0,100,900],.5),1)
  assert.equal(nearestFrame([0,1,9],1),2)
})
test('missing data, complex phase and 64-bit basis identity stay honest',()=>{
  assert.equal(component(null,1),null)
  assert.equal(component(0,0,'phase'),null)
  assert.equal(component(0,-2,'phase'),-Math.PI/2)
  assert.deepEqual(extent([null,NaN,-3,-1]),[-3,-1])
  const bits=decodeBasis(String(2n**60n+1n),61)
  assert.equal(bits[0],1);assert.equal(bits.at(-1),1)
  assert.equal(bits.reduce((a,b)=>a+b),2)
})
test('array geometry keeps equal aspect and chooses a noncollapsed plane',()=>{
  const sites=[{pos:[0,0,0]},{pos:[6,0,0]},{pos:[0,6,0]}]
  const p=projection(sites,'xy',600,300).positions
  assert.equal(Math.abs(p[1][0]-p[0][0]),Math.abs(p[2][1]-p[0][1]))
  assert.equal(bestPlane([{pos:[0,0,0]},{pos:[0,3,4]}]),'yz')
  const line=projection(sites.slice(0,2),'xy',600,300).positions
  assert.equal(line[0][1],150);assert.equal(line[1][1],150)
})

test('colour-scale bounds keep the digits the data actually has',()=>{
  // 实测事故：42 原子 Cᵢᵢ 全在 0.25 附近，跨度 1.5e-9，旧 fmt(...,3) 两端都印 0.25
  const lo=0.24999999853712351,hi=0.24999999999970077,span=hi-lo
  assert.notEqual(fmtBound(lo,span),fmtBound(hi,span))
  assert.equal(fmtBound(0.24999999853712351,span),'0.249999999')
  // 常规跨度仍保持短：不为了少数极端情况把整页数字拉长
  assert.equal(fmtBound(0.4,0.5),'0.4')
  assert.equal(fmtBound(12.3456,0.01),'12.3456')
  assert.equal(fmtSpan(1.46e-9),'1.5e-9')
  assert.equal(fmtSpan(0.25),'0.25')
  // 噪声判定：相对 1e-7 以内视为不可分辨
  assert.equal(degenerateScale(lo,hi),true)
  assert.equal(degenerateScale(0.2,0.5),false)
  assert.equal(degenerateScale(0,0),true)
})

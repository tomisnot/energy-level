import assert from 'node:assert/strict'
import {test} from 'node:test'
import {advancePlayback,PLAYBACK_SECONDS,nearestFrame,decodeBasis,component,extent,projection,bestPlane,fmtBound,fmtSpan,degenerateScale,histogram,quantileAt,sortedMagnitudes,quantileCut} from '../web/run_monitor/plot.js'
import {ResultView} from '../web/run_monitor/visualization.js'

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

test('colour window: manual drag narrows, expands past data, and stops at physics',()=>{
  const view=Object.create(ResultView.prototype)
  const ds={id:'n_atom',kind:'sites',values:[0.40,0.60]}
  view.data={datasets:[ds]};view.cache=new Map()
  const win=state=>{view.state={scaleMode:state.mode,manual:state.manual,component:'real'};return view.colorWindow(ds)}
  // 自动：窗口=数据范围（含留白），参考域同宽
  const a=win({mode:'auto'})
  assert.ok(a.win[0]<0.40&&a.win[1]>0.60)
  assert.deepEqual(a.ref,a.data.map((v,i)=>i?Math.max(v,a.win[1]):Math.min(v,a.win[0])))
  // 手动收窄：窗口在数据内部，参考域仍覆盖数据
  const n=win({mode:'manual',manual:[0.45,0.55]})
  assert.deepEqual(n.win,[0.45,0.55])
  assert.ok(n.ref[0]<=0.40&&n.ref[1]>=0.60)
  // 手动外扩：窗口比数据宽 ⇒ 参考域跟着变宽（=条被拉长，手柄贴端）
  const w=win({mode:'manual',manual:[0.1,0.9]})
  assert.deepEqual(w.win,[0.1,0.9])
  assert.deepEqual(w.ref,[0.1,0.9])
  // 物理边界：占据量只能停在 0…1
  const c=win({mode:'manual',manual:[-5,5]})
  assert.deepEqual(c.win,[0,1])
  assert.deepEqual(c.limits,[0,1])
  // 自旋的物理区间是 ±1；未知量不设硬边界
  const spin={id:'observables.sz',kind:'sites',values:[-0.3,0.2]}
  view.state={scaleMode:'manual',manual:[-9,9],component:'real'}
  assert.deepEqual(view.colorWindow(spin).win,[-1,1])
  const free={id:'energy',kind:'curve',values:[1,2]}
  view.state={scaleMode:'manual',manual:[-9,9],component:'real'}
  assert.deepEqual(view.colorWindow(free).win,[-9,9])
})

test('value histogram shows where data lives (and keeps out-of-range mass)',()=>{
  // 双峰 + 中间空档：正是“直接拉过去”的判断依据
  const vals=[...Array(20).fill(0.15),...Array(5).fill(0.5),...Array(20).fill(0.8)]
  const h=histogram(vals,0.1,0.9,8)
  assert.equal(h.total,45)
  assert.equal(h.counts.reduce((a,b)=>a+b,0),45)
  assert.equal(h.counts.slice(2,6).reduce((a,b)=>a+b,0),5)   // 中间只有一个窄峰
  // 超出参考域的样本并到两端，不丢
  const c=histogram([-1,0.5,2],0,1,4)
  assert.equal(c.clipped,2)
  assert.equal(c.counts[0],1)
  assert.equal(c.counts.at(-1),1)
  // 全空数据不炸
  assert.deepEqual(histogram([],0,1,4).counts,[0,0,0,0])
  assert.deepEqual(histogram([null,NaN],0,1,4).counts,[0,0,0,0])
})
test('weak-link threshold is a quantile, not a fraction of max',()=>{
  // 滑块 0..90 表示"去掉多少比例的连线"：p=0 全保留，p=1 只剩最强的一条
  const v=[0.01,0.02,0.03,0.9,1.0]
  const s=sortedMagnitudes(v)
  assert.deepEqual(s,[0.01,0.02,0.03,0.9,1.0])
  assert.equal(quantileAt(s,0),0.01)
  assert.equal(quantileAt(s,0.5),0.03)
  assert.equal(quantileAt(s,1),1.0)
  // 密集低值 + 单个尖峰：按 max*pct 会一刀切掉全部，按分位只切一半
  const dense=[...Array(99).fill(0.01),100]
  const sd=sortedMagnitudes(dense)
  assert.equal(quantileAt(sd,0.5),0.01)
  assert.equal(quantileAt(sd,1),100)
  assert.equal(quantileCut(dense,0.5),0.01)
  // 空输入不炸
  assert.deepEqual(sortedMagnitudes([]),[])
  assert.equal(quantileAt([],0.5),0)
  // NaN/非数值被丢掉，不参与分位
  assert.deepEqual(sortedMagnitudes([1,NaN,2,null]),[1,2])
})
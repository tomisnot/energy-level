export const PLAYBACK_SECONDS=8
export function advancePlayback(fraction,elapsedMs,loop=true){
  const next=Math.max(0,fraction)+Math.max(0,elapsedMs)/(PLAYBACK_SECONDS*1000)
  return {fraction:next>=1?(loop?next%1:1):next,playing:next<1||loop}
}
export const finite = v => typeof v === 'number' && Number.isFinite(v)
export const fmt = (v, digits=3) => !finite(v) ? '—' : (v !== 0 && (Math.abs(v)<.001 || Math.abs(v)>=1e7)) ? v.toExponential(2) : Number(v.toFixed(digits)).toLocaleString('en-US')
export const escape = v => String(v ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
export function extent(values, fallback=[0,1]) {
  let lo=Infinity, hi=-Infinity
  const stack=[values]
  while(stack.length) { const a=stack.pop(); if(Array.isArray(a)) { for(const x of a) stack.push(x) } else if(finite(a)) {lo=Math.min(lo,a); hi=Math.max(hi,a)} }
  return lo===Infinity ? [...fallback] : [lo,hi]
}
export function nearestFrame(xs, fraction) {
  if(!xs?.length) return 0
  const target=xs[0]+Math.max(0,Math.min(1,fraction))*(xs.at(-1)-xs[0])
  let best=0
  for(let i=1;i<xs.length;i++) if(Math.abs(xs[i]-target)<Math.abs(xs[best]-target)) best=i
  return best
}
export function component(real, imag, mode='real') {
  if(!finite(real)) return null
  if(imag===undefined) return real
  if(!finite(imag)) return null
  if(mode==='imaginary') return imag
  if(mode==='magnitude') return Math.hypot(real,imag)
  if(mode==='phase') return Math.hypot(real,imag)<1e-14 ? null : Math.atan2(imag,real)
  return real
}
export function valuesOf(ds,mode='real') {
  const walk=(r,i)=>Array.isArray(r)?r.map((v,k)=>walk(v,i?.[k])):component(r,i,mode)
  return walk(ds.values,ds.imaginary)
}
export function decodeBasis(code,n) { const x=BigInt(code); return Array.from({length:n},(_,i)=>Number((x>>BigInt(n-1-i))&1n)) }
export function projection(sites,plane,w,h,zoom=1) {
  const axes={xy:[0,1],xz:[0,2],yz:[1,2]}[plane]||[0,1]
  const positions=sites.map(s=>s.pos && axes.every(i=>finite(s.pos[i])) ? axes.map(i=>s.pos[i]) : null)
  const valid=positions.filter(Boolean)
  const [xmin,xmax]=extent(valid.map(p=>p[0])), [ymin,ymax]=extent(valid.map(p=>p[1]))
  const dx=xmax-xmin,dy=ymax-ymin,pad=Math.min(58,Math.max(12,Math.min(w,h)*.13))
  const scale=Math.min(dx>0?(w-2*pad)/dx:Infinity,dy>0?(h-2*pad)/dy:Infinity)
  const factor=(Number.isFinite(scale)&&scale>0?scale:1)*zoom
  return {positions:positions.map(p=>p?[w/2+(p[0]-(xmin+xmax)/2)*factor,h/2-(p[1]-(ymin+ymax)/2)*factor]:null),bounds:[xmin,xmax,ymin,ymax],scale:factor,axes}
}
export function bestPlane(sites) {
  const spans=[0,1,2].map(i=>{const e=extent(sites.map(s=>s.pos?.[i]));return e[1]-e[0]})
  return ['xy','xz','yz'].sort((a,b)=>{const score=p=>{const [i,j]={xy:[0,1],xz:[0,2],yz:[1,2]}[p]; return spans[i]*spans[j]+.000001*(spans[i]+spans[j])};return score(b)-score(a)})[0]
}
export function canvasContext(canvas) {
  const {width:w,height:h}=canvas.getBoundingClientRect(); if(w<2||h<2)return null
  const dpr=Math.min(window.devicePixelRatio||1,2)
  const width=Math.round(w*dpr),height=Math.round(h*dpr)
  if(canvas.width!==width||canvas.height!==height) {canvas.width=width;canvas.height=height}
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h)
  ctx.font='12px "Segoe UI", "Microsoft YaHei", sans-serif';ctx.lineCap='round';ctx.lineJoin='round'
  return {ctx,w,h}
}
/**
 * 色标端点：按**跨度**决定小数位，而不是死写 3 位。
 *
 * ⚠ 实测：DMRG 里 42 个原子的 Cᵢᵢ 全在 0.249999998~0.250000000，跨度 1.5e-9。
 * 旧的 `fmt(v,3)` 把两端都印成 `0.25`，看起来像"色标坏了"；其实数值确实不同，
 * 只是被 3 位小数吃掉了。
 */
export function fmtBound(v, span=0) {
  if (!finite(v)) return '—'
  const s = Math.abs(Number(span) || 0)
  const digits = s > 0 ? Math.min(9, Math.max(0, Math.ceil(-Math.log10(s)) + 2)) : 3
  return Number(v.toFixed(digits)).toLocaleString('en-US', {maximumFractionDigits: digits})
}
/** 跨度本身：足够大就普通记数，太小才用指数（`1.5e-9`）。 */
export function fmtSpan(span) {
  if (!finite(span)) return '—'
  const s = Math.abs(Number(span))
  if (s === 0) return '0'
  return s >= 1e-3 ? Number(s.toPrecision(3)).toLocaleString('en-US', {maximumFractionDigits: 6}) : s.toExponential(1)
}
/**
 * 数据跨度是否已经落在**数值噪声**里（相对 1e-7 或绝对 1e-12）。
 *
 * 这种跨度若照常铺满色标，就会把收敛误差放大成明显图案 —— 那是在断言
 * 不存在的物理结构。调用方应改为单色 + 明说"未放大"。
 */
export function degenerateScale(lo, hi) {
  if (!finite(lo) || !finite(hi)) return false
  const span = Math.abs(hi - lo)
  const mag = Math.max(Math.abs(lo), Math.abs(hi), 1e-30)
  return span <= Math.max(1e-12, 1e-7 * mag)
}
/**
 * 值分布直方图：让用户看见**数据到底住在哪一段**，而不是对着一条渐变色盲拉。
 *
 * 这是 Photoshop Levels 输入直方图 / ImageJ B&C 那套做法的核心：
 * 空区间直接拉过去不会有信息损失，密集区间才需要细调。
 * 超出参考域的样本并到最外侧两格（和 Levels 的两端堆积同义），不会被丢掉。
 */
export function histogram(values, lo, hi, bins=48) {
  const n = Math.max(2, Math.floor(bins))
  const counts = new Array(n).fill(0)
  let total = 0, clipped = 0
  const span = hi - lo || 1
  for (const v of values || []) {
    if (!finite(v)) continue
    total++
    if (v < lo || v > hi) { counts[v < lo ? 0 : n - 1]++; clipped++; continue }
    counts[Math.min(n - 1, Math.max(0, Math.floor((v - lo) / span * n)))]++
  }
  return {counts, total, clipped, lo, hi, bins: n}
}
/** 直方图柱：用平方根压高度，否则一个尖峰会把其余全压成一条线。 */
export function drawHistogram(canvas, hist, win, alpha = 0.85) {
  const box = canvasContext(canvas)
  if (!box) return
  const {ctx, w, h} = box
  const {counts, bins, lo, hi} = hist
  const peak = counts.reduce((m, c) => Math.max(m, c), 0) || 1
  const bw = w / bins
  // 底部 5px 直接画**当前窗口**的颜色映射（不是固定渐变条）：
  // 窗口一变，这条就跟着变，读者不会把旧渐变误当成当前色标。
  const strip = 5
  for (let x = 0; x < w; x++) {
    const v = lo + (x + 0.5) / w * (hi - lo)
    ctx.fillStyle = color(v, win[0], win[1])
    ctx.globalAlpha = 1
    ctx.fillRect(x, h - strip, 1, strip)
  }
  // 基线：让“哪些区间空着”有一个明确的视觉底边，而不是悬空的柱子。
  ctx.strokeStyle = '#cbd5e1'
  ctx.lineWidth = 1
  ctx.beginPath(); ctx.moveTo(0, h - strip - 0.5); ctx.lineTo(w, h - strip - 0.5); ctx.stroke()
  const bodyH = h - strip
  for (let i = 0; i < bins; i++) {
    const c = counts[i]
    if (!c) continue
    const centre = lo + (i + 0.5) / bins * (hi - lo)
    const bar = Math.max(1, bodyH * Math.pow(c / peak, 0.5))
    ctx.fillStyle = color(centre, win[0], win[1])
    // 窗口外的样本仍画出来（只是变淡）：用户要能看见“这段其实有数据”，
    // 才不会把有效区间当成空档拖过去。
    ctx.globalAlpha = (centre < win[0] || centre > win[1]) ? alpha * 0.55 : alpha
    ctx.fillRect(i * bw, bodyH - bar, Math.max(1, bw - 0.5), bar)
  }
  ctx.globalAlpha = 1
}
export const palette=['#0f766e','#2563eb','#b45309','#be185d','#7c3aed','#0369a1']
/**
 * 频率 → 颜色（与旧 GUI 动态页同一口径：log 频率映射到 plasma 色标）。
 * 任意波形（freq<=0）用灰；只有单一频率时取色标中段。
 * 输入面板的波形曲线与结果页的场尺共用它 —— 同一束光永远同色。
 */
/** 能级组 → 颜色：输入表格与能级图共用，保证同一组在两处同色。 */
export function groupColors(groups){
  const map={}
  ;[...new Set(groups||[])].forEach((g,i)=>{map[String(g)]=palette[i%palette.length]})
  return map
}
export function freqPalette(freqs){
  const ok=(freqs||[]).map(Number).filter(v=>v>0&&Number.isFinite(v))
  const lo=ok.length?Math.log10(Math.min(...ok)):0
  const hi=ok.length?Math.log10(Math.max(...ok)):0
  const plasma=[[13,8,135],[70,3,159],[114,1,168],[156,23,158],[189,55,134],[216,87,107],[237,121,83],[251,159,58],[254,202,38],[240,249,33]]
  const pick=t=>{const x=Math.max(0,Math.min(1,t))*(plasma.length-1),i=Math.floor(x),j=Math.min(plasma.length-1,i+1),u=x-i
    return `rgb(${plasma[i].map((v,k)=>Math.round(v+(plasma[j][k]-v)*u)).join(',')})`}
  return f=>{
    const v=Number(f)
    if(!(v>0)||!Number.isFinite(v))return '#8a8a8a'
    if(!(hi>lo))return pick(0.55)
    return pick((Math.log10(v)-lo)/(hi-lo))
  }
}

/**
 * 分位数阈值：按"有多少比例的值在它下面"取数，而不是按"最大值的一个比例"。
 *
 * 为什么：值分布常常又密又偏（大量小 |值| + 少数尖峰）。用 max*pct 时，
 * 前一格还在全部、下一格就把 90% 的连线一起藏掉；按分位数则每一格去掉的
 * 数量大致相同，滑块的手感是均匀的。
 *
 * @param {number[]} values 原始值（会取绝对值并排序）
 * @param {number} p 0..1；0 表示保留全部（阈值取最小值）
 */
/**
 * 分位数阈值：按"有多少比例的值在它下面"取数，而不是按"最大值的一个比例"。
 *
 * 为什么：值分布常常又密又偏（大量小 |值| + 少数尖峰）。用 max*pct 时，
 * 前一格还在全部、下一格就把 90% 的连线一起藏掉；按分位数则每一格去掉的
 * 数量大致相同，滑块的手感是均匀的。
 *
 * 分两步是为了缓存：``sortedMagnitudes`` 只在数据/分量变化时排一次序，
 * ``quantileAt`` 每次拖动滑块只做一次下标访问。
 */
export function sortedMagnitudes(values) {
  const mags = []
  for (const v of values || []) {
    // null/undefined/'' 是"缺失"，不是 0：不参与分位（否则阈值会被假零拉低）
    if (v === null || v === undefined || v === '') continue
    const m = Math.abs(Number(v))
    if (finite(m)) mags.push(m)
  }
  mags.sort((a, b) => a - b)
  return mags
}

/** 在已排序的 |值| 数组上取 p 分位（p=0 返回最小值 ⇒ 不隐藏任何东西）。 */
export function quantileAt(sorted, p) {
  if (!sorted || !sorted.length) return 0
  const q = Math.max(0, Math.min(1, Number(p) || 0))
  return sorted[Math.floor(q * (sorted.length - 1))]
}

/** 一步到位版（小数据/一次性用）。 */
export function quantileCut(values, p) {
  return quantileAt(sortedMagnitudes(values), p)
}
export function color(value,lo,hi,phase=false,signed=false) {
  if(!finite(value))return '#94a3b8'
  if(phase) return `hsl(${(value+Math.PI)/(2*Math.PI)*360} 70% 40%)`
  const u=Math.max(0,Math.min(1,(value-lo)/(hi-lo||1)))
  const mix=(a,b,t)=>`rgb(${a.map((v,i)=>Math.round(v+(b[i]-v)*t)).join(',')})`
  if(signed) return u<.5?mix([220,38,38],[226,232,240],u*2):mix([226,232,240],[15,118,110],(u-.5)*2)
  return u<.65?mix([148,163,184],[13,148,136],u/.65):mix([13,148,136],[180,83,9],(u-.65)/.35)
}
export function drawLines(canvas, curves, options={}) {
  const box=canvasContext(canvas);if(!box)return
  const {ctx,w,h}=box
  if(!curves.some(c=>(c.y||[]).some(finite))){ctx.textAlign='center';ctx.fillStyle='#64748b';ctx.fillText('没有返回此观测量的含时序列',w/2,h/2);return}
  const all=curves.flatMap(c=>(c.y||[]).flatMap((y,i)=>finite(y)?[y-(c.error?.[i]||0),y+(c.error?.[i]||0)]:[]))
  let [lo,hi]=extent(all); if(options.yRange)[lo,hi]=options.yRange
  if(options.histogram)lo=0
  const rawLo=lo, rawHi=hi
  if(lo===hi){const d=Math.max(.05,Math.abs(lo)*.1);lo-=d;hi+=d}else{const d=(hi-lo)*.08;lo-=d;hi+=d}
  if(options.histogram)lo=0
  if(rawLo>=0&&lo<0&&lo>-(hi-lo)*0.25)lo=0
  const niceStep=span=>{const raw=(span||1)/4,p=10**Math.floor(Math.log10(raw)),e=raw/p
    return (e>=7.5?10:e>=3.5?5:e>=1.5?2:1)*p}
  if(rawLo>=-1e-9&&rawHi<=1.0001&&(rawLo<=0.05||rawHi>=0.95)){lo=0;hi=1}
  const step=niceStep(hi-lo)||1
  lo=Math.floor(lo/step)*step; hi=Math.ceil(hi/step)*step
  // 刻度数字：按实际步长决定小数位；大数用 M 后缀，避免左侧被长数字挤爆。
  const decimalsFor=s=>{const a=Math.abs(Number(s)||0);if(!(a>0))return 0
    let p=1,d=0
    while(d<6&&a*p<1){p*=10;d++}
    while(d<6&&Math.abs(a*p-Math.round(a*p))>1e-8){p*=10;d++}
    return d}
  const tickText=(v,s,si=true)=>{
    if(!finite(v))return ''
    const a=Math.abs(v),sa=Math.abs(Number(s)||0)
    if(si&&a>=1e6&&sa>=1e5){const d=decimalsFor(sa/1e6);return (v/1e6).toFixed(d)+'M'}
    const d=decimalsFor(sa)
    return Number(v.toFixed(d)).toLocaleString('en-US',{maximumFractionDigits:d})
  }
  const [xlo,xhi]=extent(curves.flatMap(c=>c.x||[]))
  const xspan=xhi-xlo
  const xstep=niceStep(xspan)||1
  let xt0=Math.max(xlo,Math.ceil(xlo/xstep)*xstep), xt1=Math.min(xhi,Math.floor(xhi/xstep)*xstep)
  if(!(xt1>xt0)){xt0=xlo;xt1=xhi}
  // 轴标题和刻度预算：左侧宽度按最大 y 标签实测，右侧给标题留一行。
  const yLabel=options.yLabel||''
  ctx.font='11px "Segoe UI", sans-serif'
  const yTicks=[];for(let v=lo;v<=hi+step*1e-9;v+=step)yTicks.push(v)
  const widest=yTicks.reduce((m,v)=>Math.max(m,ctx.measureText(tickText(v,step,true)).width),0)
  const left=Math.max(options.compact?48:58,Math.ceil(widest)+16+(yLabel?13:0))
  const right=18, top=options.compact?22:50, bottom=options.compact?40:58
  const x=v=>xhi===xlo?(left+w-right)/2:left+(w-left-right)*(v-xlo)/(xhi-xlo), y=v=>h-bottom-(h-top-bottom)*(v-lo)/(hi-lo||1)
  ctx.textAlign='right';ctx.fillStyle='#475569';ctx.font='11px "Segoe UI", sans-serif'
  yTicks.forEach(v=>{const yy=y(v);ctx.strokeStyle='#e2e8f0';ctx.lineWidth=1
    ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(w-right,yy);ctx.stroke()
    ctx.fillText(tickText(v,step,true),left-8,yy+4)})
  ctx.textAlign='center';ctx.font='10.5px "Segoe UI", sans-serif';ctx.fillStyle='#94a3b8'
  for(let v=xt0;v<=xt1+xstep*1e-9;v+=xstep){ctx.fillText(tickText(v,xstep,false),x(v),h-bottom+14)}
  // x 轴标题压在最底部；y 轴标题旋转后贴在左侧外缘，不进绘图区。
  if(options.xLabel){ctx.textAlign='right';ctx.font='9.5px "Segoe UI", sans-serif';ctx.fillStyle='#64748b';ctx.fillText(options.xLabel,w-right,h-6)}
  if(yLabel){ctx.save();ctx.translate(12,(top+h-bottom)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.textBaseline='middle';ctx.font='9.5px "Segoe UI", sans-serif';ctx.fillStyle='#64748b';ctx.fillText(yLabel,0,0);ctx.restore()}
  ctx.textBaseline='alphabetic';ctx.font='12px sans-serif'
  curves.forEach((curve,k)=>{const stroke=curve.color||palette[k%palette.length];ctx.strokeStyle=stroke;ctx.lineWidth=1.7
    if(curve.error){let segment=[];const fill=()=>{if(!segment.length)return;ctx.beginPath();segment.forEach((i,j)=>{const xx=x(curve.x[i]),yy=y(curve.y[i]+curve.error[i]);j?ctx.lineTo(xx,yy):ctx.moveTo(xx,yy)});[...segment].reverse().forEach(i=>ctx.lineTo(x(curve.x[i]),y(curve.y[i]-curve.error[i])));ctx.closePath();ctx.fillStyle=stroke+'25';ctx.fill();segment=[]};curve.y.forEach((v,i)=>{if(finite(v)&&finite(curve.error[i]))segment.push(i);else fill()});fill()}
    ctx.beginPath();let open=false
    curve.y.forEach((v,i)=>{if(!finite(v)||!finite(curve.x[i])){open=false;return}const xx=x(curve.x[i]),yy=y(v);if(options.spectrum){ctx.moveTo(xx-7,yy);ctx.lineTo(xx+7,yy)}else if(options.histogram){ctx.fillStyle=stroke;ctx.fillRect(xx-4,yy,8,Math.max(1,y(0)-yy))}else{open?ctx.lineTo(xx,yy):ctx.moveTo(xx,yy);open=true}});ctx.stroke()
    if(!options.spectrum&&!options.histogram&&curve.y.filter(finite).length===1){const i=curve.y.findIndex(finite);ctx.beginPath();ctx.arc(x(curve.x[i]),y(curve.y[i]),3,0,Math.PI*2);ctx.fillStyle=stroke;ctx.fill()}
  })
  if(finite(options.cursor)){ctx.setLineDash([3,4]);ctx.strokeStyle='#334155';ctx.beginPath();ctx.moveTo(x(options.cursor),top);ctx.lineTo(x(options.cursor),h-bottom);ctx.stroke();ctx.setLineDash([])}
  if(!curves.length){ctx.textAlign='center';ctx.fillStyle='#64748b';ctx.fillText('没有可用的曲线数据',w/2,h/2)}
}

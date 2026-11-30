import {ResultView} from './visualization.js'
import {escape,fmt,finite,canvasContext,projection,bestPlane,drawLines,palette,quantileCut,freqPalette,groupColors} from './plot.js'
const $=s=>document.querySelector(s)
const statusNames={running:'计算中',completed:'已完成',failed:'运行失败',cancelled:'已取消'}
const results=new Map(),inflight=new Map(),saved=new Map(),inputState=new Map()
let records=[],selected=null,filter='all',page='runs',widget=null,signature='',lastWheel=0,connected=false,renderToken=0,renderedId=null
const drilled=new Set()   // 用户从组卡片里点开过的成员：不再显示组卡片
const bodyName=r=>r.nbody==='many'?(r.equilibrium?'多体平衡态':'多体演化'):r.two_body||r.nbody==='pair'?'两体演化':'单体演化'
const filtered=()=>records.filter(r=>(filter==='all'||filter==='attention'?filter==='all'||['failed','cancelled'].includes(r.status):r.status===filter)&&`${r.id} ${r.reason||''} ${r.run.method||''} ${r.run.want||''} ${((r.run.setup||{}).intent||{}).label||''}`.toLowerCase().includes($('#search').value.trim().toLowerCase()))
function dispose(){if(widget){saved.set(renderedId,{...widget.state,playing:false});widget.destroy();widget=null}}
function setConnection(text,mode){$('#connection').textContent=text;$('#connection').className='connection '+mode}
function pair(label,value,wide=false){return `<div${wide?' class="wide"':''}><dt>${escape(label)}</dt><dd>${escape(value??'—')}</dd></div>`}
function chipRow(label,chips){return chips.length?`<div class="wide"><dt>${escape(label)}</dt><dd class="chips">${chips.join('')}</dd></div>`:''}
function fraction(v){if(!finite(Number(v)))return String(v);const x=Number(v);return Number.isInteger(x)?String(x):`${Math.round(x*2)}/2`}
function level(s){if(!Array.isArray(s))return String(s);return `${s[0]}${['S','P','D','F','G','H'][s[1]]||(' l='+s[1])} ${fraction(s[2])} · m=${fraction(s[3])}`}
function levels(run){
  const grouped=new Map(),seen=new Set()
  if(run.nbody==='many'){
    for(const atom of run.atoms||[])for(const role of ['g','r']){const q=atom[role];if(!q)continue;const key=JSON.stringify(q);if(seen.has(key))continue;seen.add(key);const group=Array.isArray(q)?`${q[0]} / l=${q[1]} / j=${fraction(q[2])}`:'局部能级';if(!grouped.has(group))grouped.set(group,[]);grouped.get(group).push(`${role} · ${level(q)}`)}
  }else for(const s of run.states||[]){const group=s.group_label||(finite(s.n)?`${s.n} / l=${s.l} / j=${fraction(s.j)}`:'具体能级');if(!grouped.has(group))grouped.set(group,[]);grouped.get(group).push(s.label||s.qstr||'未命名态')}
  const total=[...grouped.values()].reduce((sum,values)=>sum+values.length,0)
  // 组色与能级图共用同一套（同一组在两处同色）
  const gcolor=groupColors([...grouped.keys()])
  const dot=n=>`<i class="gdot" style="background:${gcolor[n]||'#94a3b8'}"></i>`
  // 每组只有一条时不折叠：折叠头在“一个能级一组”时纯属噪声
  if([...grouped.values()].every(v=>v.length===1)){
    return [...grouped].map(([name,values])=>`<div class="level-flat"><span class="level-tag">${dot(name)}${escape(name)}</span><span>${escape(values[0])}</span></div>`).join('')
  }
  return [...grouped].map(([name,values])=>`<details data-group="${escape(name)}"${total<16?' open':''}><summary>${dot(name)}${escape(name)} · ${values.length}</summary><div class="level-rows">${values.map(s=>`<span>${escape(s)}</span>`).join('')}</div></details>`).join('')||'<div class="small-note">没有返回局部能级身份</div>'
}
function initial(run){const value=run.psi0??run.config?.['manybody.psi0'];if(value==null)return run.nbody==='many'?'|g…g⟩':'未指定';if(typeof value==='object')return value.kind?`${value.kind}${value.backend?' / '+value.backend:''}`:JSON.stringify(value).slice(0,100);return String(value)}
// ---- 装配：`manybody.build` 是构造器**真正用掉的入参**；回执由 calib 现算 ----
const buildOf=run=>(run&&run.build)||{}
const SOURCE_LABEL={arc:'ARC 标定',file:'文件'}
function chip(text,cls=''){return `<span class="chip ${cls}">${escape(String(text))}</span>`}
function qchip(label,value,state){return `<span class="q ${state||''}">${escape(label)} ${escape(String(value))}</span>`}
const GENERIC_REASON=new Set(['AI 运行','command run','CLI 运行','MCP 运行'])
function runTitle(r){const label=((r.run.label)||'').trim();const reason=(r.reason||'').trim()
  if(label)return label
  if(reason&&!GENERIC_REASON.has(reason))return reason
  const run=r.run||{}
  return run.method?`${bodyName(run)} · ${run.method}`:(run.want||'准备配置')}
function captionMarkup(run,record){
  const label=((run.label)||'').trim(),reason=((record&&record.reason)||'').trim()
  const b=buildOf(run),source=SOURCE_LABEL[b.source]||null
  const titleText=label||((reason&&!GENERIC_REASON.has(reason))?reason:null)
  if(!titleText&&!source)return ''
  const title=titleText?`<div class="title">${escape(titleText)}</div>`:''
  return `<div class="caption">${title}${source?`<div class="chips">${chip(source,'accent')}${b.file?chip(b.file):''}</div>`:''}</div>`
}
function buildMarkup(run){
  const b=buildOf(run),r=run.build_receipt||{},a=b.arc||{},parts=[]
  if(a.B_gauss!=null)parts.push(qchip('B',fmt(a.B_gauss,3)+' G'))
  if(a.r_cut_um!=null)parts.push(qchip('r_cut',fmt(a.r_cut_um,3)+' µm'))
  if(a.n_window!=null)parts.push(qchip('窗口',a.n_window))
  if(r.tail_norm_bound!=null){const t=Number(r.tail_norm_bound);parts.push(qchip('尾界',fmt(t,2),t<1e-6?'ok':t<1e-4?'warn':'bad'))}
  if(r.n_dropped!=null)parts.push(qchip('丢对',r.n_dropped,r.n_dropped?'warn':'ok'))
  if(r.n_guarded!=null)parts.push(qchip('剔除',r.n_guarded,r.n_guarded?'warn':'ok'))
  if(!parts.length&&!b.source)return{row:'',details:''}
  const rows=[]
  if(b.source)rows.push(['来源',SOURCE_LABEL[b.source]||b.source])
  if(b.file)rows.push(['文件',String(b.file)])
  if(Array.isArray(b.atoms)&&b.atoms.length){const one=b.atoms[0];rows.push(['能级',`${level(one.g)} → ${level(one.r)}（×${b.atoms.length}）`])}
  const wins=[a.n_window!=null?`窗口 ${a.n_window}`:'',a.second_order!=null?`二阶${a.second_order?'开':'关'}`:'',a.guard_mhz!=null?`guard ${fmt(a.guard_mhz,3)} MHz`:'',a.periods_um?`周期 ${escape(JSON.stringify(a.periods_um))}`:''].filter(Boolean)
  if(wins.length)rows.push(['标定',wins.join(' · ')])
  if(run.notes)rows.push(['备注',String(run.notes)])
  if(r.fingerprint)rows.push(['回执',`${r.fingerprint} · ${r.n_atoms??'—'} 原子 · ${r.n_pairs??'—'} 对 · Σ|J| ${fmt(r.sum_abs_J,3)}`])
  const grid=rows.map(([k,v])=>`<div>${escape(k)}</div><div>${escape(v)}</div>`).join('')
  return{row:`<div><dt>装配</dt><dd class="chips">${parts.join('')}</dd></div>`,
         details:`<details class="setup-block"><summary>装配（入参与回执）</summary><div class="grid">${grid}</div></details>`}
}
function inputMarkup(run,record){
  const cfg=run.config||{},many=run.nbody==='many',drives=run.drives_preview||[]
  const cs=run.calib_summary||{}
  // 模型槽：**每种运行**都有一句摘要 + 同一套指纹算法（多体 = calib，单/两体 = 能级/几何/波数）
  const ms=run.model_summary||{}
  const model=many?('calib · '+(cs.n_atoms??run.atoms?.length??'—')+' 原子 · '+(cs.n_pairs??'—')+' 对'+(cs.fingerprint?' · 指纹 '+escape(cs.fingerprint):''))
    :(ms.fingerprint?((ms.kind==='pair'?'两体':'单体')+' · '+(ms.n_levels??'—')+' 能级'+(ms.geometry?' · R '+fmt(ms.geometry.R_um,3)+' µm · θ '+fmt(ms.geometry.theta_deg,2)+'°':'')+' · '+(ms.n_waves??0)+' 波 · 指纹 '+escape(ms.fingerprint)):null)
  // 能级表只对单体/两体有意义：多体的第一等对象是原子阵列与构型，能级表在那里是噪声
  const levelBlock=many?'':`<h3>具体能级 · 可按能级组折叠</h3>${levels(run)}`
  const build=buildMarkup(run)
  const hBlock=many?`<h3>哈密顿量</h3><div class="model-formula"><code>载入中…</code></div>`:''
  const geo=`${many?`<h3>原子几何 · 系数视图</h3><div class="geo-tools"><label>原子 <select class="atom-quantity" disabled><option value="delta">δ</option><option value="omega">Ω</option><option value="initial">初态 ⟨σᶻ⟩</option><option value="none">不显示</option></select></label><label>耦合 <select class="pair-quantity" disabled><option value="J">J</option><option value="V">V</option><option value="none">不显示</option></select></label><label>隐藏弱关联<input class="pair-threshold" type="range" min="0" max="90" step="5" value="0" aria-label="隐藏弱关联（按 |系数| 阈值）"></label></div><canvas class="input-geometry" role="img" aria-label="原子几何与系数"></canvas><div class="geo-legend"></div>`:''}<div class="geo-readout"></div>`
  const steps=stepCount(run)
  const timeline=[]
  if(finite(run.t_max))timeline.push(chip(`t ${fmt(run.t_max)} ns`))
  if(finite(run.npts))timeline.push(chip(`${run.npts} 采样`))
  if(steps)timeline.push(chip(`${steps} 内部步`))
  const algorithm=run.algorithm
  const headRow=chipRow('体系 / 方法 / 请求',[chip(bodyName(run),'accent'),chip(run.method||'准备中'),chip(run.want_label||run.want||'含时演化')])
  // 时长/采样点已经在「时间轴」一行里了，算法卡不再重复
  const seenTimeline=new Set(['时长','采样点','引擎'])
  const algorithmRow=algorithm?chipRow('引擎',[(algorithm.label||algorithm.name)].concat((algorithm.params||[]).filter(p=>!seenTimeline.has(p.label)).map(p=>`${p.label} ${p.value}${p.unit?' '+p.unit:''}`)).map((t,i)=>chip(t,i===0?'accent':''))):''
  return `${captionMarkup(run,record)}<div class="section-label">输入 / RUNSPEC</div><dl class="params">${headRow}${pair('模型',model||'—',true)}${build.row}${pair(many?'有效维度':'能级数',many?`${run.dim??'—'}`:run.states?.length)}${chipRow('时间轴',timeline)}${algorithmRow}${run.field?pair('磁场 B',fmt(run.field.B_gauss)+' G'):''}${run.psi0_label&&(!many||run.psi0_role==='warm_start')?pair(run.psi0_role==='warm_start'?'初态（仅初始猜测）':'初态',run.psi0_label,true):''}${run.plan_summary?.kind&&run.plan_summary.kind!=='none'?pair('约束',run.plan_summary.kind+' · '+run.plan_summary.mode,true):''}${!many&&run.drive?.kind==='segments'?pair('分段驱动',`${run.drive.n_segments} 段 · t0 ${run.drive.segments.map(s=>fmt(s.t0)).join(' / ')}${run.drive.interp==='midpoint'?' · 中点':''}`,true):''}${run.observables?.pauli_count?pair('Pauli 串',`${run.observables.pauli_count} 条`):''}</dl>${hBlock}${geo}${many?'':levelBlock}${run.equilibrium?'':`<h3>${many?'驱动 Ω / δ':'波形光强包络'}</h3>${drives.length?'<canvas class="drive-mini" role="img" aria-label="真实输入波形"></canvas><div class="small-note">'+escape(drives.slice(0,3).map(d=>d.label).join(' · '))+(drives.length>3?' …':'')+'</div>':'<div class="small-note">'+escape(run.drive_preview_note||'静态驱动 / 无光场波形')+'</div>'}`}${build.details}<h3>耗散与配置提醒</h3><div class="small-note">${escape((run.warnings||[]).join('；')||((run.decays||run.decays_A||[]).length+' 条显式衰减通道'))}</div><details class="input-detail"><summary>输入详情（RunSpec 节选）</summary><div class="small-note">下面是这次运行真正落地的 RunSpec 中可读的几块；完整数值在运行存档里。</div><div class="detail-block"><b>模型摘要 · calib_summary</b><span>原子数/对数/指纹；只由 calib 现算，不含通道</span><pre class="small-note">${escape(JSON.stringify(cs,null,2))}</pre></div>${!many&&ms.fingerprint?'<div class="detail-block"><b>模型摘要 · model_summary</b><span>与多体 calib_summary 同一套算法：能级/场/驱动/几何 → 指纹；只认数，不认来源</span><pre class="small-note">'+escape(JSON.stringify(ms,null,2))+'</pre></div>':''}<div class="detail-block"><b>装配入参 · manybody.build</b><span>构造器真正用掉的那份入参（文件/ARC → calib）</span><pre class="small-note">${escape(JSON.stringify(run.build||null,null,2))}</pre></div><div class="detail-block"><b>装配回执 · build_receipt</b><span>由 calib 现算的核对用事实：指纹、Σ|J|、丢弃对数、guard 剔除数、尾界；运行路径不使用</span><pre class="small-note">${escape(JSON.stringify(run.build_receipt||null,null,2))}</pre></div><div class="detail-block"><b>引擎参数 · engine_kwargs</b><span>后端实际收到的选项（求解器/容差/预算等）</span><pre class="small-note">${escape(JSON.stringify(run.engine_kwargs||{},null,2))}</pre></div></details>`
}
// ---- 哈密顿量可视化：单原子项（节点）+ 两原子项（边）同时画，各自独立选择 ----
let currentModel=null,atomMode='delta',pairMode='J',geoRun=null
let geoZoom=1,geoPanX=0,geoPanY=0,geoDragging=false,geoDragStart=null,geoMoved=false,geoThreshold=0,geoCut=0
const POS_LO=[148,163,184],POS_HI=[15,118,110],NEG_LO=[148,163,184],NEG_HI=[194,65,12]
function rampColor(v,vmax){
  // 比例就是 |v|/vmax，没有 epsilon 兜底：vmax=0 表示"所有值都是 0"，
  // 这时每一档都落在 0 位（同色），是数据的性质，不是需要修补的边界。
  const t=vmax>0?Math.min(1,Math.abs(Number(v)||0)/vmax):0
  const lo=v>=0?POS_LO:NEG_LO,hi=v>=0?POS_HI:NEG_HI
  const c=lo.map((x,i)=>Math.round(x+(hi[i]-x)*t))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}
/**
 * 由**输入**推算内部计算步数：Σ ceil(区间长 / max_step_ns)，区间按段边界切。
 * 与引擎 time_steps() 同一口径（含段边界切分）；ED 没有步长旋钮 ⇒ 返回 null。
 */
function stepCount(run){
  const ek=(run&&run.engine_kwargs)||{}
  const raw=ek.max_step_ns!==undefined&&ek.max_step_ns!==null
    ?ek.max_step_ns:((run&&run.config)||{})['manybody.max_step_ns']
  const step=Number(raw),tmax=Number(run&&run.t_max)
  if(!(step>0)||!(tmax>0))return null
  const cuts=((run.drive&&run.drive.segments)||[])
    .map(s=>Number(s.t0)).filter(v=>Number.isFinite(v)&&v>0&&v<tmax).sort((a,b)=>a-b)
  const bounds=[0,...cuts,tmax]
  let n=0
  for(let i=1;i<bounds.length;i++){
    const span=bounds[i]-bounds[i-1]
    if(span>0)n+=Math.ceil(span/step-1e-9)
  }
  return n>0?n:null
}
function paintGeometry(run){
  geoRun=run||{}
  const c=$('.input-geometry');if(!c)return
  const b=canvasContext(c);if(!b)return
  const sites=(run&&run.atoms)||[],{ctx,w,h}=b
  if(!sites.length)return
  const p=projection(sites,bestPlane(sites),w,h,1)
  const cx=w/2,cy=h/2
  p.positions=p.positions.map(pt=>pt?[(pt[0]-cx)*geoZoom+cx+geoPanX,(pt[1]-cy)*geoZoom+cy+geoPanY]:null)
  const model=currentModel
  const showPair=!!model&&pairMode!=='none',showAtom=!!model&&atomMode!=='none'
  let pairMax=0
  if(showPair&&(model.pairs||[]).length){
    const key=pairMode==='J'?2:3
    const vals=model.pairs.map(pr=>Math.abs(Number(pr[key])||0))
    pairMax=Math.max(...vals)
    geoCut=quantileCut(vals,geoThreshold/100)
    // 输入里有多少对就画多少对（calib.pairs 已经是经过 cutoff 过滤的输入；
    // 被丢的对不在里面，所以也不会出现在图上）。不按值排序取前 N：
    // 数值全相等时"前 90 条"是任意的，会让图看起来"有的有有的没有"。
    for(let k=0;k<model.pairs.length;k++){
      const pr=model.pairs[k],a=p.positions[pr[0]],bb=p.positions[pr[1]]
      if(!a||!bb)continue
      const v=Number(pr[key])||0
      // 与结果画布同一套：按**分位数**隐藏（每格去掉的数量大致相同）。
      if(Math.abs(v)<geoCut)continue
      const t=pairMax>0?Math.min(1,Math.abs(v)/pairMax):0
      ctx.strokeStyle=rampColor(v,pairMax)
      ctx.lineWidth=0.4+3.4*t
      ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(bb[0],bb[1]);ctx.stroke()
    }
  }
  const siteVals=showAtom?(atomMode==='initial'?model.initial_sz:atomMode==='delta'?model.delta:model.omega):null
  const vmax=siteVals?(atomMode==='initial'?1:Math.max(...siteVals.map(v=>Math.abs(Number(v)||0)))):0
  p.positions.forEach((point,i)=>{if(!point)return
    let fill='#0f766e'
    if(siteVals){const v=Number(siteVals[i])||0
      fill=v===0?'#cbd5e1':rampColor(v,vmax)}
    ctx.fillStyle=fill;ctx.beginPath();ctx.arc(point[0],point[1],showPair?3.4:4.6,0,Math.PI*2);ctx.fill()
    if(siteVals&&sites.length<=36){ctx.fillStyle='#334155';ctx.font='9px sans-serif';ctx.textAlign='center';ctx.fillText(fmt(siteVals[i],2),point[0],point[1]-7)}
    else if(sites.length<=24){ctx.fillStyle='#475569';ctx.font='10px sans-serif';ctx.textAlign='center';ctx.fillText(String(sites[i].site_id??i),point[0],point[1]+15)}
  })
  const lg=$('.geo-legend')
  if(lg){
    const bits=[]
    if(siteVals&&atomMode==='initial')bits.push(`<span><i style="background:${rampColor(1,1)}"></i>+1 · |g⟩</span><span><i style="background:${rampColor(-1,1)}"></i>−1 · |r⟩</span><span>节点颜色 ∝ ⟨σᶻ⟩；0=混合/纠缠</span>`)
    else if(siteVals)bits.push(`<span><i style="background:${rampColor(vmax,vmax)}"></i>原子 ${atomMode==='delta'?'δ':'Ω'} 正</span><span><i style="background:${rampColor(-vmax,vmax)}"></i>负</span><span>节点亮度/颜色 ∝ |值| · max ${fmt(vmax,3)} MHz</span>`)
    else if(model)bits.push(`<span>原子项：未显示（上方选 δ/Ω）</span>`)
    if(showPair)bits.push(`<span><i style="background:${rampColor(pairMax,pairMax)}"></i>${pairMode}&gt;0</span><span><i style="background:${rampColor(-pairMax,pairMax)}"></i>${pairMode}&lt;0</span><span>线宽与亮度 ∝ |${pairMode}|</span>`)
    else if(model)bits.push(`<span>耦合项：未显示（上方选 J/V）</span>`)
    lg.innerHTML=bits.length?bits.join(''):`<span>节点 = 原子编号；模型载入后可按系数着色</span>`
  }
  c.style.cursor='crosshair'
  c.title='滚轮以鼠标为中心缩放 · 拖动平移 · 双击复位'
  c.onwheel=e=>{e.preventDefault();e.stopPropagation()
    const rect=c.getBoundingClientRect(),mx=e.clientX-rect.left,my=e.clientY-rect.top
    const factor=Math.exp(-Number(e.deltaY||0)*.0015),z2=Math.max(.35,Math.min(8,geoZoom*factor))
    const mxC=rect.width/2,myC=rect.height/2
    geoPanX=(mx-mxC)-(mx-mxC-geoPanX)*(z2/geoZoom)
    geoPanY=(my-myC)-(my-myC-geoPanY)*(z2/geoZoom)
    geoZoom=z2;paintGeometry(geoRun)}
  c.ondblclick=()=>{geoZoom=1;geoPanX=0;geoPanY=0;paintGeometry(geoRun)}
  c.onmousedown=e=>{if(e.button!==0)return;e.preventDefault();geoDragging=true;geoMoved=false;geoDragStart=[e.clientX,e.clientY,geoPanX,geoPanY];c.style.cursor='grabbing'}
  c.onmousemove=e=>{
    if(geoDragging){const dx=e.clientX-geoDragStart[0],dy=e.clientY-geoDragStart[1]
      if(Math.abs(dx)+Math.abs(dy)>2)geoMoved=true
      geoPanX=geoDragStart[2]+dx;geoPanY=geoDragStart[3]+dy;paintGeometry(geoRun);return}
    const rect=c.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top
    let best=-1,bestD=64
    p.positions.forEach((point,i)=>{if(!point)return;const d=(point[0]-x)**2+(point[1]-y)**2;if(d<bestD){bestD=d;best=i}})
    const out=$('.geo-readout');if(!out)return
    if(best<0){out.textContent='';return}
    const s=sites[best]||{},dv=model&&model.delta?Number(model.delta[best])||0:null,ov=model&&model.omega?Number(model.omega[best])||0:null,
      iv=model&&model.initial_sz?Number(model.initial_sz[best]):null
    out.textContent=`#${s.site_id??best} · (${fmt(s.pos?.[0],3)}, ${fmt(s.pos?.[1],3)}) µm`+
      (dv!==null?` · δ ${fmt(dv,3)}`:'')+(ov?` · Ω ${fmt(ov,3)}`:'')+(iv!==null?` · ⟨σᶻ⟩ ${fmt(iv,3)}`:'')}
  c.onmouseup=()=>{if(!geoDragging)return;geoDragging=false;c.style.cursor='crosshair';setTimeout(()=>{geoMoved=false},0)}
  c.onmouseleave=()=>{const out=$('.geo-readout');if(out)out.textContent=''}
}
function paintModel(model,running){
  const box=$('.model-formula');if(!box)return
  currentModel=model||null
  const atomSel=$('.atom-quantity'),pairSel=$('.pair-quantity')
  for(const sel of [atomSel,pairSel])if(sel)sel.disabled=!model
  const initialOpt=atomSel?.querySelector('option[value="initial"]')
  if(initialOpt)initialOpt.disabled=!model?.initial_sz
  if(atomMode==='initial'&&!model?.initial_sz)atomMode='delta'
  if(!model){
    box.innerHTML=running?'<code>模型载入中…</code>':'<code>本次结果未携带模型数据</code>'
    paintGeometry(geoRun);return
  }
  if(atomSel)atomSel.value=atomMode
  if(pairSel)pairSel.value=pairMode
  const J=model.pairs.map(p=>p[2]),V=model.pairs.map(p=>p[3])
  const jm=Math.max(...J.map(v=>Math.abs(v)||0),0),vm=Math.max(...V.map(v=>Math.abs(v)||0),0)
  const sum=J.reduce((s,x)=>s+Math.abs(x),0)
  const om=model.omega||[],omMax=Math.max(...om,0)
  const chans=[]
  if(vm>0)chans.push('Σ V_{ij} nᵢnⱼ')
  if(jm>0)chans.push('Σ J_{ij} σ⁺ᵢσ⁻ⱼ + h.c.')
  if(omMax>0)chans.push('Σ (Ωᵢ/2) σˣᵢ')
  box.innerHTML=`<code>H = Σ δᵢnᵢ${chans.length?' + '+chans.join(' + '):''}</code>`+
    `<span>δ_max ${fmt(Math.max(...model.delta.map(Math.abs)),3)} · J_max ${fmt(jm,3)} · Σ|J| ${fmt(sum,4)} MHz`+
    `${vm>0?` · V_max ${fmt(vm,3)}`:''}${omMax>0?` · Ω_max ${fmt(omMax,3)}`:''}</span>`
  paintGeometry(geoRun)
}
function paintInput(run){
  geoRun=run
  paintGeometry(run)
  const atomSel=$('.atom-quantity'),pairSel=$('.pair-quantity')
  if(atomSel)atomSel.onchange=()=>{atomMode=atomSel.value;paintGeometry(geoRun)}
  if(pairSel)pairSel.onchange=()=>{pairMode=pairSel.value;paintGeometry(geoRun)}
  const thr=$('.pair-threshold')
  if(thr){thr.value=String(geoThreshold);thr.oninput=()=>{geoThreshold=Number(thr.value)||0;paintGeometry(geoRun)}}
  // 输入曲线按**频率**上色，与结果页场尺同一套色（同一束光两处同色）
  const wave=$('.drive-mini')
  if(wave){
    const traces=(run.drives_preview||[]).slice(0,3)
    const colorOf=freqPalette(traces.map(d=>d.freq_mhz))
    // 有频率就按频率上色（与结果页场尺同色）；旧卡片没带 freq 时退回按序号，
    // 至少不会把几束光画成同一色。
    drawLines(wave,traces.map((d,i)=>({x:d.x,y:d.values,label:d.label,
      color:Number(d.freq_mhz)>0?colorOf(d.freq_mhz):palette[i%palette.length]})),{compact:true,xLabel:'ns'})
  }
}
// ---- 编排组：一组参数扫描的成员卡片折叠成一张组卡片 -------------------------
const groupOf=r=>(r&&r.group&&r.group.id&&Array.isArray(r.group.points))?r.group:null
const groupAnchor=g=>(g.points||[]).map(p=>p.run_id).find(Boolean)||null
const statusCn={completed:'完成', failed:'失败', cancelled:'取消', running:'计算中',
                 queued:'排队中'}   // queued 必须单列：取消后"还没开始"与"正在跑"不能混
function groupBadge(g){const c=g.counts||{};const parts=[]
  if(c.done)parts.push(`${c.done} 完成`);if(c.running)parts.push(`${c.running} 计算中`)
  if(c.queued)parts.push(`${c.queued} 排队`);if(c.failed)parts.push(`${c.failed} 放弃`)
  const st=g.state&&g.state!=='running'?`（${g.state==='done'?'已结束':g.state==='cancelled'?'已取消':'有失败'}）`:''
  return (parts.join(' · ')||'—')+st}
function groupPlot(canvas,g){
  if(!canvas)return
  const box=canvasContext(canvas);if(!box)return
  const {ctx,w,h}=box, pts=(g.points||[]).slice().sort((a,b)=>(Number(a.x)||0)-(Number(b.x)||0))
  const xs=pts.map(p=>Number(p.x)).filter(Number.isFinite), ys=pts.map(p=>Number(p.y)).filter(Number.isFinite)
  const padL=54,padR=16,padT=16,padB=34
  const xlo=xs.length?Math.min(...xs):0, xhi=xs.length?Math.max(...xs):1
  const ylo=ys.length?Math.min(...ys):0, yhi=ys.length?Math.max(...ys):1
  const X=v=>padL+(xhi===xlo?(w-padL-padR)/2:(w-padL-padR)*(v-xlo)/(xhi-xlo))
  const Y=v=>h-padB-(h-padT-padB)*(yhi===ylo?0.5:(v-ylo)/(yhi-ylo))
  ctx.fillStyle='#475569';ctx.font='11px "Segoe UI", sans-serif';ctx.textAlign='right'
  for(let k=0;k<=3;k++){const v=ylo+(yhi-ylo)*k/3,yy=Y(v)
    ctx.strokeStyle='#e2e8f0';ctx.beginPath();ctx.moveTo(padL,yy);ctx.lineTo(w-padR,yy);ctx.stroke()
    ctx.fillText(fmt(v,3),padL-6,yy+4)}
  ctx.textAlign='center'
  for(let k=0;k<=3;k++){const v=xlo+(xhi-xlo)*k/3;ctx.fillText(fmt(v,3),X(v),h-padB+16)}
  ctx.fillStyle='#64748b';ctx.textAlign='center'
  ctx.fillText(String((g.axis||{}).name||''),padL+(w-padL-padR)/2,h-6)
  ctx.strokeStyle='#0f766e';ctx.lineWidth=1.8;ctx.beginPath();let open=false
  pts.forEach(p=>{const x=Number(p.x),y=Number(p.y)
    if(!Number.isFinite(x)||!Number.isFinite(y)){open=false;return}
    const px=X(x),py=Y(y);open?ctx.lineTo(px,py):ctx.moveTo(px,py);open=true})
  ctx.stroke()
  pts.forEach(p=>{const x=Number(p.x),y=Number(p.y)
    if(!Number.isFinite(x))return
    const px=X(x)
    if(!Number.isFinite(y)){ctx.strokeStyle='#dc2626';ctx.lineWidth=1.6;ctx.beginPath()
      ctx.moveTo(px-4,h-padB-4);ctx.lineTo(px+4,h-padB+4);ctx.moveTo(px+4,h-padB-4);ctx.lineTo(px-4,h-padB+4);ctx.stroke();return}
    ctx.fillStyle='#0f766e';ctx.beginPath();ctx.arc(px,Y(y),3.2,0,Math.PI*2);ctx.fill()})
}
function renderGroup(g){
  const pts=(g.points||[]).slice().sort((a,b)=>(Number(a.x)||0)-(Number(b.x)||0))
  const rows=pts.map(p=>{const st=String(p.status||'running')
    const y=Number.isFinite(Number(p.y))?fmt(Number(p.y),5):'—'
    return `<tr class="grp-row" data-run="${escape(p.run_id||'')}">
      <td>${escape(p.label||'')}</td><td>${escape(Number.isFinite(Number(p.x))?String(p.x):'—')}</td>
      <td>${escape(y)}</td>
      <td><span class="dot ${escape(st)}"></span>${escape(statusCn[st]||st)}</td>
      <td class="why">${escape(p.error||'')}</td></tr>`}).join('')
  const axis=(g.axis||{}), metric=(g.metric||{})
  return `<article class="run-card group-card"><header class="card-head">
    <span class="id">${escape(g.id)}</span><span>${escape(g.label||'参数扫描')}</span>
    <span class="reason">${escape(groupBadge(g))}</span>
    <span class="status completed">编排组 · ${(g.points||[]).length} 点</span></header>
    <div class="card-content group-content">
      <div class="group-plot-wrap"><canvas class="group-plot" role="img" aria-label="扫描曲线"></canvas></div>
      <div class="group-side">
        <div class="section-label">扫描</div>
        <div class="group-meta"><b>${escape(axis.name||'参数')}</b>${axis.unit?` / ${escape(axis.unit)}`:''}
          · <b>${escape(metric.label||'指标')}</b></div>
        ${g.note?`<div class="small-note">${escape(g.note)}</div>`:''}
        <div class="section-label" style="margin-top:10px">成员卡片</div>
        <table class="group-table"><thead><tr><th>点</th><th>x</th><th>y</th><th>状态</th><th>原因</th></tr></thead>
        <tbody>${rows}</tbody></table>
        <div class="small-note">点一行 → 打开该点的完整卡片</div>
      </div></div></article>`
}
function payloadHint(record){
  // 结果载荷预算：以前 54 MB 静默进 zip，回传 117 s 卡上完全看不出来
  const r=(record&&record.result)||{}
  const bytes=Number(r.result_bytes)
  if(!(bytes>0))return ''
  const mb=(bytes/1048576).toFixed(1)
  const big=Array.isArray(r.result_largest)?r.result_largest:[]
  const cls=bytes>1048576?'warn':'ok'
  const detail=big.length?big.map(([n,b])=>`${escape(n)} ${(Number(b)/1048576).toFixed(1)} MB`).join(' · '):''
  return `<div class="card-payload ${cls}">结果 ${mb} MB${detail?'（最大：'+detail+'）':''}</div>`
}

function saveInput(){const panel=$('.input-panel');if(panel&&renderedId)inputState.set(renderedId,{scroll:panel.scrollTop,groups:new Map([...panel.querySelectorAll('[data-group]')].map(d=>[d.dataset.group,d.open]))})}
function restoreInput(){const panel=$('.input-panel'),old=inputState.get(selected);if(!panel||!old)return;panel.scrollTop=old.scroll;panel.querySelectorAll('[data-group]').forEach(d=>{if(old.groups.has(d.dataset.group))d.open=old.groups.get(d.dataset.group)})}
function updateNavigation(list){
  $('#run-count').textContent=records.length
  const i=list.findIndex(r=>r.id===selected);$('#position').textContent=`${Math.max(0,i+1)} / ${list.length}`;$('#prev').disabled=i<=0;$('#next').disabled=i<0||i>=list.length-1
  $('#history').innerHTML=list.map(r=>`<button data-id="${escape(r.id)}" class="${r.id===selected?'active':''}"><span class="dot ${r.status}"></span>${escape(runTitle(r))}<small>${escape(r.createdAt)} · ${escape(statusNames[r.status]||r.status)}</small></button>`).join('')
  $('#history').querySelectorAll('[data-id]').forEach(b=>b.onclick=()=>choose(b.dataset.id))
}
function choose(id){saveInput();dispose();selected=id;signature='';render()}
function move(delta){const list=filtered(),i=list.findIndex(r=>r.id===selected);if(list.length)choose(list[Math.max(0,Math.min(list.length-1,i+delta))].id)}
function detailKey(record){return [record.id,record.status,record.input_version,record.result_version].join('/')}
async function detail(record){
  const key=detailKey(record)
  if(results.has(key))return results.get(key)
  if(!inflight.has(key))inflight.set(key,(async()=>{const response=await fetch(`/api/runs/${encodeURIComponent(record.id)}/result`,{cache:'no-store'});if(!response.ok)throw Error('结果数据读取失败：HTTP '+response.status);const result=await response.json();if(result.visualization)results.set(key,result);return result})().finally(()=>inflight.delete(key)))
  return inflight.get(key)
}
const previewHints={
  pending:'预览尚未发布', no_result:'本次运行没有可绘制结果',
  unavailable:'这张卡没有保存绘图预览', not_retained:'绘图预览未保留',
  projection_failed:'绘图映射失败', write_failed:'绘图数据未能保存', read_failed:'绘图数据无法读取'
}
function pending(record){return `<div class="pending"><strong>${record.status==='running'?'计算中':escape(statusNames[record.status]||record.status)}</strong><p class="stage-text">${escape(record.error||record.stage||'正在组装输入')}</p>${record.status==='running'?`<div class="progress-track"><i style="width:${Math.max(0,Math.min(100,record.progress||0))}%"></i></div><p class="progress-text">${fmt(record.progress||0,1)}% · ${escape(record.elapsed||'—')}</p>`:''}</div>`}
async function render(){
  if(page==='config')return
  const list=filtered();if(!list.some(r=>r.id===selected)){dispose();selected=list[0]?.id||null;signature=''}updateNavigation(list)
  const record=list.find(r=>r.id===selected)
  if(!record){dispose();signature='';$('#card-host').innerHTML=`<div class="empty"><b>${connected?'等待 AI 发起运行':'等待连接 EL'}</b><p>${connected?'每次运行都会在这里生成卡片。':'请从 EL 的 AI 模式打开本页。服务不可用时不会展示示例计算结果。'}</p></div>`;return}
  // 编排组：默认显示折叠的组卡片；点开某个成员才显示它的完整卡片
  const grp=groupOf(record)
  if(grp&&!drilled.has(record.id)){
    const gkey=`group|${grp.id}|${JSON.stringify(grp.counts||{})}|${(grp.points||[]).length}`
    if(signature===gkey)return
    saveInput();dispose();signature=gkey;renderedId=record.id
    $('#card-host').innerHTML=renderGroup(grp)
    groupPlot($('.group-plot'),grp)
    $('#card-host').querySelectorAll('.grp-row').forEach(tr=>{tr.onclick=()=>{const rid=tr.dataset.run;if(!rid)return;drilled.add(rid);choose(rid)}})
    return
  }
  const key=`${record.id}|${record.status}|${record.result_version}|${record.input_version}`
  if(signature===key){const progress=$('.progress-track i');if(progress)progress.style.width=Math.max(0,Math.min(100,record.progress||0))+'%';if($('.progress-text'))$('.progress-text').textContent=fmt(record.progress||0,1)+'% · '+(record.elapsed||'—');if($('.stage-text')&&record.status==='running')$('.stage-text').textContent=record.stage;return}
  saveInput();dispose();signature=key;renderedId=record.id;const token=++renderToken
  currentModel=null;atomMode='delta';pairMode='J';geoThreshold=0;geoZoom=1;geoPanX=0;geoPanY=0
  $('#card-host').innerHTML=`<article class="run-card"><header class="card-head">${grp?`<button class="back-group" type="button">← 组卡片</button>`:''}<span class="id">${escape(record.id)}</span><span>${escape(record.createdAt)}</span><span class="reason">${escape(GENERIC_REASON.has((record.reason||"").trim())?bodyName(record.run):(record.reason||bodyName(record.run)))}</span>${record.operation_id?`<a class="facts" href="/api/operations/${encodeURIComponent(record.operation_id)}" target="_blank" rel="noopener" title="该次操作的执行事实与结果引用">操作事实</a>`:''}<span class="status ${escape(record.status)}">${escape(statusNames[record.status]||record.status)} · ${escape(record.elapsed||'—')}</span></header>${record.stage?`<div class="card-stage">${escape(record.stage)}</div>`:''}${payloadHint(record)}<div class="card-content"><aside class="input-panel">${inputMarkup(record.run,record)}</aside><section class="result-panel"><div class="result-header"><span class="section-label">输出 / ENGINE RESULT</span><span class="source">${escape(record.run.method||'')} · 真实运行</span></div>${record.error?`<div class="error">${escape(record.error)}</div>`:''}<div class="result-mount">${pending(record)}</div></section></div></article>`
  const backBtn=$('.back-group')
  if(backBtn)backBtn.onclick=()=>{drilled.delete(record.id);signature='';choose(record.id)}
  restoreInput();requestAnimationFrame(()=>{if(token!==renderToken)return;paintInput(record.run);if(!currentModel)paintModel(null,record.status==='running')})
  if(!record.input_version&&!record.result_version&&record.status!=='completed')return
  const mount=$('.result-mount')
  try{
    const result=await detail(record)
    if(token!==renderToken||selected!==record.id||page!=='runs')return
    paintModel(result.model||null,record.status==='running')
    if(result.visualization){
      $('.source').textContent=(result.visualization.backend||record.run.method||'')+' · 真实运行'
      widget=new ResultView(mount,result.visualization,{...result.summary,run_id:record.id})
      if(saved.has(record.id)){Object.assign(widget.state,saved.get(record.id));widget.controls();widget.paint()}
    }else if(record.status==='completed'||record.result_version){
      const preview=result.preview||{}
      const title=previewHints[preview.status]||previewHints.unavailable
      mount.innerHTML=`<div class="pending"><strong>${escape(title)}</strong>${preview.message?`<p>${escape(preview.message)}</p>`:''}${result.artifact_available?`<a href="/api/runs/${encodeURIComponent(record.id)}/artifact">下载完整结果 ↓</a>`:''}</div>`
    }
  }catch(error){
    if(token===renderToken&&record.status!=='running')mount.innerHTML=`<div class="error">${escape(error.message)}。重新选择此卡片可重试。</div>`
  }
}
async function poll(){
  try{const response=await fetch('/api/runs',{cache:'no-store',signal:AbortSignal.timeout(8000)});if(!response.ok)throw Error('HTTP '+response.status);const payload=await response.json();if(!payload.ok||!Array.isArray(payload.runs))throw Error('无效的监控数据')
    const wasLatest=!selected||selected===records[0]?.id,newest=payload.runs[0]?.id
    records=payload.runs.filter(r=>r&&r.id&&r.run);connected=true;setConnection('● 运行服务已连接','online');$('#sync').textContent='同步于 '+new Date().toLocaleTimeString('zh-CN')
    if(wasLatest&&newest&&newest!==selected){saveInput();dispose();selected=newest;signature=''}
    const keys=new Set(records.map(detailKey));for(const key of results.keys())if(!keys.has(key))results.delete(key)
    render()
  }catch(error){setConnection('● 连接中断 · 自动重试','offline');$('#sync').textContent=records.length?'连接中断，保留最近一次真实结果':'等待 EL 运行服务';if(!records.length){connected=false;render()}}
  finally{setTimeout(poll,1200)}
}
$('#search').oninput=()=>{signature='';render()}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===b));signature='';render()})
$('#prev').onclick=()=>move(-1);$('#next').onclick=()=>move(1)
document.addEventListener('keydown',e=>{if(e.target.closest('input,select,textarea')||page!=='runs')return;if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();move(e.key==='ArrowDown'?1:-1)}})
$('#stage').addEventListener('wheel',e=>{if(page!=='runs'||e.target.closest('.input-panel,input,select,.basis-picker,.technical'))return;if(Math.abs(e.deltaY)<28)return;e.preventDefault();if(performance.now()-lastWheel<500)return;lastWheel=performance.now();move(e.deltaY>0?1:-1)},{passive:false})
document.querySelectorAll('[data-page]').forEach(b=>b.onclick=async()=>{page=b.dataset.page;document.querySelectorAll('[data-page]').forEach(x=>x.classList.toggle('active',x===b));saveInput();dispose();signature='';++renderToken;if(page==='runs')return render();$('#card-host').innerHTML='<div class="config-page"><div class="section-label">当前配置 / 只读</div><pre>载入中…</pre></div>';try{const response=await fetch('/api/config');const payload=await response.json();if(page==='config')$('.config-page pre').textContent=JSON.stringify(payload.config,null,2)}catch{if(page==='config')$('.config-page pre').textContent='无法连接配置服务'}})
window.addEventListener('resize',()=>{const r=records.find(r=>r.id===selected);if(r)paintInput(r.run)})

window.addEventListener('mouseup',()=>{if(!geoDragging)return;geoDragging=false;const c=document.querySelector('.input-geometry');if(c)c.style.cursor='crosshair';setTimeout(()=>{geoMoved=false},0)})
render();poll()

import {advancePlayback,PLAYBACK_SECONDS,finite,fmt,fmtBound,fmtSpan,degenerateScale,histogram,drawHistogram,quantileAt,sortedMagnitudes,escape,extent,nearestFrame,valuesOf,decodeBasis,projection,bestPlane,canvasContext,color,palette,drawLines,freqPalette,groupColors} from './plot.js'

const axisUnit={time:'ns',beta:'1/MHz',energy:'MHz',tau:''}
// 轴单位优先用**数据声明**（dataset.axis_unit），常量表只作兜底
const unitOf=ds=>ds?.axis_unit??axisUnit[ds?.axis]??''
const spatial=new Set(['sites','links','loops','spins','partition'])
// 外态图用的连续色标（viridis 锚点，sRGB 线性插值）
const MAP_ANCHORS=[[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]]
function mapColor(t){const x=Math.max(0,Math.min(1,t))*(MAP_ANCHORS.length-1),i=Math.floor(x),j=Math.min(MAP_ANCHORS.length-1,i+1),u=x-i
  return MAP_ANCHORS[i].map((v,k)=>Math.round(v+(MAP_ANCHORS[j][k]-v)*u))}
const option=(id,label,selected)=>`<option value="${escape(id)}"${selected===id?' selected':''}>${escape(label)}</option>`

export class ResultView {
  constructor(root,data,summary={}) {
    this.root=root;this.data=data;this.datasets=data.datasets||[];this.summary=summary
    this.state={mode:this.datasets.some(d=>d.kind==='map')?'map':this.datasets.some(d=>d.kind==='levels')?'levels':this.datasets.some(d=>spatial.has(d.kind))?'array':this.datasets.some(d=>d.kind==='basis')?'basis':'curves',
      selected:0,edge:0,basis:0,plane:bestPlane(data.sites||[]),component:'real',fraction:1,
      levelFrom:null,levelTo:null,
      zoom:1,panX:0,panY:0,
      playing:false,loop:true,threshold:0,reference:'all',
      // 色标三种口径：auto=数据实际范围；semantic=物理语义范围（占据 0–1、自旋 ±1）；
      // manual=用户在色标条上拖出来的区间。**只有一处真相**，不再另存 autoScale。
      scaleMode:'auto',manual:null}
    this.cache=new Map();this.closed=false;this.last=0;this.points=[]
    this.build()
    if(this.current()?.axis==='time' && this.state.mode==='array') {this.state.fraction=0;this.state.playing=true}
    // 能级图：只要存在含时布居就开始播放，颜色随帧变化
    if(this.state.mode==='levels' && this.datasets.some(d=>d.id==='pops'&&d.axis)) {this.state.fraction=0;this.state.playing=true}
    this.resize=new ResizeObserver(()=>this.paint());this.resize.observe(this.root)
    this.animate=this.animate.bind(this);this.raf=requestAnimationFrame(this.animate)
  }
  destroy(){this.closed=true;cancelAnimationFrame(this.raf);this.resize?.disconnect();window.removeEventListener('mousemove',this._dragMove);window.removeEventListener('mouseup',this._dragEnd)}
  candidates(){
    return this.datasets.filter(d=>this.state.mode==='map'?d.kind==='map':this.state.mode==='levels'?d.kind==='levels':this.state.mode==='array'?spatial.has(d.kind):this.state.mode==='basis'?d.kind==='basis':this.state.mode==='spectrum'?d.kind==='spectrum':this.state.mode==='histogram'?d.kind==='histogram':['curve','sites','links','loops'].includes(d.kind)&&d.axis)
  }
  current(){const list=this.candidates();return list.find(d=>d.id===this.state.dataset)||list[0]}
  values(ds){const key=ds.id+'|'+(ds.complex?this.state.component:'real');if(!this.cache.has(key))this.cache.set(key,valuesOf(ds,ds.complex?this.state.component:'real'));return this.cache.get(key)}
  frame(ds){return ds?.axis?nearestFrame(ds.x,this.state.fraction):0}
  row(ds){if(!ds)return [];const v=this.values(ds);return ds.axis?v[this.frame(ds)]:v}
  /** 物理量本身的取值范围（能拖到哪为止）；未知量返回 null（不设硬边界）。 */
  hardLimits(ds){
    if(!ds)return null
    if((ds.complex&&this.state.component==='phase')||ds.id==='observables.phase')return [-Math.PI,Math.PI]
    if(['pops_atom','n_atom','occupations','corr.diagonal','basis','partition'].includes(ds.kind==='basis'?'basis':ds.id)||ds.kind==='partition')return [0,1]
    if(['observables.sx','observables.sy','observables.sz'].includes(ds.id)||ds.kind==='spins')return [-1,1]
    if(['pops','basis_probabilities'].includes(ds.id))return [0,1]
    return null
  }
  /** 数据本身的取值范围（只算一次；拖色标不改变它）。 */
  dataExtent(ds){
    const key='extent|'+ds.id+'|'+(ds.complex?this.state.component:'real')
    if(!this.cache.has(key))this.cache.set(key,extent(this.values(ds)))
    return this.cache.get(key)
  }
  /**
   * 色标当前口径：**窗口**（决定颜色映射）+ **参考域**（决定两个手柄画在哪）。
   *
   * 参考域 = 数据范围 ∪ 窗口。所以：
   * - 窗口比数据窄 ⇒ 手柄在条内，颜色只覆盖这段；
   * - 窗口比数据宽 ⇒ 手柄贴到条端、条本身被拉长（这就是“往条外拖=扩大范围”）；
   * - 窗口触到物理边界（hardLimits）后就不再变宽。
   */
  colorWindow(ds){
    const limits=this.hardLimits(ds)
    const data=this.dataExtent(ds)
    const mode=this.state.scaleMode||'auto'
    const auto=this.scaleFor(this.values(ds),null)      // 自动口径（含 6% 留白）
    let win
    if(mode==='manual'&&Array.isArray(this.state.manual)&&this.state.manual[1]>this.state.manual[0]){
      win=[Number(this.state.manual[0]),Number(this.state.manual[1])]
    }else if(mode==='semantic'&&limits){
      win=[...limits]
    }else{
      win=auto.slice()
    }
    if(limits){
      win=[Math.max(limits[0],Math.min(limits[1],win[0])),
           Math.max(limits[0],Math.min(limits[1],win[1]))]
      if(!(win[1]>win[0]))win=[limits[0],limits[1]]
    }
    const dLo=Number.isFinite(data[0])?data[0]:win[0],dHi=Number.isFinite(data[1])?data[1]:win[1]
    let refLo=Math.min(dLo,win[0]),refHi=Math.max(dHi,win[1])
    if(!(refHi>refLo)){const c=(refLo+refHi)/2||0,m=Math.abs(c)*0.01||0.5;refLo=c-m;refHi=c+m}
    return {win,data:[dLo,dHi],auto,limits,ref:[refLo,refHi],mode}
  }
  /** 自动口径（含负值对称与 6% 留白）；手动/语义不走这里。 */
  scaleFor(values,semantic=null){
    if((this.state.scaleMode||'auto')==='semantic'&&semantic)return semantic
    const e=extent(values)
    const key=`scale|auto|${semantic?semantic.join(','):'-'}|${e[0]}|${e[1]}`
    if(this.cache.has(key))return this.cache.get(key)
    let lo=Number.isFinite(e[0])?e[0]:0,hi=Number.isFinite(e[1])?e[1]:1
    if(!(hi>lo)){const c=(hi+lo)/2||0,m=Math.abs(c)*0.01||0.5;lo=c-m;hi=c+m}
    const pad=(hi-lo)*0.06
    lo-=pad;hi+=pad
    if(lo<0){const m=Math.max(-lo,hi);lo=-m;hi=m}
    const out=[lo,hi]
    this.cache.set(key,out)
    return out
  }
  limits(ds){ return this.colorWindow(ds).win }
  build(){
    const basisTab=this.data.basis==='level'?'能级布居':this.data.basis==='site'?'原子占据':'量子构型'
    const modes=[['map','外态'],['levels','能级与驱动'],['array','原子阵列'],['curves','曲线'],['basis',basisTab],['spectrum','能谱'],['histogram','统计']].filter(([mode])=>{
      return this.datasets.some(d=>mode==='map'?d.kind==='map':mode==='levels'?d.kind==='levels':mode==='array'?spatial.has(d.kind):mode==='basis'?d.kind==='basis':mode==='spectrum'?d.kind==='spectrum':mode==='histogram'?d.kind==='histogram':['curve','sites','links','loops'].includes(d.kind)&&d.axis)
    })
    if(!modes.length){
      this.root.innerHTML=`<div class="metrics">${(this.data.scalars||[]).map(s=>`<span class="metric">${escape(s.label)}<b>${fmt(s.value,5)}</b><small>${s.unit==='1'?'':escape(s.unit)}</small></span>`).join('')}</div><div class="pending"><strong>没有可绘制的观测数组</strong><p>此结果仅有标量或原生态。完整张量保留在运行存档。</p>${this.data.artifact_available?`<a href="/api/runs/${encodeURIComponent(this.summary.run_id)}/artifact">完整结果 ↓</a>`:''}</div><details class="technical"><summary>计算诊断与数据说明</summary><pre>${escape(JSON.stringify({notes:this.data.notes,state:this.data.state,diagnostics:this.data.diagnostics},null,2))}</pre></details>`
      return
    }
    if(!modes.some(([id])=>id===this.state.mode))this.state.mode=modes[0][0]
    this.root.innerHTML=`<div class="metrics">${(this.data.scalars||[]).slice(0,8).map(s=>`<span class="metric">${escape(s.label)}<b>${fmt(s.value,5)}</b><small>${s.unit==='1'?'':escape(s.unit)}</small></span>`).join('')}</div><div class="view-tabs">${modes.map(([id,label])=>`<button data-mode="${id}" class="${id===this.state.mode?'active':''}">${label}</button>`).join('')}<button class="export" title="下载当前运行的绘图数据">绘图数据 ↓</button>${this.data.artifact_available?`<a class="artifact-link" href="/api/runs/${encodeURIComponent(this.summary.run_id)}/artifact">完整结果 ↓</a>`:""}</div><div class="visual-controls"></div><div class="plot-stage"><canvas class="main-canvas" role="img" aria-label="运行结果可视化，点击原子查看数值和曲线"></canvas><div class="plot-label"></div><div class="node-readout"></div></div><div class="basis-picker hidden"></div><div class="playback"><button class="play" aria-label="播放或暂停动画">▶</button><input class="scrub" type="range" min="0" max="1000" value="1000" aria-label="选择实际采样时刻"><span class="coordinate"></span><span class="duration">8 秒 / 轮</span><label><input class="loop" type="checkbox" checked>循环</label></div><div class="trace-box"><canvas class="trace-canvas" role="img" aria-label="选中原子或观测量的真实数值曲线"></canvas><span class="trace-title"></span><span class="trace-legend"></span></div><div class="result-note"></div><details class="technical"><summary>计算诊断与数据说明</summary><pre></pre></details>`
    this.canvas=this.root.querySelector('.main-canvas');this.trace=this.root.querySelector('.trace-canvas')
    this.canvas.title='滚轮缩放 · 双击复位'
    const wheelZoom=e=>{
      if(!['array','basis'].includes(this.state.mode))return
      e.preventDefault();e.stopImmediatePropagation()
      const r=this.canvas.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top
      const old=this.state.zoom||1,z2=Math.max(.35,Math.min(8,old*Math.exp(-Number(e.deltaY||0)*.0015)))
      const cx=r.width/2,cy=Math.max(35,r.height-88)/2+34
      this.state.panX=(mx-cx)-(mx-cx-(this.state.panX||0))*(z2/old)
      this.state.panY=(my-cy)-(my-cy-(this.state.panY||0))*(z2/old)
      this.state.zoom=z2;this.paint()
    }
    this.canvas.onwheel=wheelZoom
    // 图例/标签覆盖在 canvas 上：整个 .plot-stage 都优先缩放，不能被卡片翻页截走。
    const stage=this.root.querySelector('.plot-stage');if(stage)stage.onwheel=wheelZoom
    this.canvas.ondblclick=e=>{
      if(this.state.mode==='levels'){
        const ax=this._lv&&this._lv.levelAxis
        if(ax){
          const b=this.canvas.getBoundingClientRect()
          if(Math.abs(e.clientX-b.left-ax.x)<26){this.state.levelFrom=null;this.state.levelTo=null;this.paint();return}
        }
        return
      }
      if(!['array','basis'].includes(this.state.mode))return
      this.state.zoom=1;this.state.panX=0;this.state.panY=0;this.paint()
    }
    this.dragging=false;this.dragMoved=false;this.dragStart=null;this.suppressClick=false
    this.canvas.onmousedown=e=>{
      if(this.state.mode==='levels'&&e.button===0){
        const axisHit=this.levelAxisHit(e)
        if(axisHit){e.preventDefault();this.levelAxisDrag=axisHit;this.canvas.style.cursor='ns-resize';return}
        const hit=this.rulerHit(e)
        if(hit){e.preventDefault();this.rulerDrag=Object.assign({last:null},hit);this.canvas.style.cursor=hit.part==='end'?'ew-resize':'grabbing';return}
      }
      if(!['array','basis'].includes(this.state.mode)||e.button!==0)return
      e.preventDefault();this.dragging=true;this.dragMoved=false;this.dragStart=[e.clientX,e.clientY,this.state.panX||0,this.state.panY||0];this.canvas.style.cursor='grabbing'}
    this.canvas.onmousemove=e=>{
      if(this.state.mode!=='levels'||this.levelAxisDrag||this.rulerDrag)return
      this.canvas.style.cursor=this.levelAxisHit(e)?'ns-resize':''
    }
    this._dragMove=e=>{
      if(this.levelAxisDrag){this.dragLevelAxis(e);return}
      if(this.rulerDrag){this.dragRuler(e);return}
      if(!this.dragging)return;const dx=e.clientX-this.dragStart[0],dy=e.clientY-this.dragStart[1]
      if(Math.abs(dx)+Math.abs(dy)>2)this.dragMoved=true
      this.state.panX=this.dragStart[2]+dx;this.state.panY=this.dragStart[3]+dy;this.paint()}
    this._dragEnd=()=>{
      if(this.levelAxisDrag){this.levelAxisDrag=null;this.canvas.style.cursor='';return}
      if(this.rulerDrag){this.rulerDrag=null;this.canvas.style.cursor='';return}
      if(!this.dragging)return;this.dragging=false;this.canvas.style.cursor='';this.suppressClick=this.dragMoved
      setTimeout(()=>{this.dragMoved=false;this.suppressClick=false},0)}
    window.addEventListener('mousemove',this._dragMove);window.addEventListener('mouseup',this._dragEnd)
    this._wireColorbar()
    this.root.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{this.state.mode=b.dataset.mode;this.state.dataset=null;this.state.fraction=1;this.state.playing=false;this.state.zoom=1;this.state.panX=0;this.state.panY=0;this.controls();this.paint()})
    this.root.querySelector('.play').onclick=()=>{if(!this.state.playing&&this.state.fraction>=1)this.state.fraction=0;this.state.playing=!this.state.playing;this.last=0;this.paint()}
    this.root.querySelector('.scrub').oninput=e=>{this.state.fraction=Number(e.target.value)/1000;this.state.playing=false;this.paint()}
    this.root.querySelector('.loop').onchange=e=>this.state.loop=e.target.checked
    this.root.querySelector('.export').onclick=()=>{const blob=new Blob([JSON.stringify({summary:this.summary,visualization:this.data},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`EL-${this.summary.run_id||'result'}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
    this.canvas.onclick=e=>{if(this.suppressClick){this.suppressClick=false;return}if(!['array','basis'].includes(this.state.mode))return;const r=this.canvas.getBoundingClientRect();const x=e.clientX-r.left,y=e.clientY-r.top;let best=-1,dist=Infinity;this.points.forEach((p,i)=>{if(!p)return;const d=Math.hypot(p[0]-x,p[1]-y);if(d<dist){best=i;dist=d}});if(best>=0&&dist<22){this.state.selected=best;this.state.edgePicked=false;this.paint();return}
      let chosen=null,edgeDistance=Infinity
      for(const edge of this.visibleEdges||[]){const [a,b]=edge.points,dx=b[0]-a[0],dy=b[1]-a[1],u=Math.max(0,Math.min(1,((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy||1))),d=Math.hypot(x-a[0]-u*dx,y-a[1]-u*dy);if(d<edgeDistance){edgeDistance=d;chosen=edge}}
      if(chosen&&edgeDistance<8){this.state.edge=chosen.index;this.state.edgePicked=true;this.paint()}}
    const detail={approximation:this.data.approximation,notes:this.data.notes,state:this.data.state,diagnostics:this.data.diagnostics,artifact_id:this.data.artifact_id}
    this.root.querySelector('.technical pre').textContent=JSON.stringify(detail,null,2)
    this.controls();this.paint()
  }
  /**
   * 色标条：两个手柄 + 两个数字框（Office / Photoshop Levels 那套）。
   *
   * 交互约定（成熟设计里都在用）：
   * - 拖手柄向内 ⇒ 收窄显示区间（颜色对比变强）；
   * - 继续拖到条**外** ⇒ 区间向外扩，条按新区间重新标度；到物理边界就停；
   * - 数字框可直接键入区间（Excel 条件格式的 Min/Max 就是这么做的）；
   * - 双击色标条回到自动范围；方向键微调（Shift 加速）。
   *
   * ⚠ 不引入 noUiSlider 之类依赖：这里只需要“两个手柄”，且**扩展语义**
   * （拖出条外）多数现成组件不支持（它们把值夹在 min/max 内）。
   */
  _wireColorbar(){
    // 色标住在控制行里（不再压在图框上）；DOM 只建一次，controls() 重建时把
    // 同一个节点 append 回去，手柄的拖动监听因此不会丢。
    const box=document.createElement('div')
    box.className='cbar'
    box.innerHTML=`<div class="cb-track"><canvas class="cb-hist" aria-hidden="true"></canvas><span class="cb-clip cb-clip-lo" hidden></span><span class="cb-clip cb-clip-hi" hidden></span><span class="cb-out cb-out-lo" hidden>◀</span><span class="cb-out cb-out-hi" hidden>▶</span><button class="cb-h cb-h-lo" type="button" role="slider" aria-label="色标下限"></button><button class="cb-h cb-h-hi" type="button" role="slider" aria-label="色标上限"></button><input class="cb-tag cb-tag-lo" type="number" step="any" aria-label="色标下限数值"><input class="cb-tag cb-tag-hi" type="number" step="any" aria-label="色标上限数值"></div>`
    const track=box.querySelector('.cb-track')
    this._cb={box,track,hist:box.querySelector('.cb-hist'),
      clipLo:box.querySelector('.cb-clip-lo'),clipHi:box.querySelector('.cb-clip-hi'),
      lo:box.querySelector('.cb-h-lo'),hi:box.querySelector('.cb-h-hi'),
      tlo:box.querySelector('.cb-tag-lo'),thi:box.querySelector('.cb-tag-hi'),
      outLo:box.querySelector('.cb-out-lo'),outHi:box.querySelector('.cb-out-hi')}
    const {lo,hi,tlo,thi}=this._cb
    const apply=(which,value)=>{
      const ref=this._dragRef||this._cbRef;if(!ref)return
      let v=Number(value);if(!Number.isFinite(v))return
      const lim=this._cbLimits
      if(lim)v=Math.max(lim[0],Math.min(lim[1],v))
      const w=this._cbWin||[]
      let a=w[0],b=w[1]
      if(which==='lo')a=Math.min(v,b);else b=Math.max(v,a)
      if(!(b>a))return
      this.state.scaleMode='manual';this.state.manual=[a,b];this.paint()
    }
    const startDrag=which=>e=>{
      e.preventDefault();e.stopPropagation()
      // 拖动期间参考域固定：否则每帧重新并集会让“拖出条外”越来越加速。
      this._dragRef=[...(this._cbRef||this._cbWin||[0,1])]
      const rect=track.getBoundingClientRect()
      const move=ev=>{
        const ref=this._dragRef,t=(ev.clientX-rect.left)/Math.max(1,rect.width)
        apply(which,ref[0]+t*(ref[1]-ref[0]))     // t 可 <0 或 >1 ⇒ 拖出条外=扩大
      }
      const end=()=>{window.removeEventListener('mousemove',move);window.removeEventListener('mouseup',end);this._dragRef=null}
      window.addEventListener('mousemove',move);window.addEventListener('mouseup',end)
    }
    lo.onmousedown=startDrag('lo');hi.onmousedown=startDrag('hi')
    for(const [el,which] of [[lo,'lo'],[hi,'hi']]){
      el.onkeydown=e=>{
        const ref=this._cbRef||[0,1],step=(ref[1]-ref[0])*(e.shiftKey?.1:.01)
        const w=this._cbWin||ref
        if(e.key==='ArrowLeft'||e.key==='ArrowDown'){e.preventDefault();apply(which,(which==='lo'?w[0]:w[1])-step)}
        else if(e.key==='ArrowRight'||e.key==='ArrowUp'){e.preventDefault();apply(which,(which==='lo'?w[0]:w[1])+step)}
      }
    }
    tlo.onchange=e=>apply('lo',e.target.value);thi.onchange=e=>apply('hi',e.target.value)
    // 双击：回到自动；Shift+双击：物理语义范围（占据 0–1 / 自旋 ±1）——只在有语义时生效。
    track.ondblclick=e=>{
      this.state.scaleMode=e.shiftKey?'semantic':'auto'
      if(this.state.scaleMode==='semantic'&&!this._cbLimits)this.state.scaleMode='auto'
      this.state.manual=null;this.cache.clear();this.controls();this.paint()
    }
  }
  /** 每帧把窗口/参考域画到色标条上（不重建 DOM，手柄拖动因此不丢）。 */
  paintColorbar(ds,{win,data,auto,limits,ref,mode,flat,rawSpan}){
    const cb=this._cb;if(!cb)return
    this._cbWin=win;this._cbRef=ref;this._cbLimits=limits
    if(flat||ds.kind==='partition'){cb.box.classList.add('hidden');return}
    cb.box.classList.remove('hidden')
    const span=ref[1]-ref[0]||1
    const pos=v=>Math.max(0,Math.min(1,(v-ref[0])/span))*100
    const hkey=`hist|${ds.id}|${ds.complex?this.state.component:'real'}|${ref[0]}|${ref[1]}`
    if(this._histKey!==hkey){
      this._hist=histogram(this.values(ds),ref[0],ref[1],56)
      this._histKey=hkey
    }
    drawHistogram(cb.hist,this._hist,win)
    const pLo=pos(win[0]),pHi=pos(win[1])
    cb.lo.style.left=pLo+'%';cb.hi.style.left=pHi+'%'
    cb.clipLo.hidden=!(pLo>0.2);cb.clipLo.style.width=pLo+'%'
    cb.clipHi.hidden=!(pHi<99.8);cb.clipHi.style.left=pHi+'%';cb.clipHi.style.right='0'
    cb.lo.setAttribute('aria-valuenow',String(win[0]));cb.hi.setAttribute('aria-valuenow',String(win[1]))
    cb.lo.setAttribute('aria-valuemin',String(ref[0]));cb.lo.setAttribute('aria-valuemax',String(win[1]))
    cb.hi.setAttribute('aria-valuemin',String(win[0]));cb.hi.setAttribute('aria-valuemax',String(ref[1]))
    // 端点数值贴着各自手柄：手柄靠得太近时改为左右贴边，避免两个数字叠在一起。
    const tight=(pHi-pLo)<20
    cb.tlo.style.left=pLo+'%';cb.thi.style.left=pHi+'%'
    cb.tlo.style.transform=tight?'translateX(-100%)':'translateX(-50%)'
    cb.thi.style.transform=tight?'translateX(0)':'translateX(-50%)'
    if(document.activeElement!==cb.tlo)cb.tlo.value=fmtBound(win[0],span)
    if(document.activeElement!==cb.thi)cb.thi.value=fmtBound(win[1],span)
    // “扩到数据之外”只相对**自动口径**判断：自动口径本身含 6% 留白，
    // 拿原始数据范围比会让每次收窄都误报“已扩大”。
    const base=auto||data
    const eps=Math.max(1e-12,Math.abs(span)*1e-6)
    cb.outLo.hidden=!(win[0]<base[0]-eps);cb.outHi.hidden=!(win[1]>base[1]+eps)
    // 说明文字只在悬停时出现，不占版面。
    const beyond=win[0]<base[0]-eps||win[1]>base[1]+eps
    const where=mode==='manual'
      ? (beyond?'手动区间（已扩到数据之外）':'手动区间')
      : mode==='semantic'?'物理语义范围':'自动范围'
    cb.box.title=`色标：${where} · ${fmtBound(win[0],span)} – ${fmtBound(win[1],span)}\n`
      +`柱高＝该区间的样本数，柱色＝该值的颜色；数据在 ${fmtBound(data[0],data[1]-data[0])} – ${fmtBound(data[1],data[1]-data[0])}\n`
      +'拖两端手柄收窄/扩大（拖出条外即扩大，到物理边界为止）· 双击回自动 · Shift+双击=物理语义范围 · 方向键微调'
  }
  traceVisible(ds){
    if(!ds||this.state.mode==='levels')return false
    const spatial=['array','basis'].includes(this.state.mode)&&(this.data.sites?.length>0)
    return spatial&&(!!ds.axis||this.datasets.some(d=>d.kind==='curve'&&d.axis==='time'))
  }
  controls(){
    const ds=this.current();if(!ds)return
    this.state.dataset=ds.id
    this.root.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===this.state.mode))
    const isSpatial=['array','basis'].includes(this.state.mode)&&this.data.sites?.length>0
    this.root.querySelector('.visual-controls').innerHTML=`<select class="quantity" aria-label="选择观测量">${this.candidates().map(d=>option(d.id,d.label,ds.id)).join('')}</select>${ds.complex?`<select class="component" aria-label="复值显示方式">${[['real','实部'],['imaginary','虚部'],['magnitude','幅值'],['phase','相位']].map(([v,t])=>option(v,t,this.state.component)).join('')}</select>`:''}${isSpatial?`<select class="plane" aria-label="几何投影">${['xy','xz','yz'].map(p=>option(p,p.toUpperCase()+' 投影',this.state.plane)).join('')}</select>`:''}${ds.kind==='links'?`<select class="reference" aria-label="关联参考原子">${option('all','全部连线',this.state.reference)}${option('selected','选中原子的关联',this.state.reference)}</select><label>隐藏弱关联<input class="threshold" type="range" min="0" max="90" value="${this.state.threshold}" aria-label="关联显示阈值"></label>`:''}`
    this.root.querySelector('.quantity').onchange=e=>{this.state.dataset=e.target.value;this.state.basis=0;this.state.edgePicked=false;this.state.playing=false;this.state.fraction=1;this.controls();this.paint()}
    const bind=(cls,key,convert=v=>v)=>{const element=this.root.querySelector('.'+cls);if(element)element.onchange=e=>{this.state[key]=convert(e.target.value);this.cache.clear();this.paint()}}
    bind('component','component');bind('plane','plane');bind('reference','reference');bind('threshold','threshold',Number)
    // 色标条挂在控制行末尾：与其它控件同排，不覆盖图框。
    const controls=this.root.querySelector('.visual-controls')
    // 外态：平面选择器（x–z / y–z / x–y）只在 map 模式、且有多个平面时出现
    if(controls&&this.state.mode==='map'){
      const planes=this.datasets.filter(d=>d.kind==='map'&&d.plane)
      if(planes.length>1){
        const cur=ds.plane||planes[0].plane
        const sel=document.createElement('select')
        sel.className='plane-sel';sel.setAttribute('aria-label','切片平面')
        sel.innerHTML=planes.map(p=>`<option value="${escape(p.id)}"${p.id===ds.id?' selected':''}>${escape(p.label)}</option>`).join('')
        sel.onchange=e=>{this.state.dataset=e.target.value;this.controls();this.paint()}
        controls.appendChild(sel)
      }
    }
    if(controls&&this._cb&&isSpatial)controls.appendChild(this._cb.box)
    else if(this._cb)this._cb.box.classList.add('hidden')
    if(controls){const legend=document.createElement('span');legend.className='plot-legend';controls.appendChild(legend)}
    const popsForPlay=this.datasets.find(d=>d.id==='pops')
    const dynamic=(ds.axis&&ds.x?.length>1)||(this.state.mode==='levels'&&!!popsForPlay?.axis)
    this.root.querySelector('.playback').classList.toggle('hidden',!dynamic)
    if(!dynamic)this.state.playing=false
    this.root.querySelector('.duration').textContent=PLAYBACK_SECONDS+' 秒 / 轮'
    this.root.querySelector('.trace-box').classList.toggle('hidden',!this.traceVisible(ds))
    const picker=this.root.querySelector('.basis-picker');picker.classList.toggle('hidden',ds.kind!=='basis')
    if(ds.kind==='basis'){
      const vals=this.row(ds)||[]
      picker.innerHTML=(ds.codes||[]).map((code,i)=>`<button data-basis="${i}" class="${i===this.state.basis?'active':''}">${this.data.sites?.length>0&&this.data.sites.length<=12?'|'+decodeBasis(code,this.data.sites.length).map(b=>b?'r':'g').join('')+'⟩':escape(ds.labels?.[i]||'构型 '+(i+1))}<small>${fmt(vals[i],5)}${ds.phases?' · φ '+fmt(ds.phases[i],2):''}</small></button>`).join('')
      picker.querySelectorAll('[data-basis]').forEach(b=>b.onclick=()=>{this.state.basis=Number(b.dataset.basis);this.paint()})
    }
  }
  animate(now){
    if(this.closed)return
    if(this.state.playing&&document.visibilityState==='visible'){
      if(this.last)Object.assign(this.state,advancePlayback(this.state.fraction,now-this.last,this.state.loop))
      this.paint()
    }
    this.last=now;this.raf=requestAnimationFrame(this.animate)
  }
  paint(){
    const ds=this.current();if(!ds||!this.canvas)return
    const trace=this.root.querySelector('.trace-box')
    if(trace)trace.classList.toggle('hidden',!this.traceVisible(ds))
    if(this.state.mode==='levels'){this.drawLevels(ds);return}
    if(this.state.mode==='map'){this.drawMap(ds);return}
    if(this.state.mode==='array'||(this.state.mode==='basis'&&this.data.sites?.length))this.drawArray(ds)
    else this.drawChart(ds)
    this.drawTrace(ds)
    const f=this.frame(ds),x=ds.x?.[f]
    this.root.querySelector('.play').textContent=this.state.playing?'Ⅱ':'▶'
    this.root.querySelector('.scrub').value=String(Math.round(this.state.fraction*1000))
    this.root.querySelector('.coordinate').textContent=ds.axis?`${ds.axis==='time'?'t':ds.axis==='beta'?'β':ds.axis==='energy'?'E':'τ'} = ${fmt(x,4)} ${unitOf(ds)}`:''
    this.root.querySelector('.result-note').textContent=[ds.sampling,ds.scope,this.data.approximation?`近似：${this.data.approximation}`:'',this.data.notes?.[0]].filter(Boolean).join(' · ')
    if(ds.kind==='basis'){
      const vals=this.row(ds)||[]
      this.root.querySelectorAll('[data-basis]').forEach(b=>{const i=Number(b.dataset.basis);b.classList.toggle('active',i===this.state.basis);b.querySelector('small').textContent=fmt(vals[i],5)+(ds.phases?' · φ '+fmt(ds.phases[i],2):'')})
    }
  }
  drawArray(ds){
    const box=canvasContext(this.canvas);if(!box)return
    const {ctx,w,h}=box,sites=this.data.sites||[],n=sites.length
    if(!n||sites.some(s=>!s.pos)){
      this.points=[];ctx.fillStyle='#64748b';ctx.textAlign='center';ctx.fillText('没有返回原子坐标；下方显示真实曲线',w/2,h/2);return
    }
    const vh=Math.max(35,h-88),z=this.state.zoom||1,px=this.state.panX||0,py=this.state.panY||0,cx=w/2,cy=vh/2+34
    const p=projection(sites,this.state.plane,w,vh,1)
    p.positions=p.positions.map(point=>point?[(point[0]-cx)*z+cx+px,(point[1]+34-cy)*z+cy+py]:null)
    p.scale*=z
    this.points=p.positions
    let vals=this.row(ds)||[],occupancy=null,vectors=null
    if(ds.kind==='spins'){vectors=vals;vals=vectors.map(v=>v?.[2])}
    if(ds.kind==='partition')vals=sites.map((_,i)=>ds.part_a.includes(i)?0:1)
    if(ds.kind==='basis'){try{vals=decodeBasis(ds.codes[this.state.basis],n)}catch{vals=[]}}
    const background=this.datasets.find(d=>['pops_atom','n_atom','occupations'].includes(d.id))
    if(['links','loops'].includes(ds.kind)&&background){const all=this.values(background);let frame=all.length-1;if(ds.axis&&background.axis===ds.axis){const target=ds.x[this.frame(ds)];frame=background.x.reduce((best,v,i)=>Math.abs(v-target)<Math.abs(background.x[best]-target)?i:best,0)}occupancy=background.axis?all[frame]:all}
    let cw=this.colorWindow(ds)
    // 自旋分量默认用物理区间 −1…1（自动口径下也如此）；用户拖过手柄后归手动。
    if(ds.kind==='spins'&&cw.mode!=='manual'){
      const w=[-1,1];cw={...cw,win:w,ref:[Math.min(w[0],cw.data[0]),Math.max(w[1],cw.data[1])]}
    }
    let [lo,hi]=['basis','partition'].includes(ds.kind)?[0,1]:cw.win
    // 跨度已落进数值噪声时，铺满色标只会把收敛误差画成"结构"。
    // 这时退化成单色，并在图例里如实写出真实跨度。
    const rawSpan=Math.abs(cw.win[1]-cw.win[0]),flat=degenerateScale(cw.win[0],cw.win[1])
    if(flat){const mid=(cw.win[0]+cw.win[1])/2;lo=mid;hi=mid}
    const phase=(ds.complex&&this.state.component==='phase')||ds.id==='observables.phase',signed=lo<0&&!phase
    // A calibrated scale bar avoids suggesting independent x/y stretching.
    const span=Math.max(p.bounds[1]-p.bounds[0],p.bounds[3]-p.bounds[2])
    if(span>0){
      const raw=Math.min(span/3,95/p.scale),power=10**Math.floor(Math.log10(raw)),length=[1,2,5,10].map(v=>v*power).filter(v=>v<=raw).at(-1)||raw
      ctx.strokeStyle='#64748b';ctx.lineWidth=1.3;ctx.beginPath();ctx.moveTo(w-20-length*p.scale,23);ctx.lineTo(w-20,23);ctx.moveTo(w-20-length*p.scale,20);ctx.lineTo(w-20-length*p.scale,26);ctx.moveTo(w-20,20);ctx.lineTo(w-20,26);ctx.stroke()
      ctx.fillStyle='#475569';ctx.font='11px "Segoe UI", sans-serif';ctx.textAlign='right';ctx.fillText(`${fmt(length,3)} μm`,w-20,15)
    }
    // 阈值按**分位数**取：每一格去掉的连线数量大致相同（见 plot.quantileCut）。
    // 分布取自整条序列（跨帧固定），动画时连线不会忽隐忽现；排序结果缓存。
    const cutKey='cut|'+ds.id+'|'+(ds.complex?this.state.component:'real')
    if(!this.cache.has(cutKey)){
      const all=this.values(ds), flat=Array.isArray(all[0])?all.flat():all
      this.cache.set(cutKey,sortedMagnitudes(flat))
    }
    const cut=quantileAt(this.cache.get(cutKey),this.state.threshold/100)
    this.visibleEdges=[]
    if(ds.kind==='links'){
      (ds.edges||[]).forEach(([a,b],i)=>{if(this.state.reference==='selected'&&a!==this.state.selected&&b!==this.state.selected)return
        const v=vals[i],aa=p.positions[a],bb=p.positions[b];if(!aa||!bb||!finite(v)||(!phase&&Math.abs(v)<cut))return
        const magAll=this.cache.get(cutKey);let strength=Math.abs(v)/Math.max(magAll[magAll.length-1]||1e-12,1e-12)
        if(ds.complex&&this.state.component==='phase') {const re=ds.axis?ds.values[this.frame(ds)][i]:ds.values[i],im=ds.axis?ds.imaginary[this.frame(ds)][i]:ds.imaginary[i];const magnitude=Math.hypot(re||0,im||0);if(magnitude<cut)return;const magMax=this.cache.get(cutKey);strength=magnitude/Math.max(magMax[magMax.length-1]||1e-12,1e-12)}
        this.visibleEdges.push({index:i,points:[aa,bb]})
        if(this.state.edgePicked&&this.state.edge===i){ctx.strokeStyle='#0f766e';ctx.globalAlpha=.3;ctx.lineWidth=8;ctx.beginPath();ctx.moveTo(...aa);ctx.lineTo(...bb);ctx.stroke()}
        ctx.globalAlpha=.25+.65*Math.min(1,strength);ctx.lineWidth=.6+5*Math.min(1,strength);ctx.strokeStyle=color(v,lo,hi,phase,signed);ctx.beginPath();ctx.moveTo(...aa);ctx.lineTo(...bb);ctx.stroke();ctx.globalAlpha=1
      })
    }
    if(ds.kind==='loops'){
      (ds.loops||[]).forEach((loop,i)=>{const value=vals[i];if(!finite(value))return;ctx.strokeStyle=color(value,lo,hi,phase,signed);ctx.fillStyle=color(value,lo,hi,phase,signed);ctx.lineWidth=3.5;ctx.beginPath();let cx=0,cy=0;loop.forEach((site,j)=>{const point=p.positions[site];if(!point)return;j?ctx.lineTo(...point):ctx.moveTo(...point);cx+=point[0];cy+=point[1]});ctx.closePath();ctx.globalAlpha=.14;ctx.fill();ctx.globalAlpha=.9;ctx.stroke();ctx.globalAlpha=1;ctx.textAlign='center';ctx.fillText(fmt(value,3),cx/loop.length,cy/loop.length)})
    }
    let minDistance=Infinity
    for(let i=0;i<Math.min(n,180);i++)for(let j=i+1;j<Math.min(n,180);j++)if(p.positions[i]&&p.positions[j]){const d=Math.hypot(p.positions[i][0]-p.positions[j][0],p.positions[i][1]-p.positions[j][1]);if(d>0)minDistance=Math.min(minDistance,d)}
    const radius=Math.max(3,Math.min(17,finite(minDistance)?minDistance*.23:15))
    p.positions.forEach((point,i)=>{if(!point)return;const value=occupancy?occupancy[i]:['links','loops'].includes(ds.kind)?null:vals[i]
      const [nodeLo,nodeHi]=occupancy?this.scaleFor(occupancy,[0,1]):[lo,hi]
      const actual=finite(value)?value:null,selected=i===this.state.selected
      const r=radius*(ds.kind==='basis'?(actual===1?1:.58):.8)
      ctx.beginPath();ctx.arc(...point,r,0,Math.PI*2);ctx.fillStyle=ds.kind==='partition'?palette[actual]:actual===null?'#cbd5e1':color(actual,nodeLo,nodeHi,!occupancy&&phase,!occupancy&&signed);ctx.fill();ctx.lineWidth=selected?2.3:1;ctx.strokeStyle=selected?'#0f766e':'#94a3b8aa';ctx.stroke()
      if(n<=48&&radius>=7&&!vectors&&finite(actual)&&!['links','loops'].includes(ds.kind)){ctx.fillStyle=ds.kind==='partition'||phase||Math.abs(actual)>.65?'#ffffff':'#1f2937';ctx.font='10px sans-serif';ctx.textAlign='center';ctx.fillText(ds.kind==='partition'?(actual?'B':'A'):ds.kind==='basis'?(actual?'r':'g'):fmt(actual,2),point[0],point[1]+3);ctx.font='11px sans-serif'}
      if(selected){ctx.beginPath();ctx.arc(...point,r+5,0,Math.PI*2);ctx.strokeStyle='#0f766e88';ctx.lineWidth=1;ctx.stroke()}
      const error=ds.stderr?.[this.frame(ds)]?.[i]
      if(finite(error)&&error>0){ctx.beginPath();ctx.arc(...point,r+3+Math.min(10,error*25),0,Math.PI*2);ctx.strokeStyle='#b4530999';ctx.stroke()}
      const vector=vectors?.[i];if(vector&&finite(vector[0])&&finite(vector[1])&&Math.hypot(vector[0],vector[1])>1e-10){
        const dx=vector[0]*radius*1.6,dy=-vector[1]*radius*1.6,ex=point[0]+dx,ey=point[1]+dy,ang=Math.atan2(dy,dx),head=Math.min(5,Math.hypot(dx,dy)*.45);ctx.strokeStyle='#0f172a';ctx.lineWidth=1.8;ctx.beginPath();ctx.moveTo(...point);ctx.lineTo(ex,ey);ctx.lineTo(ex-head*Math.cos(ang-.5),ey-head*Math.sin(ang-.5));ctx.moveTo(ex,ey);ctx.lineTo(ex-head*Math.cos(ang+.5),ey-head*Math.sin(ang+.5));ctx.stroke()
      }
      if(n<=96||selected){ctx.fillStyle=selected?'#1f2937':'#475569';ctx.textAlign='center';ctx.fillText(String(sites[i].site_id??i),point[0],point[1]+r+15)}
    })
    const quantity=ds.kind==='partition'?`二分纠缠熵 S = ${fmt(this.row(ds),5)} nat`:ds.kind==='basis'?`构型概率 ${fmt((this.row(ds)||[])[this.state.basis],5)}`:ds.kind==='links'?`${ds.label}${ds.temporal?'':' · 仅末态'}`:ds.label
    const singleCoordinate=ds.axis&&ds.x?.length===1?` · ${ds.axis} = ${fmt(ds.x[0],4)} ${unitOf(ds)}`:''
    // 坐标区左上角只放**别处没有**的信息：观测量名在上方选择器里、投影在投影选择器里，
    // 原子数在输入面板里 —— 都不再重复。这里只留阈值/构型/单时刻这类补充。
    const extras=[]
    if(ds.kind==='links')extras.push(`|值| ≥ ${fmt(cut,4)}`)
    if(singleCoordinate)extras.push(singleCoordinate.trim())
    // 没有补充信息就整块不画：观测量名已在选择器里，重复一遍只是噪声。
    const label=this.root.querySelector('.plot-label')
    label.innerHTML=extras.length?`<b>${escape(quantity)}</b><br>${extras.join(' · ')}`:''
    label.classList.toggle('hidden',!extras.length)
    this.paintColorbar(ds,{win:cw.win,data:cw.data,auto:cw.auto,limits:cw.limits,
      ref:cw.ref,mode:cw.mode,flat,rawSpan})
    const selected=this.state.selected,position=sites[selected]?.pos
    let detail=`原子 ${escape(sites[selected]?.site_id??selected)} · (${position?.map(v=>fmt(v,2)).join(', ')}) μm`
    if(ds.kind==='links'){
      const index=this.state.edgePicked?this.state.edge:(ds.edges||[]).findIndex(e=>e.includes(selected));if(index>=0)detail+=`<br>C(${ds.edges[index].join(', ')}) = ${fmt(vals[index],5)}`
    }else if(ds.kind==='partition')detail+=`<br>属于子系统 ${vals[selected]?'B':'A'}`
    else if(!['loops'].includes(ds.kind))detail+=`<br>${ds.kind==='basis'?'r/g 占据':ds.kind==='spins'?'σᶻ':escape(ds.label)} = ${fmt(vals[selected],5)}${finite(ds.stderr?.[this.frame(ds)]?.[selected])?' ± '+fmt(ds.stderr[this.frame(ds)][selected],5)+'（标准误）':''}`
    this.root.querySelector('.node-readout').innerHTML=detail
  }
  curves(ds){
    const ys=this.values(ds),x=ds.x||[]
    if(['curve','partition'].includes(ds.kind))return [{x,y:Array.isArray(ys)?ys:[],label:ds.label,error:ds.stderr}]
    if(ds.kind==='spectrum'){
      if(ds.occupied)return [true,false].map(occupied=>({x:ys.map((_,i)=>i+1),y:ys.map((v,i)=>ds.occupied.includes(i)===occupied?v:null),label:occupied?'已占据轨道':'未占据轨道',color:occupied?palette[0]:palette[1]}))
      return [{x:ys.map((_,i)=>i+1),y:ys,label:ds.label}]
    }
    if(ds.kind==='histogram')return [{x:ds.x,y:ys,label:ds.label}]
    if(ds.kind==='basis'){
      if(!ds.axis)return [{x:ys.map((_,i)=>i+1),y:ys,label:'构型概率'}]
      const indices=this.data.sites?.length?[this.state.basis]:[...new Set([this.state.basis,...ys[0].map((_,i)=>i)])].slice(0,6)
      return indices.map((i,k)=>({x,y:ys.map(row=>row[i]),label:ds.labels?.[i]||'构型 '+(i+1),color:palette[k]}))
    }
    if(ds.axis&&Array.isArray(ys[0])){
      const width=ys[0].length,indices=ds.kind==='sites'?[Math.min(this.state.selected,width-1)]:ds.kind==='links'?[this.state.edgePicked?Math.min(this.state.edge,width-1):Math.max(0,(ds.edges||[]).findIndex(e=>e.includes(this.state.selected)))]:Array.from({length:Math.min(width,6)},(_,i)=>i)
      return indices.map((i,k)=>({x,y:ys.map(row=>row[i]),label:ds.kind==='sites'?`原子 ${this.data.sites?.[i]?.site_id??i}`:ds.kind==='links'?(ds.edges?.[i]||[]).join(' ↔ '):`环 ${i+1}`,error:ds.stderr?.map(row=>row[i]),color:palette[k]}))
    }
    return []
  }
  /**
   * 能级图：能级线（按组着色）+ 驱动箭头 + 当前帧布居。
   *
   * 这是单体/两体**特有**的视图——多体不画能级，因为多体的第一等对象是原子阵列/构型。
   * 布局与老 GUI 的 EnergyPlotPanel 同构：x 是子能级列，y 是相对能量，
   * 驱动画成 i→j 的箭头，颜色/粗细随当前帧布居变化（可播放）。
   */
  levelAxisHit(e){
    const ax=this._lv&&this._lv.levelAxis
    if(!ax)return null
    const b=this.canvas.getBoundingClientRect(),px=e.clientX-b.left,py=e.clientY-b.top
    if(px < ax.x-16 || px > ax.x+16)return null
    if(Math.abs(py-ax.yHi)<=11)return {part:'hi'}
    if(Math.abs(py-ax.yLo)<=11)return {part:'lo'}
    return null
  }
  dragLevelAxis(e){
    const ax=this._lv&&this._lv.levelAxis,d=this.levelAxisDrag
    if(!ax||!d)return
    const b=this.canvas.getBoundingClientRect(),py=e.clientY-b.top
    const t=Math.max(0,Math.min(1,(ax.bottom-py)/(ax.bottom-ax.top||1)))
    let idx=Math.round(t*(ax.n-1))
    let from=this.state.levelFrom,to=this.state.levelTo
    if(from===null||from===undefined)from=0
    if(to===null||to===undefined)to=ax.n-1
    if(d.part==='lo')from=Math.min(idx,to)
    else to=Math.max(idx,from)
    this.state.levelFrom=from;this.state.levelTo=to
    this.paint()
  }
  rulerHit(e){
    const lv=this._lv;if(!lv||!lv.rulers)return null
    const b=this.canvas.getBoundingClientRect(),px=e.clientX-b.left,py=e.clientY-b.top
    const seg=(px,py,x1,y1,x2,y2)=>{const dx=x2-x1,dy=y2-y1,l2=dx*dx+dy*dy||1
      let t=((px-x1)*dx+(py-y1)*dy)/l2;t=Math.max(0,Math.min(1,t))
      return Math.hypot(px-(x1+t*dx),py-(y1+t*dy))}
    for(let k=lv.rulers.length-1;k>=0;k--){
      const r=lv.rulers[k]
      if(r.hidden)continue
      const x0=lv.X(r.m0)
      const yA=Math.max(lv.top,Math.min(lv.bottom,lv.Y(r.E0)))
      const yB=Math.max(lv.top,Math.min(lv.bottom,lv.Y(r.E0+Math.max(r.freq,0))))
      for(const dm of r.dms){ if(seg(px,py,x0,yA,x0+dm*lv.colStep,yB)<8) return {k,part:'body'} }
    }
    return null
  }
  dragRuler(e){
    const lv=this._lv,d=this.rulerDrag;if(!lv||!d)return
    const r=lv.rulers[d.k];if(!r||r.hidden)return
    const b=this.canvas.getBoundingClientRect(),px=e.clientX-b.left,py=e.clientY-b.top
    const ePerPx=(lv.t1-lv.t0)/(lv.bottom-lv.top||1)
    r.moved=true
    if(d.last){r.m0+=(px-d.last[0])/lv.colStep;r.E0+=(d.last[1]-py)*ePerPx}
    d.last=[px,py]
    const L=Math.max(r.freq,0),span=lv.t1-lv.t0
    if(L<span)r.E0=Math.max(lv.t0,Math.min(lv.t1-L,r.E0))
    this.paint()
  }
  /**
   * 外态图：二维密度（切片或时空瀑布）。
   *
   * 内态是离散的（能级/柱状），外态是连续的 —— 所以这里用图像而不是曲线。
   * frame_axis=true：每帧一张空间图（x–z 切片）；false：整幅就是时空图（z–t / k_z–t）。
   */
  drawMap(ds){
    const box=canvasContext(this.canvas);if(!box)return
    const {ctx,w,h}=box
    ctx.clearRect(0,0,w,h)
    const g=ds.grid||{},R=Number(g.rows)|0,C=Number(g.cols)|0
    if(!R||!C||!Array.isArray(ds.values)){ctx.fillStyle='#64748b';ctx.textAlign='center';ctx.fillText('没有外态数据',w/2,h/2);return}
    let data=ds.values
    if(ds.frame_axis){const f=nearestFrame(ds.x||[],this.state.fraction);data=ds.values[f]||ds.values[0]}
    if(!Array.isArray(data)||!Array.isArray(data[0])){ctx.fillStyle='#64748b';ctx.textAlign='center';ctx.fillText('外态数据形状不符',w/2,h/2);return}
    let lo=Infinity,hi=-Infinity
    for(const row of data)for(const v of row){const x=Number(v);if(Number.isFinite(x)){if(x<lo)lo=x;if(x>hi)hi=x}}
    if(!Number.isFinite(lo)){lo=0;hi=1}
    if(!(hi>lo))hi=lo+1e-30
    const padL=86,padR=96,padT=30,padB=54
    const pw=Math.max(40,w-padL-padR),ph=Math.max(40,h-padT-padB)
    // 离屏 1:1 画像素，再整幅缩放（平滑插值由 canvas 负责）
    const off=(typeof document!=='undefined')?document.createElement('canvas'):null
    if(!off){ctx.fillStyle='#64748b';ctx.fillText('当前环境不能创建离屏画布',w/2,h/2);return}
    off.width=C;off.height=R
    const octx=off.getContext('2d'),img=octx.createImageData(C,R)
    for(let r=0;r<R;r++)for(let c=0;c<C;c++){
      const v=Number((data[r]||[])[c]),t=Math.max(0,Math.min(1,(v-lo)/(hi-lo)))
      const rgb=mapColor(t),k=4*((R-1-r)*C+c)
      img.data[k]=rgb[0];img.data[k+1]=rgb[1];img.data[k+2]=rgb[2];img.data[k+3]=255
    }
    octx.putImageData(img,0,0)
    ctx.imageSmoothingEnabled=true;ctx.drawImage(off,padL,padT,pw,ph)
    ctx.strokeStyle='#cbd5e1';ctx.lineWidth=1;ctx.strokeRect(padL,padT,pw,ph)
    // 轴标签（真实范围，来自数据声明）
    ctx.fillStyle='#475569';ctx.font='10.5px "Segoe UI", sans-serif';ctx.textAlign='center'
    const cr=g.cols_range||[0,1],rr=g.rows_range||[0,1]
    for(let k=0;k<=4;k++){const v=cr[0]+(cr[1]-cr[0])*k/4;ctx.fillText(fmt(v,3),padL+pw*k/4,padT+ph+16)}
    ctx.textAlign='right'
    for(let k=0;k<=4;k++){const v=rr[1]-(rr[1]-rr[0])*k/4;ctx.fillText(fmt(v,3),padL-8,padT+ph*k/4+4)}
    ctx.textAlign='center';ctx.fillStyle='#64748b'
    ctx.fillText(String(g.col_label||''),padL+pw/2,padT+ph+34)
    ctx.save();ctx.translate(20,padT+ph/2);ctx.rotate(-Math.PI/2)
    ctx.fillText(String(g.row_label||''),0,0);ctx.restore()
    // 色标（数值）
    const cw=10,cx=padL+pw+18
    for(let k=0;k<=ph;k+=2){const t=1-k/ph;const rgb=mapColor(t)
      ctx.fillStyle=`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;ctx.fillRect(cx,padT+k,cw,2)}
    ctx.fillStyle='#475569';ctx.font='10px "Segoe UI", sans-serif';ctx.textAlign='left'
    ctx.fillText(fmt(hi,3),cx+cw+4,padT+8)
    ctx.fillText(fmt(lo,3),cx+cw+4,padT+ph)
    ctx.fillText('相对密度',cx-2,padT-8)
    const note=this.root.querySelector('.result-note')
    if(note)note.textContent=[ds.label,ds.note,ds.unit?('单位 '+ds.unit):''].filter(Boolean).join(' · ')
    const labelBox=this.root.querySelector('.plot-label');if(labelBox)labelBox.classList.add('hidden')
    const readout=this.root.querySelector('.node-readout')
    if(readout)readout.textContent=ds.frame_axis?(ds.axis&&ds.x?('t = '+fmt(ds.x[nearestFrame(ds.x,this.state.fraction)],3)+' '+unitOf(ds)):''):('最大 '+fmt(hi,4)+' · 最小 '+fmt(lo,4))
    const play=this.root.querySelector('.play');if(play)play.textContent=this.state.playing?'Ⅱ':'▶'
    const scrubEl=this.root.querySelector('.scrub');if(scrubEl)scrubEl.value=String(Math.round(this.state.fraction*1000))
    const legendEl=this.root.querySelector('.plot-legend');if(legendEl)legendEl.hidden=true
  }
  /**
   * 能级图 + 可拖拽的「场尺」。
   *
   * 几何来自静态页的同一口径：横轴 x = m（F 态 m_F，否则 m_J）、纵轴 y = 能量。
   * 于是 π 跃迁竖直、σ± 斜一格——选择定则是几何，不是注解。
   *
   * 场 = 尺子：每束光一把，**竖长锁死为 hν**（光子能量，同纵轴单位），
   * 横向可拉伸、整体可拖拽。卡片不断言它耦合谁——由用户把尺子摆上去。
   */
  levelsFor(ds){
    if(!this._rulers)this._rulers=new Map()
    let rs=this._rulers.get(ds.id)
    if(rs&&rs.length===(ds.drives||[]).length)return rs
    rs=(ds.drives||[]).map((d,k)=>({
      name:String(d.name||('场 '+(k+1))),
      freq:Math.max(0,Number(d.freq_mhz)||0),
      pol:String(d.pol||''),
      // Δm 由偏振定死：π→0，σ⁺→+1，σ⁻→−1，椭圆偏→三种分量各一条
      dms:(String(d.pol||'')==='σ+'?[1]:String(d.pol||'')==='σ-'?[-1]
           :String(d.pol||'')==='椭圆偏'?[-1,0,1]:[0]),
      m0:Number.NaN, E0:Number.NaN,
      moved:false}))
    this._rulers.set(ds.id,rs)
    return rs
  }
  drawLevels(ds){
    const box=canvasContext(this.canvas);if(!box)return
    const {ctx,w,h}=box
    ctx.clearRect(0,0,w,h)
    const allLevels=ds.levels||[],drives=ds.drives||[]
    if(!allLevels.length){ctx.fillStyle='#64748b';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText('没有返回能级身份',w/2,h/2);return}
    // 能级图优先读全量布居包；旧卡片退回 pops 的 top16，并把未覆盖的能级画成细参考线。
    const levelPops=this.datasets.find(d=>d.id==='level_pops')
    const popsDs=levelPops||this.datasets.find(d=>d.id==='pops')
    const popOf={};let hasPop=false
    if(popsDs&&popsDs.axis&&popsDs.codes){
      const f=nearestFrame(popsDs.x,this.state.fraction),row=this.values(popsDs)[f]||[]
      popsDs.codes.forEach((code,k)=>{popOf[String(code)]=row[k]});hasPop=row.length>0
    }
    // 能级范围按**能量排序后的离散能级下标**选；端点吸附到能级，而不是任意能量值。
    const sorted=allLevels.map((l,idx)=>({...l,__idx:idx}))
      .sort((a,b)=>(Number(a.E_rel_mhz)||0)-(Number(b.E_rel_mhz)||0))
    const n=sorted.length
    let from=this.state.levelFrom,to=this.state.levelTo
    if(from===null||from===undefined||!Number.isFinite(Number(from)))from=0
    if(to===null||to===undefined||!Number.isFinite(Number(to)))to=n-1
    from=Math.max(0,Math.min(n-1,Math.round(Number(from))))
    to=Math.max(0,Math.min(n-1,Math.round(Number(to))))
    if(from>to){const tmp=from;from=to;to=tmp}
    const levels=sorted.slice(from,to+1)
    const dLo=Number(sorted[from].E_rel_mhz)||0,dHi=Number(sorted[to].E_rel_mhz)||0
    const spanRaw=Math.max(0,dHi-dLo)
    const span=Math.max(spanRaw,Math.max(1e-9,Math.abs(dHi||dLo)*1e-6))
    const unit=span>1e5?'THz':span>5e3?'GHz':'MHz'
    const div=unit==='THz'?1e6:unit==='GHz'?1e3:1
    const pad=span*0.10
    let t0=dLo-pad,t1=dHi+pad
    if(spanRaw<=0){const d=Math.max(1e-6,Math.abs(dLo)*1e-6);t0=dLo-d;t1=dLo+d}
    else if(dLo>=0&&t0<0)t0=0
    const top=62,bottom=h-58
    const Y=v=>bottom-((v-t0)/(t1-t0||1))*(bottom-top)
    const Eof=py=>t0+(bottom-py)/(bottom-top||1)*(t1-t0)
    const padL=Math.max(74,unit==='MHz'?96:86),padR=Math.max(160,Math.min(300,w*0.26))
    const plotW=Math.max(80,w-padL-padR)
    // 横轴 = m：同 m 的能级共列，尺子的横向拉伸就是 Δm
    const mOfLabel=s=>{const t=String(s||'')
      const q=t.match(/m_F=\s*([+-]?[0-9.]+)/)||t.match(/m_J=\s*([+-]?[0-9.]+)/)
      return q?Number(q[1]):null}
    const allMs=allLevels.map(l=>{
      const v=(l.m===null||l.m===undefined)?NaN:Number(l.m)
      return Number.isFinite(v)?v:mOfLabel(l.label)})
    const hasM=allMs.every(v=>v!==null&&Number.isFinite(v))
    const mMin=hasM?Math.min(...allMs):0,mMax=hasM?Math.max(...allMs):allLevels.length-1
    const colStep=plotW/Math.max(1,(mMax-mMin+1))
    const X=m=>padL+(m-mMin+0.5)*colStep
    const Mof=px=>mMin+(px-padL)/colStep-0.5
    const groups=[...new Set(allLevels.map(l=>l.group||'—'))]
    const gcolor=groupColors(groups)
    const gc=g=>gcolor[String(g)]||palette[0]
    const LETTERS='SPDFGHIK'
    const groupName=g=>{
      const m=String(g||'').match(/^\s*(\d+)\s*\/\s*l=(\d+)/)
      if(!m)return String(g||'')
      const l=Number(m[2]); return m[1]+(l<LETTERS.length?LETTERS[l]:('l='+l))
    }
    const niceStep=s=>{const raw=(s||1)/4,p=10**Math.floor(Math.log10(raw)),e2=raw/p
      return (e2>=7.5?10:e2>=3.5?5:e2>=1.5?2:1)*p}
    const stepT=niceStep(t1-t0)||1
    const g0=Math.floor(t0/stepT)*stepT,g1=Math.ceil(t1/stepT)*stepT
    ctx.font='11px "Segoe UI", sans-serif';ctx.textBaseline='middle';ctx.textAlign='right'
    for(let v=g0;v<=g1+stepT*1e-9;v+=stepT){
      const yy=Y(v)
      ctx.strokeStyle='#e6edf5';ctx.lineWidth=1;ctx.beginPath()
      ctx.moveTo(padL-10,yy);ctx.lineTo(w-padR+10,yy);ctx.stroke()
      ctx.fillStyle='#94a3b8';ctx.fillText(fmt(v/div,unit==='MHz'?0:2),padL-16,yy)
    }
    ctx.save();ctx.translate(12,(top+bottom)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.textBaseline='middle'
    ctx.fillStyle='#64748b';ctx.font='9.5px "Segoe UI", sans-serif';ctx.fillText('相对能量 / '+unit,0,0);ctx.restore()
    ctx.textAlign='center';ctx.font='10px "Segoe UI", sans-serif';ctx.fillStyle='#94a3b8'
    // x 轴固定用**全部** m 列，切换 y 范围不改变横轴参照。
    const colsUsed=[...new Set((hasM?allMs:allLevels.map((_,i)=>i)).map(v=>Number(v)))].sort((a,b)=>a-b)
    colsUsed.forEach(m=>{ctx.fillText((m>0?'+':'')+fmt(m,1),hasM?X(m):padL+(m-mMin+0.5)*colStep,bottom+16)})
    ctx.textAlign='left';ctx.fillText('m',padL-22,bottom+16)
    const labelYs=[]
    levels.forEach((l,i)=>{
      const y=Y(Number(l.E_rel_mhz)||0),x=hasM?X((l.m===null||l.m===undefined)?mOfLabel(l.label):Number(l.m)):X(l.__idx)
      const p=popOf[String(l.i)],frac=(hasPop&&Number.isFinite(Number(p)))?Math.max(0,Math.min(1,Number(p))):null
      const col=gc(l.group);const half=Math.min(colStep*0.30,42)
      const zeroish=frac!==null&&frac<=1e-12
      const strength=frac===null?null:Math.pow(frac,0.62)
      ctx.globalAlpha=frac===null?(hasPop?0.28:0.9):(0.16+0.84*Math.pow(frac,0.55))
      ctx.strokeStyle=col;ctx.lineWidth=frac===null?(hasPop?1.25:3.4):(1.05+5.45*strength);ctx.lineCap='round'
      ctx.beginPath();ctx.moveTo(x-half,y);ctx.lineTo(x+half,y);ctx.stroke()
      ctx.globalAlpha=1
      if(frac!==null&&!zeroish){
        const r=0.9+3.5*Math.pow(frac,0.60)
        ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()
      }
      const first=levels.findIndex(o=>(o.group||'—')===(l.group||'—'))
      if(first===i){
        const candidates=[0,-16,16,-32,32,-48,48]
        let ly=Math.max(top+4,Math.min(bottom-4,y+4))
        for(const off of candidates){
          const candidate=Math.max(top+4,Math.min(bottom-4,y+4+off))
          if(!labelYs.some(prev=>Math.abs(candidate-prev)<14)){ly=candidate;break}
        }
        labelYs.push(ly)
        ctx.fillStyle=col;ctx.font='12px "Segoe UI", sans-serif';ctx.textAlign='right'
        ctx.fillText(groupName(l.group),x-half-8,ly)
      }
    })
    // 场尺：竖长 = hν，且随 y 轴范围缩放；hν 超过当前显示的能级跨度时没有可耦合的能级对，直接隐藏。
    const rs=this.levelsFor(ds)
    const colorOf=freqPalette(rs.map(r=>r.freq))
    rs.forEach((r,k)=>{
      const Lmhz=Math.max(r.freq,0)
      r.hidden=Lmhz>spanRaw+Math.max(1e-9,spanRaw*1e-9)
      if(r.hidden)return
      if(!Number.isFinite(r.E0)){
        const room=(t1-t0)-Lmhz
        r.E0=t0+(room>0?room*0.06:0)
        r.m0=mMin+0.18+k*0.42
      }
      const col=colorOf(r.freq)
      const yA=Math.max(top,Math.min(bottom,Y(r.E0)))
      const yB=Math.max(top,Math.min(bottom,Y(r.E0+Lmhz)))
      const x0=X(r.m0)
      ctx.globalAlpha=r.moved?0.95:0.45
      ctx.strokeStyle=col;ctx.lineWidth=r.moved?2.8:2.4;ctx.setLineDash([]);ctx.lineCap='round'
      r.dms.forEach(dm=>{
        ctx.beginPath();ctx.moveTo(x0,yA);ctx.lineTo(x0+dm*colStep,yB);ctx.stroke()
      })
      ctx.globalAlpha=r.moved?1:0.8
      ctx.fillStyle=col;ctx.font='11px "Segoe UI", sans-serif';ctx.textAlign='left'
      const dmText=r.dms.length===1?`Δm=${r.dms[0]>0?'+':''}${r.dms[0]}`:'Δm=−1/0/+1'
      const lx=Math.max(x0, x0+Math.max(...r.dms)*colStep)+10
      const ly=(yA+yB)/2
      ctx.fillText(`${r.name} · ${r.pol||'—'} · ${dmText}`,lx,ly-4)
      ctx.fillStyle='#94a3b8';ctx.font='10px "Segoe UI", sans-serif'
      ctx.fillText('hν = '+fmt(Lmhz/div,unit==='MHz'?1:3)+' '+unit,lx,ly+10)
    })
    // 画布内的离散 y 轴范围控制：两个手柄吸附到能量排序的能级；刻度是能级而非能量数值。
    let levelAxis=null
    if(n>1){
      const axisX=w-92,axTop=top+6,axBot=bottom-6
      const yAt=i=>n===1?(axTop+axBot)/2:axBot-(i/(n-1))*(axBot-axTop)
      const yLo=yAt(from),yHi=yAt(to)
      levelAxis={x:axisX,top:axTop,bottom:axBot,n,from,to,yLo,yHi}
      ctx.fillStyle='#0f766e12';ctx.fillRect(axisX-7,Math.min(yLo,yHi),14,Math.max(1,Math.abs(yLo-yHi)))
      ctx.strokeStyle='#cbd5e1';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(axisX,yAt(0));ctx.lineTo(axisX,yAt(n-1));ctx.stroke()
      sorted.forEach((l,i)=>{
        const yy=yAt(i)
        ctx.strokeStyle=gc(l.group);ctx.globalAlpha=.58;ctx.lineWidth=1
        ctx.beginPath();ctx.moveTo(axisX-4,yy);ctx.lineTo(axisX+4,yy);ctx.stroke()
      })
      ctx.globalAlpha=1
      const handle=y=>{
        ctx.fillStyle='#ffffff';ctx.strokeStyle='#0f766e';ctx.lineWidth=1.5
        ctx.beginPath();ctx.rect(axisX-8,y-3.5,16,7);ctx.fill();ctx.stroke()
        ctx.fillStyle='#0f766e';ctx.beginPath();ctx.arc(axisX,y,2.1,0,Math.PI*2);ctx.fill()
      }
      handle(yLo);handle(yHi)
      const shortLevel=l=>{
        const mm=(l.m===null||l.m===undefined)?mOfLabel(l.label):Number(l.m)
        const jj=Number(l.j),jt=Number.isFinite(jj)?(Math.abs(jj*2-Math.round(jj*2))<1e-9?(Math.round(jj*2)+'/2'):String(jj)):''
        return groupName(l.group)+(jt?(' j'+jt):'')+(Number.isFinite(mm)?(' m'+((mm>0?'+':'')+fmt(mm,1))):'')
      }
      const lyHi=yHi,lyLo=yLo
      const overlap=Math.abs(lyLo-lyHi)<12
      ctx.fillStyle='#0f766e';ctx.font='8.5px "Segoe UI", sans-serif';ctx.textAlign='left'
      ctx.fillText(shortLevel(sorted[to]),axisX+13,lyHi+(overlap?-8:3),w-axisX-16)
      ctx.fillText(shortLevel(sorted[from]),axisX+13,lyLo+(overlap?8:3),w-axisX-16)
      ctx.fillStyle='#94a3b8';ctx.font='8.5px "Segoe UI", sans-serif';ctx.textAlign='center'
      ctx.fillText('能级范围',axisX,top-12)
    }
    this.points=[]
    this._lv={X,Y,Eof,Mof,colStep,t0,t1,top,bottom,rulers:rs,levelAxis}
    const labelBox=this.root.querySelector('.plot-label');if(labelBox)labelBox.classList.add('hidden')
    const note=this.root.querySelector('.result-note')
    const readout=this.root.querySelector('.node-readout')
    if(readout)readout.textContent=''
    const play=this.root.querySelector('.play');if(play)play.textContent=this.state.playing?'Ⅱ':'▶'
    const scrubEl=this.root.querySelector('.scrub');if(scrubEl)scrubEl.value=String(Math.round(this.state.fraction*1000))
    const coord=this.root.querySelector('.coordinate')
    if(coord){const f=popsDs?nearestFrame(popsDs.x,this.state.fraction):0
      coord.textContent=popsDs?`t = ${fmt(popsDs.x[f],4)} ns`:''}
    const legendEl=this.root.querySelector('.plot-legend');if(legendEl)legendEl.hidden=true
  }

  drawChart(ds){
    this.points=[]
    const axisUnitX=unitOf(ds)
    const xLabel=ds.kind==='spectrum'?'能级序号':ds.kind==='histogram'?'跳跃次数':ds.kind==='basis'&&!ds.axis?'构型序号':ds.axis==='time'?'时间 / '+axisUnitX:axisUnitX
    const yLabel=ds.label+(ds.unit&&ds.unit!=='1'?' / '+ds.unit:'')
    drawLines(this.canvas,this.curves(ds),{xLabel,yLabel,spectrum:ds.kind==='spectrum',histogram:ds.kind==='histogram'||ds.kind==='basis'&&!ds.axis,cursor:ds.axis?ds.x[this.frame(ds)]:null})
    // 图例文字并进左上角标签（原来是图框内单开一行，占地方）。
    const chartLabel=this.root.querySelector('.plot-label')
    chartLabel.classList.remove('hidden')
    chartLabel.innerHTML=`<b>${escape(ds.label)}</b>${ds.unit==='1'?'':' · '+escape(ds.unit)}`
    // 图例移到控制行（色块 + 短名），标题行只留一行，避免压在曲线上
    const legendEl=this.root.querySelector('.plot-legend')
    if(legendEl){
      const short=s=>{const t=String(s||'');return escape(t.length>18?t.slice(0,17)+'…':t)}
      const items=ds.kind==='spectrum'&&ds.occupied
        ? [[palette[0],'已占据轨道'],[palette[1],'未占据轨道']]
        : this.curves(ds).map((c,i)=>[palette[i%palette.length],c.label])
      legendEl.innerHTML=items.slice(0,6).map(([c,t])=>`<span><i style="background:${c}"></i>${short(t)}</span>`).join('')
      legendEl.hidden=items.length<2
    }
    // 曲线模式下没有色标语义，隐藏色标条（避免占位）。
    if(this._cb)this._cb.box.classList.add('hidden')
    this.root.querySelector('.node-readout').textContent=ds.kind==='curve'?`${ds.label} = ${fmt(this.row(ds),5)} ${ds.unit==='1'?'':ds.unit}`:''
  }
  drawTrace(ds){
    if(this.root.querySelector('.trace-box').classList.contains('hidden'))return
    let selected=ds,curves=this.curves(ds),title=ds.label
    if(!ds.axis){selected=this.datasets.find(d=>d.kind==='curve'&&d.axis==='time');curves=selected?this.curves(selected):[];title=selected?.label||'此观测量仅返回末态，没有含时序列'}
    if(ds.kind==='spins'&&ds.axis){const i=this.state.selected;curves=[0,1,2].map((k)=>({x:ds.x,y:ds.values.map(row=>row[i]?.[k]),label:['σˣ','σʸ','σᶻ'][k],color:palette[k]}))}
    drawLines(this.trace,curves,{compact:true,cursor:selected?.axis?selected.x[this.frame(selected)]:null,xLabel:selected?.axis==='time'?'时间 / '+unitOf(selected):unitOf(selected)})
    this.root.querySelector('.trace-title').textContent=title
    this.root.querySelector('.trace-legend').innerHTML=curves.map((c,i)=>`<span style="color:${palette[i%palette.length]}">${escape(c.label)}</span>`).join(' · ')
  }
}

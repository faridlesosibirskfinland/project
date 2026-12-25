'use strict'
const $=id=>document.getElementById(id)
const shapes={
 plot:'M4 3v17h17M8 15v-4m5 4V6m5 9V9',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 clock:'M3 5v5h5M3 10a9 9 0 1 1 1.7 7M12 7v5l3 2',
 help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9.3 9a2.8 2.8 0 1 1 4.4 2.4c-1.6 1-1.7 1.1-1.7 2.5M12 17h.01',
 info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9h.01',
 flask:'M9 3h6M10 3v6L4 19q-.7 2 2 2h12q2.7 0 2-2L14 9V3M8 14h8',
 sliders:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
 play:'M6 4v16l14-8z',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 trophy:'M7 3h10v6a5 5 0 0 1-10 0ZM7 5H3v2q0 5 5 5m9-7h4v2q0 5-5 5M12 14v6m-5 1h10',
 target:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 12h.01',
 hit:'M9 3H4v5m11-5h5v5M9 21H4v-5m11 5h5v-5m-12-4 3 3 5-6',
 pareto:'M3 4v16h18M6 15l4-6 4-2 6-2M14 15h.2M19 11h.2',
 x:'M6 6l12 12M6 18 18 6',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 15v2',
 sort:'M8 4v16m0-16L5 7m11 13V4m0 16 3-3',up:'M5 15l7-7 7 7',down:'M5 9l7 7 7-7'
}
function ico(n){return '<svg class="ico" viewBox="0 0 24 24" fill="'+(n==='play'?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+shapes[n]+'"/></svg>'}
document.querySelectorAll('[data-i]').forEach(x=>x.outerHTML=ico(x.dataset.i))
const phases={PAUSED:'Пауза',RUNNING:'Выполняется',PAUSING:'Сохранение перед паузой',STOPPING:'Остановка',DONE:'Завершено',STOPPED:'Остановлено',INTERRUPTED:'Прервано',ERROR:'Ошибка'}
const colors=['#dd5d82','#8293b1','#ee9436','#2c5cef','#11998e','#7355df']
const methods=['MostPopular','Random','GenreCos','UserKNN','ItemKNN','Hybrid']
const scenes=['Однородные интересы','Смешанные интересы','Длинный хвост']
const num=(x,n=4)=>Number(x).toFixed(n).replace('.',',')
const tm=x=>new Date(x).toLocaleString('ru-RU')
const label=m=>({ndcg:'nDCG',hr:'HR',recall:'Recall'})[m]
const dot=m=>'<span class="dot" style="--tone:'+colors[methods.indexOf(m)]+'"></span>'
const phase=s=>'<span class="tag '+(s==='DONE'?'ok':s==='RUNNING'?'':'hold')+'">'+phases[s]+'</span>'
let data={history:[],run:null,groups:[]},rid='',lock=false,seq=0,pending=false,filter='0',online=false,changed=false
let params={repeats:10,k:10,seed:42}
const busy=s=>['RUNNING','STOPPING','PAUSING'].includes(s)
const api=async(path,p)=>{
 const res=await fetch('/api/'+path,p?{method:'POST',headers:{'Content-Type':'application/json','X-Mag':document.querySelector('[name=mag]').content},body:JSON.stringify(p)}:{cache:'no-store'})
 const out=await res.json()
 if(!res.ok)throw Error(out.error||'Ошибка сервера')
 return out
}
function message(text){$('alert').textContent=text;$('alert').hidden=!text}
function buttons(){
 const run=data.run,s=run?.state,other=data.history.find(r=>busy(r.state)&&r.id!==run?.id)
 $('start').hidden=$('configure').hidden=busy(s)
 $('resume').hidden=!['PAUSED','STOPPED','INTERRUPTED','ERROR'].includes(s)
 $('pause').hidden=$('stop').hidden=s!=='RUNNING'
 for(const id of ['start','pause','stop','resume','configure'])$(id).disabled=lock||!online||!!other
 $('export').disabled=!online||!run?.done
 $('connect').textContent=online?'Python подключён':'Нет связи'
 $('led').classList.toggle('down',!online)
 if(other)$('explain').textContent='Активна серия '+other.id+'. Откройте её в истории.'
}
async function refresh(force=false){
 if(!force&&(pending||lock))return
 const id=++seq
 pending=true
 try{
  const fresh=await api('status'+(rid?'?id='+rid:''))
  if(id!==seq)return
  if(!online)message('')
  online=true
  data=fresh;rid=data.run?.id||''
  render()
 }catch(e){if(id===seq){online=false;message('Нет ответа Python. Запустите сервер и обновите страницу. Последний срез сохранён на экране.');buttons()}}
 finally{if(seq===id)pending=false}
}
async function action(a){
 if(lock)return
 lock=true;buttons();message('')
 try{
  const r=await api(a,a==='start'?params:{id:rid})
  rid=r.id
  if(a==='start'){filter='0';$('scene').value='0';changed=false}
 }catch(e){message(e.message)}
 finally{await refresh(true);lock=false;buttons()}
}
for(const a of ['start','pause','stop','resume'])$(a).onclick=()=>action(a)
function go(to){for(const name of ['datasets','series','history','details'])$(name).hidden=name!==to
 document.querySelectorAll('[data-go]').forEach(x=>x.classList.toggle('on',x.dataset.go===to));window.scrollTo(0,0)}
document.querySelectorAll('[data-go]').forEach(x=>x.onclick=()=>go(x.dataset.go))
$('configure').onclick=()=>$('config').showModal()
$('close').onclick=()=>$('config').close()
$('form').onsubmit=e=>{
 e.preventDefault();params=Object.fromEntries(Array.from(new FormData(e.target),([a,b])=>[a,Number(b)]))
 $('config').close();changed=true;render()
}
scenes.forEach((s,i)=>$('scene').add(new Option(s,i)))
$('scene').onchange=e=>{filter=e.target.value;charts()}
$('metric').onchange=charts
$('export').onclick=()=>{if(rid)location.href='/api/export?id='+rid}
$('runs').onclick=e=>{
 const b=e.target.closest('button[data-run]')
 if(b){rid=b.dataset.run;go('series');refresh(true)}
}
function render(){
 const r=data.run,s=r?.state,c=r?.config||params,percent=r?100*r.done/r.total:0
 $('phase').className='tag '+(s==='DONE'?'ok':!r||s==='RUNNING'?'':'hold')
 $('phase').textContent=phases[s]||'Готово к запуску'
 $('steps').textContent=(r?r.done:0)+' из '+(r?r.total:params.repeats*3)+' шагов'
 $('percent').textContent=num(percent,1)+' %';$('progress').value=percent
 $('rid').textContent=r?'Серия '+r.id:'Контрольный режим'
 $('description').textContent='6 методов · 3 сценария · '+c.repeats+' повт. · Top-'+c.k+' · seed '+c.seed
 if(changed&&r)$('description').textContent+=' | Новая серия: '+params.repeats+' повт. · Top-'+params.k+' · seed '+params.seed
 $('duration').textContent=r?'Расчёт завершённых шагов · '+num(data.seconds,1)+' с':''
 $('explain').textContent=!r?'Кнопка запуска создаст серию из трёх синтетических сценариев.':s==='DONE'?'Все шаги сохранены. Можно скачать отчёт.':s==='RUNNING'?'Текущий сценарий — '+scenes[r.done%3]+'. Вкладку можно закрыть.':busy(s)?'Завершается текущий шаг. Дождитесь сохранения.':(r.error?r.error+'. ':'')+'Сохранено в SQLite. Следующий шаг — '+(r.done+1)+'.'
 $('events').textContent=(data.events||[]).map(x=>tm(x.when_utc)+'  '+x.event+'  '+x.idx+'  '+(x.detail||'').slice(0,32)).join('\n')||'Событий пока нет'
 $('runs').innerHTML=data.history.length?'<table><thead><tr><th>Начало</th><th>Серия</th><th>Статус</th><th>Шаги</th><th>Действие</th></tr></thead><tbody>'+data.history.map(x=>'<tr><td>'+tm(x.created)+'</td><td>'+x.id+'</td><td>'+phase(x.state)+'</td><td>'+x.done+' / '+x.total+'</td><td><button class="btn sm" data-run="'+x.id+'">Открыть</button></td></tr>').join('')+'</tbody></table>':'<div class="empty">Серии ещё не запускались.</div>'
 buttons();charts()
}
function charts(){
 const m=$('metric').value,k=data.run?.config.k||params.k
 const g=data.groups?.[filter]||{}
 const rows=Object.entries(g).map(([name,v])=>({name,...v})).sort((a,b)=>b[m]-a[m]||a.p95_ms-b.p95_ms)
 const max=rows[0]?.[m]||1
 $('quality').innerHTML=(rows.length?rows:methods.map(name=>({name}))).map(z=>'<div class="bar"><span>'+z.name+'</span><span class="track" style="--tone:'+colors[methods.indexOf(z.name)]+';--len:'+((z[m]||0)/max*100)+'%"><i></i></span><strong>'+(z.n?num(z[m]):'—')+'</strong></div>').join('')
 $('qnote').textContent=label(m)+'@'+k+' · '+(rows[0]?.n||0)+' завершённых повторов'
 $('tableNote').textContent=label(m)+'@'+k+' · средние по завершённым повторам'
 $('grid').innerHTML='<table><thead><tr><th>Метод</th>'+scenes.map(s=>'<th class="r">'+s+'</th>').join('')+'<th class="r">Подготовка модели, мс</th><th class="r">p50, мс</th><th class="r">p95, мс</th></tr></thead><tbody>'+methods.map(a=>'<tr><td><span class="line">'+dot(a)+a+'</span></td>'+scenes.map((s,i)=>{
 const v=data.groups?.[i]?.[a]?.[m]
 return '<td class="r" style="background:rgba(38,88,228,'+Math.min(.26,(v||0)*.46)+')">'+(v==null?'—':num(v))+'</td>'
 }).join('')+['fit_ms','p50_ms','p95_ms'].map(v=>'<td class="r">'+(g[a]?num(g[a][v],3):'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table><div class="note">Затраты в трёх правых столбцах показаны для сценария «'+scenes[filter]+'». Время подготовки модели приведено отдельно от времени выдачи.</div>'
 $('svg').disabled=!rows.length
 if(!rows.length){$('pcount').textContent='Нет данных';$('pareto').innerHTML='<div class="empty">График появится после первого завершённого шага этого сценария.</div>';return}
 let frontier=rows.filter(z=>!rows.some(v=>v[m]>=z[m]&&v.p95_ms<=z.p95_ms&&(v[m]>z[m]||v.p95_ms<z.p95_ms))).sort((a,b)=>a.p95_ms-b.p95_ms)
 $('pcount').textContent=frontier.length+' из 6'
 const peak=Math.max(...rows.map(z=>z.p95_ms))*1.07||1
 const X=z=>55+436*z.p95_ms/peak,Y=z=>205-161*z[m]/max
 let graph='<svg xmlns="http://www.w3.org/2000/svg" width="510" height="253" viewBox="0 0 510 253" font-family="Arial,sans-serif" font-size="13" fill="#435372"><rect width="510" height="253" fill="white"/><text x="5" y="16">'+label(m)+'@'+k+'</text>'
 for(let i=0;i<5;i++){
 const y=205-i*40.25
 graph+='<path stroke="#dce4f0" stroke-dasharray="4 4" d="M55 '+y+'H491"/><text x="47" y="'+(y+5)+'" text-anchor="end">'+num(max*i/4,3)+'</text><text x="'+(55+109*i)+'" y="223" text-anchor="middle">'+num(peak*i/4,2)+'</text>'
 }
 graph+='<text x="268" y="248" text-anchor="middle">Средняя задержка p95, мс</text><polyline points="'+frontier.map(z=>X(z)+','+Y(z)).join(' ')+'" fill="none" stroke="#2856e8" stroke-width="2" stroke-dasharray="4 3"/>'
 const boxes=rows.map(z=>[X(z)-7,Y(z)-7,X(z)+7,Y(z)+7])
 for(const z of rows){
 const x=X(z),y=Y(z),color=colors[methods.indexOf(z.name)],width=z.name.length*8.15
 let tag=''
 for(const dy of [0,-19,19,-38,38,-57,57]){
 for(const dx of [11,-width-11]){
  const u=x+dx,v=y+dy
  if(u<55||u+width>505||v<28||v>205||boxes.some(([a,b,c,d])=>u+width>a&&u<c&&v+9>b&&v-9<d))continue
  boxes.push([u,v-9,u+width,v+9])
  tag='<line x1="'+x+'" y1="'+y+'" x2="'+(dx>0?u-2:u+width)+'" y2="'+v+'" stroke="'+color+'" opacity=".65"/><text x="'+u+'" y="'+(v+4)+'">'+z.name+'</text>';break
 }
 if(tag)break
 }
 graph+=tag+'<circle cx="'+x+'" cy="'+y+'" r="6" stroke="white" stroke-width="1.6" fill="'+color+'"><title>'+z.name+' · '+num(z[m])+' · '+num(z.p95_ms)+' мс</title></circle>'
 }
 $('pareto').innerHTML=graph+'</svg>'
}
$('svg').onclick=()=>{
 const graph=$('pareto').querySelector('svg');if(!graph)return
 const content='<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="650" viewBox="0 0 510 325"><rect width="510" height="325" fill="white"/><g transform="translate(0 45)">'+graph.outerHTML+'</g><g font-family="Arial,sans-serif" fill="#17243c"><text x="10" y="19" font-size="15">Синтетические данные · '+scenes[filter]+'</text><text x="10" y="37" font-size="12">'+data.run.id+' · '+data.run.done+' / '+data.run.total+' · '+data.run.state+'</text><text x="10" y="318" font-size="12">Пунктир — граница Парето. Результат инженерной проверки MAG.</text></g></svg>'
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:'image/svg+xml'}));a.download='demo_'+rid+'_'+filter+'_'+$('metric').value+'_'+data.run.done+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
refresh()
setInterval(()=>{if(data.history.some(r=>busy(r.state))||!online)refresh()},1100)
window.addEventListener('focus',()=>refresh())

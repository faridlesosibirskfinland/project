'use strict';
(()=>{
 const el=k=>document.getElementById('v'+k);
 let rows=[],state=null,busy=false;
 const cell=(tr,s)=>{let c=tr.insertCell();c.textContent=s;return c};
 function matrix(){
  const controls=rows.map(x=>x.engine_control).filter(Boolean);
  const n=k=>controls.filter(x=>x.status===k).length;
  el('TrainSummary').textContent='Всего '+controls.length+'. Восстановление после эпохи — '+n('TRAINING_REPLAY')+', внутри расчёта — '+n('BATCH_REPLAY')+', в симуляторе — '+n('RESPONSE_CONTROL')+'. Отдельные расчёты — '+(n('LIBRARY_SCORE_AND_REPEAT')+n('INDEPENDENT_BINARY_COVERAGE'))+'. Генерация кодов — '+n('GENERATION_CONTROL')+'. Только входы — '+n('PREFIX_ONLY')+'.';
  el('EngineRows').replaceChildren();
  const states={GENERATION_CONTROL:'Генерация кодов AB',TRAINING_REPLAY:'После эпохи',BATCH_REPLAY:'Внутри расчёта',RESPONSE_CONTROL:'Симулятор отклика',LIBRARY_SCORE_AND_REPEAT:'Сверка с LightFM',INDEPENDENT_BINARY_COVERAGE:'Сверка переранжирования',PREFIX_ONLY:'Только история'};
  for(const x of controls){
   const tr=el('EngineRows').insertRow();
   for(const v of [x.method,states[x.status],x.profiles.join(', ')||'—',x.remaining])cell(tr,v);
   tr.lastChild.style.whiteSpace='normal';
  }
  const data=rows.flatMap(m=>m.coverage.map(c=>({...c,method:m.method})));
  el('Contracts').textContent=data.length+' / 538';
  el('Methods').textContent=rows.filter(m=>m.components.length).length+' / 122';
  el('Covered').textContent=data.filter(c=>c.file).length+' / 538';
  el('Missing').textContent=data.filter(c=>!c.file).length;
  for(const [id,key] of [['Task','task'],['Profile','profile']]){
    if(el(id).options.length===1)for(const v of [...new Set(data.map(c=>c[key]))].sort())el(id).add(new Option(v,v));
  }
  const visible=data.filter(c=>(!el('Task').value||el('Task').value===c.task)&&(!el('Profile').value||el('Profile').value===c.profile)&&(!el('Gaps').checked||!c.file));
  el('Total').textContent=visible.length+' / '+data.length;
  el('Matrix').replaceChildren();
  for(const c of visible){
   const tr=el('Matrix').insertRow();
   for(const v of [c.task,c.profile,c.method,c.file==='ks_windows.json'?'Сверено в Windows · 32 × 64':c.file||'Открыто',c.ties??'—'])cell(tr,v);
  }
 }
 for(const id of ['Task','Profile','Gaps'])el(id).onchange=matrix;
 function show(){
  const q=el('Find').value.toLowerCase(),f=el('Filter').value;
  const list=rows.filter(x=>[x.method,x.tasks,x.family,x.group].join(' ').toLowerCase().includes(q)&&
   (!f||x.tier===f||(f==='diff'&&(x.different_output||x.same_input<x.cells))||(f==='labels'&&x.changed_labels)));
  el('Shown').textContent=list.length+' / '+rows.length;
  el('Rows').replaceChildren();
  for(const x of list){
    let tr=el('Rows').insertRow();
    cell(tr,x.method+' · '+x.tier);cell(tr,x.tasks);cell(tr,x.metric_cells+' / '+x.cells);
    let c=cell(tr,x.check),d=document.createElement('details'),s=document.createElement('summary');
    s.textContent='Свидетельства · '+x.group;d.append(s);
    for(const text of [x.family,x.code,"Новые проверки компонентов — "+(x.components.join(", ")||"нет"),'Повторяемость '+x.repeat+'/'+x.cells+' · разные входы '+(x.cells-x.same_input)+' · разные выходы при том же входе '+x.different_output,
       'Проверка формулы: '+(x.formula_error===null?'нет отдельного теста':'макс. ошибка '+x.formula_error),'Изменение оценок при инверсии меток в R20/X05: '+x.changed_labels]){
        const p=document.createElement('p');p.textContent=text;d.append(p)
    }c.append(d)
  }
 }
 async function refresh(action){
  if(busy)return;busy=true;
  try{
    if(action && action.startsWith('full:')) await api('thesis',{full:action.slice(5),id:state.full.id});
    else if(action && action.startsWith('input:')) await api('thesis',{audit:action.slice(6),id:state.audit.id});
    else if(action)await api('thesis',{action,id:state.id});
    if(!rows.length){rows=await api('thesis-methods');matrix();show()}
    const s=state=await api('thesis'),blocked=s.state==='BLOCKED';
    const a=s.audit,running=['RUNNING','STOPPING'].includes(a.state);
    const labels={IDLE:'Проверка не запускалась',RUNNING:'Идёт проверка',STOPPING:'Остановка',STOPPED:'Остановлено',INTERRUPTED:'Прервано',DONE:'Все файлы сверены',PARTIAL:'Есть недоступные или повреждённые файлы',INVALID:'Сводка повреждена',ERROR:'Ошибка '+a.error};
    const f=s.full,loading=['RUNNING','STOPPING'].includes(f.state);
    const step={OPEN:'Поиск файла',DOWNLOAD:'Загрузка',SHA256:'Проверка SHA-256',LOGS:'Чтение журналов'}[f.phase]||'';
    const status={IDLE:'Архивы ещё не проверены',RUNNING:'Подготовка',STOPPING:'Остановка',STOPPED:'Загрузка остановлена',INTERRUPTED:'Загрузка прервана',ERROR:'Ошибка '+f.error,INVALID:'Сводка повреждена',PARTIAL:'Не все файлы готовы',DONE:'Архивы проверены'};
    el('FullText').textContent=status[f.state]+(loading?' · '+f.profile+' · '+step+' · '+Math.floor(f.current/1048576)+' / '+Math.ceil(f.size/1048576)+' МиБ':' · входы для '+f.ok+' / 35 сочетаний');
    el('FullMeter').max=loading?(f.size||1):35;el('FullMeter').value=loading?f.current:f.ok;
    el('FullStart').disabled=running||loading||s.state==='RUNNING';
    el('FullStop').disabled=f.state!=='RUNNING';
    el('FullResume').disabled=running||s.state==='RUNNING'||!['STOPPED','PARTIAL','INTERRUPTED','ERROR'].includes(f.state);
    el('FullSave').hidden=loading||!f.id;
    el('FullProfiles').replaceChildren();
    for(const [code,label] of Object.entries({IC:'Instacart',AV:'Avazu',CR:'Criteo',MP:'Spotify MPD',KS:'KuaiRand-Pure'})){
      const box=document.createElement('div'),b=document.createElement('b');
      b.textContent=label;box.append(b,document.createTextNode(f.profile===code?step:f.files[code]==='OK'?'Проверено':f.files[code]||'Ожидает проверки'));el('FullProfiles').append(box)
    }
    el('InputText').textContent=labels[a.state]+' · файлов '+a.done+' / '+a.total+(['PARTIAL','DONE'].includes(a.state)?' · сочетаний с проверенными файлами '+a.ok+' / 538':'');
    el('InputMeter').max=a.total||1;el('InputMeter').value=a.done;
    el('InputStart').disabled=loading||running||s.state==='RUNNING';
    el('InputStop').disabled=a.state!=='RUNNING';
    el('InputResume').disabled=loading||!['STOPPED','ERROR','INTERRUPTED'].includes(a.state);
    el('InputSave').hidden=running||!a.id;
    el('Title').textContent=blocked?'Запуск заблокирован':s.state+' · '+s.id;
    el('Why').textContent=blocked?('Ожидают допуска: '+s.pending+'. '+(s.reviewed_release?'':'Нет утверждённой версии исполнителя. ')+'Счётчик компонентов не даёт допуска. Подготовьте полные данные ниже. Проверка не открывает запуск автоматически.'):s.active||s.error||'Сохранение после каждого шага';
    el('Progress').max=blocked?122:s.total;el('Progress').value=blocked?s.qualified:s.done;
    el('Count').textContent=blocked?s.qualified+' / 122 допущено':s.done+' / '+s.total;
    el('Start').disabled=loading||running||s.state!=='READY';
    for(let k of ['Pause','Stop'])el(k).disabled=s.state!=='RUNNING';
    el('Resume').disabled=loading||running||!['STOPPED','PAUSED','INTERRUPTED','ERROR'].includes(s.state)
  }catch(e){el('Why').textContent=e.message;for(let k of ['Start','Resume','Pause','Stop'])el(k).disabled=true}finally{busy=false}
 }
 for(let k of ['Start','Resume','Pause','Stop'])el(k).onclick=()=>refresh(k.toLowerCase());
 for(const op of ['Start','Stop','Resume']) el('Input'+op).onclick=()=>refresh('input:'+op.toLowerCase());
 for(const op of ['Start','Stop','Resume']) el('Full'+op).onclick=()=>refresh('full:'+op.toLowerCase());
 el('KS').onclick=async()=>{
  const b=el('KS'),a=el('SaveKS'),r=el('KSResult');
  b.disabled=true;a.hidden=true;r.textContent='Проверяю локальные данные…';
  try{
   const z=await api('thesis',{action:'check_ks'});
   if(a.href)URL.revokeObjectURL(a.href);
   a.href=URL.createObjectURL(new Blob([JSON.stringify(z,null,2)],{type:'application/json'}));a.download=z.log;a.hidden=false;
   r.textContent=z.status==='COMPONENT_ONLY'?'Проверены обе формулы на переходах KuaiSim. Научный допуск не изменился.':('Проверка не завершена. '+z.reason+' · Проверьте KS.gz и data/verified52/KS. Скачайте JSON для разбора.');
  }catch(e){r.textContent=e.message}finally{b.disabled=false}
 };
 el('OpenMethods').onclick=()=>{
  el('Engines').querySelector('details').open=true;
  el('Engines').scrollIntoView({block:'start'});
  el('Engines').querySelector('summary').focus({preventScroll:true});
 };
 el('OpenData').onclick=()=>el('FullPanel').scrollIntoView({block:'start'});
 el('Find').oninput=el('Filter').onchange=show;
 document.querySelector('[data-go="thesis"]').addEventListener('click',()=>refresh());
 setInterval(()=>{if(!document.getElementById('thesis').hidden)refresh()},3500)
})();

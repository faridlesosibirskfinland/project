'use strict';
(()=>{
 const el=k=>document.getElementById('v'+k);
 let rows=[],state=null,busy=false;
 const cell=(tr,s)=>{let c=tr.insertCell();c.textContent=s;return c};
 function matrix(){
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
   for(const v of [c.task,c.profile,c.method,c.profile==='KS'&&c.method==='MyopicPolicy'?'Только свойства формулы':c.profile==='KS'&&c.method==='UniformPolicy'?'Формула и хеш Windows':c.file||'Открыто',c.ties??'—'])cell(tr,v);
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
    if(action)await api('thesis',{action,id:state.id});
    if(!rows.length){rows=await api('thesis-methods');matrix();show()}
    const s=state=await api('thesis'),blocked=s.state==='BLOCKED';
    el('Title').textContent=blocked?'Запуск заблокирован':s.state+' · '+s.id;
    el('Why').textContent=blocked?'Нет утверждённого исполнителя и полного набора независимых проверок. Внизу указано покрытие отдельных компонентов. Требуется допуск 122 методов по всем 538 сочетаниям. Частичный запуск отключён.':s.active||s.error||'Сохранение после каждого шага';
    el('Progress').max=blocked?122:s.total;el('Progress').value=blocked?s.qualified:s.done;
    el('Count').textContent=blocked?s.qualified+' / 122 допущено':s.done+' / '+s.total;
    el('Start').disabled=s.state!=='READY';
    for(let k of ['Pause','Stop'])el(k).disabled=s.state!=='RUNNING';
    el('Resume').disabled=!['STOPPED','PAUSED','INTERRUPTED','ERROR'].includes(s.state)
  }catch(e){el('Why').textContent=e.message;for(let k of ['Start','Resume','Pause','Stop'])el(k).disabled=true}finally{busy=false}
 }
 for(let k of ['Start','Resume','Pause','Stop'])el(k).onclick=()=>refresh(k.toLowerCase());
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
 el('Find').oninput=el('Filter').onchange=show;
 document.querySelector('[data-go="thesis"]').addEventListener('click',()=>refresh());
 setInterval(()=>{if(!document.getElementById('thesis').hidden)refresh()},3500)
})();

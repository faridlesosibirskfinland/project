'use strict';
(()=>{
 const el=id=>document.getElementById('r'+id);
 const phases={RUNNING:'Выполняется',PAUSING:'Сохранение перед паузой',STOPPING:'Остановка',PAUSED:'Пауза',STOPPED:'Остановлено',DONE:'Все шаги выполнены',INTERRUPTED:'Прервано',PARTIAL:'Частично выполнено',ERROR:'Ошибка'};
 const cells={WAIT:'В очереди',OK:'Готово',ERROR:'Сбой',BLOCKED:'Нужны входы'};
 const tier={CORE:'Базовая',REDUCED:'Сокращённая',PROTOTYPE:'Прототип'};
 const fmt=(n,d=3)=>n==null?'—':Number(n).toLocaleString('ru-RU',{maximumFractionDigits:d});
 const text=(k,v)=>el(k).textContent=v;
 const node=(t,v,cls)=>{let a=document.createElement(t);if(v!=null)a.textContent=v;if(cls)a.className=cls;return a};
 const opt=(s,k,v)=>{let o=node('option',v);o.value=k;s.append(o)};
 const show=(k,yes)=>el(k).hidden=!yes;
 const key=r=>r.task+' / '+r.profile;
 const err=v=>{text('Error',v);show('Error',!!v)};
 let x,chosen='',pending=false,rev=0,page=0,stamp='',inFlight=false;
 function init(){
    opt(el('Profile'),'','Все профили');
    for(let [p,v] of Object.entries(x.labels))opt(el('Profile'),p,p+' · '+v);
    for(let k of new Set(x.cells.map(key))){
      let [t,p]=k.split(' / ');opt(el('Pair'),k,k+' · '+x.labels[p]+' · '+x.tasks[t])
    }
    for(let [p,files] of Object.entries(x.required)){
      let part=node('div'),a=node('a',p+' · '+x.labels[p]+' ↗');a.href=x.sources[p];a.target='_blank';a.rel='noreferrer';
      part.append(a,document.createTextNode('  —  '+files.join(', ')));el('Needs').append(part)
    }
 }
 function profileMap(){
    let rows=[];
    for(const [p,label] of Object.entries(x.labels)){
      const a=x.cells.filter(r=>r.profile===p),ok=a.filter(r=>r.status==='OK').length;
      const s=a.some(r=>r.status==='ERROR')?'ERROR':a.some(r=>r.status==='BLOCKED')?'BLOCKED':ok===a.length?'OK':'WAIT';
      let b=node('button',p,s+(el('Profile').value===p?' selected':''));b.title=label+' · '+ok+' / '+a.length;b.append(node('small',ok+' / '+a.length));
      b.onclick=()=>{el('Profile').value=el('Profile').value===p?'':p;page=0;el('Pair').value=key(a[0]);profileMap();plot();grid()};rows.push(b)
    }
    el('Map').replaceChildren(...rows)
 }
 function plot(){
    const k=el('Metric').value, pair=el('Pair').value;
    const a=x.cells.filter(r=>key(r)===pair&&r.status==='OK'&&r[k]!=null);
    const low=['ms','mae','rmse'].includes(k);
    a.sort((r,t)=>low?r[k]-t[k]:t[k]-r[k]);
    const max=Math.max(1e-8,...a.map(r=>r[k])),out=[];
    for(let r of a){
        let row=node('div'),bar=node('i'),area=node('section');
        bar.style.width=100*r[k]/max+'%';area.append(bar);
        row.append(node('span',r.method),area,node('b',fmt(r[k],4)));out.push(row)
    }
    if(!a.length)out.push(node('p',x.run?'Для этого показателя пока нет значений. Проверьте таблицу шагов или выберите «Расчёт, мс».':'После запуска здесь появятся измерения для выбранной задачи и профиля.','muted'));
    el('Plot').replaceChildren(...out);
    text('Legend',k==='ms'?'Один вызов метода с обучением и расчётом. Зависит от среды и первого импорта.':(low?'Меньше — лучше. ':'Больше — лучше. ')+'Технический срез по скрытым целям. Сравнивайте при одинаковом числе запросов.')
 }
 function grid(){
    let q=el('Search').value.toLowerCase(),s=el('Filter').value,p=el('Profile').value;
    let a=x.cells.filter(r=>(!s||r.status===s)&&(!p||r.profile===p)&&[r.task,r.method,x.tasks[r.task],x.labels[r.profile],r.profile].join(' ').toLowerCase().includes(q));
    const total=Math.max(1,Math.ceil(a.length/20));page=Math.min(page,total-1);
    el('Back').disabled=page===0;el('Next').disabled=page>=total-1;
    text('Count',a.length+' / '+x.cells.length);text('Page',(page+1)+' / '+total);
    let list=[];
    for(let r of a.slice(page*20,page*20+20)){
        let tr=node('tr'),status=node('td');status.append(node('span',cells[r.status],r.status));
        let p=node('td',r.profile),t=node('td',r.task);p.title=x.labels[r.profile];t.title=x.tasks[r.task];
        let details=r.detail?.replace('FileNotFoundError ','Требуется ').replace('NO_LOCAL_FILE','нет в кэше');
        if(!details&&r.status==='OK')details=r.ndcg10!=null?'nDCG@10 '+fmt(r.ndcg10)+' · n = '+r.n:r.rmse!=null?'RMSE '+fmt(r.rmse)+' · n = '+r.n:'Проверен выход модели';
        tr.append(node('td',r.num),p,t,node('td',r.method),node('td',tier[r.tier]),status,node('td',fmt(r.ms)),node('td',details||'—'));list.push(tr)
    }
    el('Rows').replaceChildren(...list)
 }
 function render(){
    let r=x.run,state=r?.status,active=['RUNNING','STOPPING','PAUSING'].includes(state);
    const ok=x.cells.filter(c=>c.status==='OK'),n=ok.length,methods=new Set(ok.map(z=>z.method)).size;
    const count=k=>x.cells.filter(z=>z.status===k).length;
    const blocked=count('BLOCKED'),bad=count('ERROR'),wait=count('WAIT'),total=x.cells.length;
    const stats=[['Методы с результатом',methods+' / 122'],['Успешные шаги',n+' / '+total],['В очереди',wait],['Нет входов',blocked],['Ошибки',bad]];
    el('Stats').replaceChildren(...stats.map(([a,v])=>{let b=node('div');b.append(node('b',v),node('p',a));return b}));
    text('Phase',r?phases[state]:'Готово к запуску');const v2=ok.filter(c=>c.track==='V2').length;
    text('Pct','Матрица V2 · '+v2+' / 538  ·  Дополнительно · '+(n-v2)+' / '+(total-538));
    for(let [k,v] of [['Bar',n],['Blocked',blocked],['Fail',bad]])el(k).style.width=v*100/total+'%';
    let msg='В очереди 538 исходных сочетаний и 19 дополнительных проверок. Ограничения по данным учитываются отдельно.';
    if(active)msg=[x.stage,x.current].filter(Boolean).join(' · ')||'Запуск';
    else if(r)msg=state==='DONE'?'Все запланированные вызовы прошли проверку выхода.':state==='PARTIAL'?(methods===122?'Все 122 метода дали результат. Остались отдельные сочетания.':'Без результата '+(122-methods)+' методов.')+' Добавьте входы и нажмите «Продолжить».':state==='ERROR'?r.reason:'Успешные шаги сохранены. Нажмите «Продолжить» для той же серии.';
    text('Now',msg);
    text('Note',!r?'Используются реальные фрагменты. Из них 79 базовых реализаций, 38 сокращённых и 5 прототипов. Для полного реестра потребуется до 4,1 ГБ загрузки. Учитывайте условия поставщиков.':(JSON.parse(r.settings).online?'Загрузка включена':'Локальные данные')+' · '+r.id+' · Техническая проверка на фрагментах. Результаты не предназначены для выводов ВКР.');
    text('Log',r?'Журнал в папке logs — '+r.log:'Журнал появится после запуска.');
    const hs=JSON.stringify(x.history);
    if(stamp!==hs){
        stamp=hs;el('History').replaceChildren();if(!r)opt(el('History'),'','Новая серия');
        for(let h of x.history)opt(el('History'),h.id,h.created.slice(0,16).replace('T',' ')+' · '+h.id+' · '+phases[h.status])
    }
    el('History').value=r?.id||'';
    const resume=!!r&&!active&&state!=='DONE';
    show('Start',!active&&(!resume||state==='PARTIAL'||state==='ERROR'));
    show('Pause',state==='RUNNING');show('Stop',state==='RUNNING');show('Resume',resume);show('Network',resume||!el('Start').hidden);if(r&&el('Network').dataset.ready!==r.id){let opts=JSON.parse(r.settings);el('Extra52').checked=false;el('Online').checked=opts.online;el('Dns').checked=opts.doh;el('Network').dataset.ready=r.id};
    el('Start').textContent=r?'Новая серия':'Проверить все 122';el('Start').classList.toggle('primary',!resume);
    for(const k of ['Start','Resume'])el(k).disabled=pending||x.busy;
    el('Export').disabled=!r;el('History').disabled=pending;
    for(const k of ['Pause','Stop'])el(k).disabled=pending;
    el('Dns').disabled=!el('Online').checked;
    profileMap();plot();grid()
 }
 async function refresh(){
   if(inFlight||pending||document.getElementById('real').hidden)return;
   const ticket=rev;inFlight=true;
   try{let y=await api('real'+(chosen?'?id='+encodeURIComponent(chosen):''));if(ticket!==rev)return;
       const first=!x;x=y;if(first)init();render();if(el('Error').dataset.net==='1'){err('');el('Error').dataset.net='0'}
   }catch(e){err('Нет ответа очереди. '+e.message);el('Error').dataset.net='1'}finally{inFlight=false}
 }
 async function act(a){
    if(pending)return;
    if(a==='start'&&x.run&&!confirm('Создать другую серию? Старую можно снова открыть в списке серий.'))return;
    rev++;pending=true;render();err('');
    try{
       const p=a==='start'?{action:a}:{action:a,id:x.run.id};
       if(a==='start'||a==='resume'){
          p.online=el('Online').checked;p.doh=p.online&&el('Dns').checked;if(p.online&&el('Extra52').checked)p.extra52=true
       }
       const result=await api('real',p);chosen=result.id
    }catch(e){err(e.message)}
    finally{pending=false;await refresh()}
 }
 for(let a of ['Start','Pause','Resume','Stop'])el(a).onclick=()=>act(a.toLowerCase());
 el('Export').onclick=()=>location.href='/api/real.zip?id='+encodeURIComponent(x.run.id);
 el('History').onchange=()=>{rev++;chosen=el('History').value;page=0;refresh()};
 el('Profile').onchange=()=>{page=0;let a=x.cells.find(r=>r.profile===el('Profile').value);if(a)el('Pair').value=key(a);profileMap();plot();grid()};
 el('Filter').onchange=el('Search').oninput=()=>{page=0;grid()};
 el('Back').onclick=()=>{page--;grid()};el('Next').onclick=()=>{page++;grid()};
 el('Pair').onchange=el('Metric').onchange=plot;
 el('Online').onchange=()=>el('Dns').disabled=!el('Online').checked;
 document.querySelector('[data-go=real]').addEventListener('click',refresh);
 refresh();setInterval(()=>{if(!x||x.busy||['RUNNING','STOPPING','PAUSING'].includes(x.run?.status)||chosen&&x.run?.id!==chosen||el('Error').dataset.net==='1')refresh()},850);
 setInterval(()=>{if(!x?.busy)refresh()},10000)
})();

'use strict';
(()=>{
 const ids=['getData','verifyData','probeData'];
 let posting=false,waiting=false,generation=0;
 const set=(key,text)=>{$(key).textContent=text};
 const el=(tag,text)=>{const a=document.createElement(tag);a.textContent=text;return a};
 const stages={REGISTRY_OK:'Реестр проверен · охват частичный',FILES:'Загрузка и проверка',PREPARE:'Подготовка фрагментов',PROBE:'Проверка кода',PARTIAL:'Частичный охват',ERROR:'Есть ошибки',INTERRUPTED:'Остановлено'};
 const problems={NO_LOCAL_FILE:'нет в кэше',CACHE_CONFLICT:'контрольная сумма неверна, файл оставлен без изменений',DIGEST_MISMATCH:'не совпала контрольная сумма',HTML_NOT_DATA:'источник выдал страницу вместо данных',DISK_SPACE:'недостаточно места',TLS_CERTIFICATE:'не удалось проверить сертификат'};
 function draw({info:s,running,last,available,python,missing}){
   const count=s.verified||0, ready=s.prepared||0;
   const pending=running||posting;
   const rows=s.profiles||[];
   const phase=(!pending && ['FILES','PREPARE','PROBE'].includes(s.phase))?'INTERRUPTED':s.phase;
   ids.forEach(id=>{$(id).disabled=pending||!available});
   $('probeData').disabled=!document.querySelector('[data-go="real"]');
   set('dataRuntime','Python '+python+' · 38 входных файлов и 1 пример · 3,68 ГБ · SHA-256');
   set('dataPhase',!available?'Нужен полный ZIP':pending?(stages[s.phase]||'Запуск'):(stages[phase]||'Готово к загрузке'));
   set('dataCount',count+' / 39');
   $('dlProgress').value=count;
   set('baseN',(s.base_profiles||0)+' / 41');
   set('readyN',ready+' / 34');
   set('cellsN',(s.supported||0)+' / 538');
   set('dataLead',pending?'Подготовка файлов':count===39?'Все файлы из реестра проверены':count?'Проверена часть файлов':'Локальное хранилище');
   const active=Object.entries(s.active||{}).map(([k,[v,t]])=>k+' '+(typeof v==='number'?Math.floor(100*v/t)+'%':t));
   let note='Проверьте условия использования источников. Кнопка получит недостающие файлы и проверит содержимое кэша.';
   if(!available)note='Распакуйте архив целиком. В родительской папке нужны scripts и checked.';
   else if(s.stale)note='Локальные файлы изменились. Нажмите «Проверить без сети».';
   else if(pending)note=active.join(' · ')||'Прогресс сохраняется. Можно закрыть страницу и вернуться позже.';
   else if(last===1||phase==='ERROR')note='Проверьте причины ниже и журнал. Повторный запуск использует исправные файлы.';
   else if(phase==='INTERRUPTED')note='Работа прервана. Нажмите «Скачать и проверить» для продолжения.';
   else if(s.probe===0)note='Технический повтор совпал с эталоном ноутбука. 486 успешных вызовов. Научная оценка не проводилась.';
   else if(s.probe===2)note='Проверка кода завершилась с различиями. Смотрите архив SEND_FILE в журнале. Это техническая проверка.';
   else if(count===39 && ready===34)note='Подготовлены фрагменты 34 профилей. Вкладка «Реальная серия» покажет результат по каждому методу.';
   else if(count===39 && !ready)note='Файлы проверены. Для подготовки фрагментов выберите Python с NumPy и нажмите «Проверить без сети».';
   else if(s.run)note='Найдено файлов в кэше — '+count+'. Для получения остальных нажмите «Скачать и проверить».';
   if(!pending && missing?.length)note+=' Для повторного расчёта моделей нужны '+missing.join(', ')+'. Загрузка файлов и проверка SHA-256 доступны.';
   set('dataMessage',note);
   set('dataReport',s.run?'Журнал — logs/'+s.run.replace(/_input$/,'')+'.log   ·   Отчёт — reports/'+s.run+'/status.json':'Каталог — data/mag_verified_cache');
   const errors=$('dataErrors');
   errors.replaceChildren();
   for(const f of s.files||[])if(f.error)errors.append(el('p',f.name+' — '+(problems[f.error]||f.error)));
   const list=$('dataList');
   list.replaceChildren();
   const ordered=rows.slice().sort((x,y)=>Number(Boolean(y.action))-Number(Boolean(x.action))||x.profile.localeCompare(y.profile));
   const phaseText={FILES_OK:'Файлы проверены',INCOMPLETE:'Файлы не проверены',NEEDS_COMPONENT:'Нужен компонент',NEEDS_SOURCE:'Нужен источник'};
   for(const r of ordered){
     let line=el('div','');line.className='dataRow';
     const desc=el('div','');
     desc.append(el('strong',r.profile+' · '+r.label));
     if(r.action)desc.append(el('p',r.action));
     if(r.missing)desc.append(el('p','Ожидаются '+r.missing));
     if(r.extra&&r.extra!=='MISSING')desc.append(el('p','Дополнение — '+r.extra));
     if(r.source?.startsWith('https://')){
       const a=el('a','Источник ↗');a.href=r.source;a.target='_blank';a.rel='noopener noreferrer';desc.append(a)
     }
     let state=r.sample==='ARRAYS_OK'?(r.action?'Фрагмент готов, нужен компонент':'Фрагмент готов'):r.sample!=='—'?r.sample:phaseText[r.state];
     const badge=el('span',state);badge.className=(r.action||!r.files_ok||!['—','ARRAYS_OK'].includes(r.sample))?'dWarn':'dOk';
     line.append(desc,badge,el('b',r.supported+' / '+r.cells));list.append(line);
   }
 }
 async function refreshData(){
   if(waiting||posting)return;
   waiting=true;const g=generation;
   try{const state=await api('datasets');if(g===generation)draw(state)}
   catch(e){set('dataMessage','Нет ответа сервера. Проверьте журнал запуска.');ids.forEach(id=>$(id).disabled=true)}
   finally{waiting=false}
 }
 function action(id,cmd){
   $(id).onclick=async()=>{
     if(posting)return;
     posting=true;generation++;ids.forEach(k=>$(k).disabled=true);
     set('dataPhase','Запуск');set('dataMessage','Python запускает отдельный процесс проверки.');
     try{await api('datasets',{action:cmd})}
     catch(err){set('dataMessage',err.message)}
     finally{posting=false;refreshData()}
   }
 }
 action('getData','fetch');action('verifyData','offline');$('probeData').addEventListener('click',()=>document.querySelector('[data-go="real"]')?.click());
 refreshData();setInterval(()=>{if(!$('datasets').hidden)refreshData()},2000);
})();

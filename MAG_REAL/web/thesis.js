'use strict';
(() => {
  const el = key => document.getElementById('v' + key);
  const sections = ['thesis', 'datasets', 'instructions'];
  let state = null, busy = false, connected = false;
  const runningStates = ['RUNNING', 'STOPPING', 'PAUSING'];
  const labels = {READY:'Готово к запуску', BLOCKED:'Запуск закрыт', RUNNING:'Исследование выполняется',
    PAUSING:'Сохранение перед паузой', PAUSED:'Исследование на паузе', STOPPING:'Сохранение перед остановкой',
    STOPPED:'Исследование остановлено', INTERRUPTED:'Требуется продолжение', ERROR:'Ошибка исследования', DONE:'Выпуск завершён'};
  function navigate(to) {
    if (!sections.includes(to)) return;
    sections.forEach(id => { document.getElementById(id).hidden = id !== to; });
    document.querySelectorAll('[data-go]').forEach(button => {
      const current = button.dataset.go === to;
      button.classList.toggle('on', current);
      if (current) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current');
    });
  }
  document.querySelectorAll('[data-go]').forEach(button => button.addEventListener('click', () => navigate(button.dataset.go)));
  async function api(body) {
    const options = body ? {method:'POST', headers:{'Content-Type':'application/json',
      'X-Mag':document.querySelector('[name=mag]').content}, body:JSON.stringify(body)} : {cache:'no-store'};
    const response = await fetch('/api/thesis', options);
    const result = await response.json();
    if (!response.ok) {
      const failure = Error(result.error || 'Ошибка сервера');
      failure.responseReceived = true;
      throw failure;
    }
    return result;
  }
  function error(message) { el('Error').textContent = message; el('Error').hidden = !message; }
  function disableActions() {
    ['Start','Resume','Pause','Stop','FullStart','FullResume','FullStop','InputStart','InputResume','InputStop'].forEach(id => {el(id).disabled = true;});
  }
  function render() {
    const s = state, admission = s.admission;
    if (!admission || admission.schema !== 1 || admission.goal !== 'FULL_SCIENTIFIC_STUDY') {
      disableActions(); throw Error('Требуется согласованное обновление сайта и сервера исследования.');
    }
    const scope = admission.scope, permitted = admission.gate.launch_allowed === true;
    [['Methods','methods'],['Combinations','combinations'],['Blocks','blocks'],['Operations','operations']].forEach(([id,key]) => {el(id).textContent = String(scope[key]);});
    const names = {A1:'MovieLens 1M', A2:'Online Retail II', A3:'MovieLens 20M', A3B:'MovieLens 1M', A3C:'Online Retail II'};
    const choice = el('Edition').value;
    const archived = ['A1','A2'].includes(choice);
    if (!archived) el('Edition').value = s.edition;
    const title = s.edition + ' · ' + names[s.edition];
    el('Title').textContent = s.state === 'DONE' ? s.edition + ' завершён' : title;
    el('Export').href = '/api/thesis.zip?edition=' + s.edition;
    el('Archive').hidden = !archived;
    el('StatusCard').hidden = archived;
    const completed = Object.values(s.archives).reduce((n,means) => n + Object.keys(means).length,0);
    el('Completed').textContent = 'Завершено по архивам A1 и A2 · ' + completed + ' / ' + scope.combinations + ' сочетаний · 6 уникальных методов';
    if (archived) {
      const past = Object.entries(s.archives[choice]);
      el('ArchiveTitle').textContent = choice + ' завершён · ' + names[choice];
      el('ArchiveScope').textContent = choice === 'A1' ? '4/4 сочетания · 19/19 операций · 85 пользователей' : '6/6 сочетаний · 29/29 операций · 1 348 пользователей';
      el('Interpretation').textContent = choice === 'A1' ? 'Все три интервала включают ноль. Превосходство и эквивалентность не установлены.' : 'На этом срезе OR интервалы разностей nDCG@10 для ItemKNN, iALS и EASE относительно MostPopular выше нуля. UserKNN и PureSVD разведочные.';
      el('DownloadPast').href = '/api/' + choice.toLowerCase() + '.zip';
      el('DownloadPast').textContent = 'Скачать результаты ' + choice + ' в ZIP';
      el('Means').replaceChildren();
      for (const [name, scores] of past) {
        const row = document.createElement('tr');
        for (const value of [name, scores['nDCG@10'].toFixed(6), scores['Recall@10'].toFixed(6)]) {
          const cell = document.createElement(value === name ? 'th' : 'td');
          cell.textContent = value; row.append(cell);
        }
        el('Means').append(row);
      }
    }
    el('State').textContent = s.state === 'BLOCKED' ? 'Подготовка выпуска' : labels[s.state] || s.state;
    el('State').dataset.ready = String(permitted); el('StatusCard').dataset.ready = String(permitted);
    const methods = admission.release?.methods || [];
    const release = s.release_id || 'Выпуск не загружен';
    el('Why').textContent = [release, methods.join(', ')].join(' · ');
    el('Metrics').textContent = 'Проверено конфигураций на валидации — ' + (s.validation_metrics || 0) +
      (s.final_metrics ? '. Итоговые метрики доступны в ZIP.' : '. Итоговых метрик пока нет.');
    el('ReleaseData').textContent = title + ' · ' + (s.native?.status || 'Ожидание проверки');
    el('Deferred').textContent = 'За пределами A1, A2 и трёх очередей A3 остаётся ' + (scope.combinations - completed - 22) +
      ' сочетаний. Для них продолжаются разработка, регистрация протоколов и проверка данных. Подробности в project/SCIENTIFIC_MATRIX.json.';
    const who = {developer:'Следующее действие · разработчик', student:'Следующее действие · студент', owner:'Следующее действие · владелец'};
    el('NextActor').textContent = who[admission.next_action.actor] || 'Следующее действие';
    el('NextAction').textContent = admission.next_action.text; el('InstructionNow').textContent = admission.next_action.text;
    el('Progress').max = s.total; el('Progress').value = s.done;
    el('ProgressText').textContent = s.done + ' / ' + s.total;
    el('Qualification').textContent = 'Допуск на этом компьютере — ' + admission.gate.qualified + ' / ' + admission.gate.required + ' методов выпуска.';
    const phase = {split:'Подготовка', validation:'Выбор параметров', freeze:'Фиксация', predict:'Обучение и сохранение прогнозов', test:'Независимая оценка', analysis:'Анализ', report:'Отчёт'};
    const current = s.active ? s.active.split(' · ').slice(1).join(' · ') : '';
    el('Active').textContent = s.error || (s.pause_reason === 'SESSION_LIMIT' && 'Сеанс завершён по времени. Сохранена серия ' + s.id + '. Для следующего сеанса нажмите «Продолжить исследование».') || (s.id ? [phase[s.next_phase], current, 'Серия ' + s.id].filter(Boolean).join(' · ') : 'Научная серия ещё не запущена.');
    el('Blockers').replaceChildren();
    for (const blocker of admission.blockers || []) {const item = document.createElement('li'); item.textContent = blocker.message; el('Blockers').append(item);}
    el('Requirements').hidden = !(admission.blockers || []).length;
    const a = s.audit, f = s.full;
    const auditBusy = ['RUNNING','STOPPING'].includes(a.state), fullBusy = ['RUNNING','STOPPING'].includes(f.state);
    const operationBusy = runningStates.includes(s.state);
    el('Edition').disabled = operationBusy || auditBusy || fullBusy || busy;
    el('Hours').disabled = operationBusy || !permitted;
    el('Start').hidden = !!s.id;
    el('Start').disabled = archived || busy || !connected || !permitted || s.state !== 'READY' || auditBusy || fullBusy;
    el('Resume').hidden = !['STOPPED','PAUSED','INTERRUPTED','ERROR'].includes(s.state);
    el('Resume').disabled = archived || busy || !connected || !permitted || auditBusy || fullBusy;
    ['Pause','Stop'].forEach(id => {el(id).hidden = s.state !== 'RUNNING'; el(id).disabled = busy || !connected || s.state !== 'RUNNING';});
    const fullLabels = {IDLE:'Архивы в этом запуске ещё не проверены', RUNNING:'Подготовка входов', STOPPING:'Сохранение перед остановкой',
      STOPPED:'Подготовка остановлена', INTERRUPTED:'Подготовка была прервана', ERROR:'Ошибка подготовки', INVALID:'Сводка требует проверки', PARTIAL:'Есть входы, требующие проверки', DONE:'Архивы проверены'};
    const phaseLabels = {OPEN:'Поиск файла', DOWNLOAD:'Получение архива', SHA256:'Проверка контрольной суммы', LOGS:'Чтение входов'};
    el('FullText').textContent = (fullLabels[f.state] || f.state) + (fullBusy ? ' · ' + (f.profile || '') + ' · ' + (phaseLabels[f.phase] || '') : ' · обеспечено ' + f.ok + ' из 35 сочетаний') + (f.error ? ' · ' + f.error : '');
    el('FullMeter').max = fullBusy ? f.size || 1 : 35; el('FullMeter').value = fullBusy ? f.current : f.ok;
    el('FullProfiles').replaceChildren();
    for (const [code,name] of Object.entries({IC:'Instacart', AV:'Avazu', CR:'Criteo', MP:'Spotify MPD', KS:'KuaiRand-Pure'})) {
      const box = document.createElement('div'), title = document.createElement('strong'), detail = document.createElement('span');
      title.textContent = name; detail.textContent = f.files[code] === 'OK' ? 'Архив проверен' : f.files[code] || 'Нет текущей отметки проверки';
      box.append(title, detail); el('FullProfiles').append(box);
    }
    el('FullStart').disabled = busy || !connected || fullBusy || auditBusy || operationBusy;
    el('FullResume').hidden = !['STOPPED','PARTIAL','INTERRUPTED','ERROR'].includes(f.state);
    el('FullResume').disabled = busy || !connected || fullBusy || auditBusy || operationBusy;
    el('FullStop').hidden = f.state !== 'RUNNING'; el('FullStop').disabled = busy || !connected || f.state !== 'RUNNING';
    el('FullSave').hidden = fullBusy || !f.id;
    const inputLabels = {IDLE:'Проверка ещё не запускалась', RUNNING:'Идёт проверка', STOPPING:'Сохранение перед остановкой', STOPPED:'Проверка остановлена',
      INTERRUPTED:'Проверка была прервана', DONE:'Файлы сверены', PARTIAL:'Некоторые файлы требуют проверки', INVALID:'Сводка требует проверки', ERROR:'Ошибка проверки'};
    el('InputText').textContent = (inputLabels[a.state] || a.state) + ' · файлов ' + a.done + ' из ' + a.total + (a.error ? ' · ' + a.error : '');
    el('InputMeter').max = a.total || 1; el('InputMeter').value = a.done;
    el('InputStart').disabled = busy || !connected || auditBusy || fullBusy || operationBusy;
    el('InputResume').hidden = !['STOPPED','ERROR','INTERRUPTED'].includes(a.state);
    el('InputResume').disabled = busy || !connected || auditBusy || fullBusy || operationBusy;
    el('InputStop').hidden = a.state !== 'RUNNING'; el('InputStop').disabled = busy || !connected || a.state !== 'RUNNING';
    el('InputSave').hidden = auditBusy || !a.id;
  }
  async function refresh(command) {
    if (busy) return;
    let fresh = false;
    busy = true; disableActions(); el('Edition').disabled = true;
    try {
      if (command) { await api(command); error(''); }
      state = await api(); connected = true; fresh = true; error('');
      el('Connection').textContent = 'Python подключён'; el('Connection').dataset.online = 'true';
    } catch (failure) {
      connected = failure.responseReceived === true;
      error(failure.message || 'Нет связи с локальным сервером.');
      el('Connection').textContent = connected ? 'Python подключён' : 'Нет связи с Python';
      el('Connection').dataset.online = String(connected);
    } finally {
      busy = false;
      if (state) {try {render();} catch (failure) {disableActions(); error(failure.message);}}
      if (!connected || !fresh) disableActions();
    }
  }
  ['Start','Resume','Pause','Stop'].forEach(id => el(id).addEventListener('click', () => {
    if (state && !el(id).disabled) {
      const command = {action:id.toLowerCase(), id:state.id, edition:state.edition};
      if (id === 'Start' || id === 'Resume') command.hours = Number(el('Hours').value || '12');
      void refresh(command);
    }
  }));
  for (const [prefix,key] of [['Full','full'],['Input','audit']]) {
    ['Start','Resume','Stop'].forEach(id => el(prefix + id).addEventListener('click', () => {
      if (state && !el(prefix + id).disabled) void refresh({[key]:id.toLowerCase(), id:state[key].id});
    }));
  }
  el('Edition').addEventListener('change', () => {
    const next = el('Edition').value;
    if (!state || busy) return;
    if (next === 'A1' || next === 'A2' || next === state.edition) {void refresh(); return;}
    el('Title').textContent = 'Проверка ' + next + '…';
    void refresh({select:next});
  });
  el('Refresh').addEventListener('click', () => {void refresh();});
  navigate('thesis'); void refresh(); setInterval(() => {void refresh();}, 2500);
})();

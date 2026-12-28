'use strict';
/* UI for the bounded calibration controller. This panel never changes scientific admission. */
(() => {
  const root = document.getElementById('pilot');
  if (!root) return;
  const el = key => document.getElementById('p' + key);
  const put = (key, value) => { el(key).textContent = value; };
  const visible = (key, yes) => { el(key).hidden = !yes; };
  const node = (tag, value, className) => {
    const item = document.createElement(tag);
    if (value !== undefined) item.textContent = value;
    if (className) item.className = className;
    return item;
  };
  const str = value => value == null ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value);
  const number = (value, fallback = 0) => Number.isFinite(Number(value)) ? Number(value) : fallback;
  const count = value => Math.max(0, Math.floor(number(value)));
  const activeStates = new Set(['RUNNING', 'STOPPING']);
  const startStates = new Set(['IDLE', 'ALL_COMPLETE']);
  const labels = {
    IDLE: 'Готово к запуску', READY: 'Готово к запуску', RUNNING: 'Выполняется',
    STOPPING: 'Сохранение и остановка', STOPPED: 'Остановлено', ALL_COMPLETE: 'Все задания выполнены',
    PART_COMPLETE: 'Выбранные части завершены', INTERRUPTED: 'Запуск прерван', ERROR: 'Ошибка',
    INVALID: 'Запись требует проверки', TIMEOUT: 'Лимит времени', RESOURCE_LIMIT: 'Лимит ресурсов', FAILED: 'Сбой',
    WAIT: 'В очереди', PENDING: 'В очереди', OK: 'Готово', COMPLETE: 'Готово',
    BLOCKED: 'Нужны входные данные', MISSING: 'Нет файла', SKIPPED: 'Пропущено',
    DOWNLOAD: 'Загрузка', DOWNLOADING: 'Загрузка', SHA256: 'Проверка файла', VERIFIED: 'Файл проверен', LOCAL: 'Файл на компьютере'
  };
  const tone = status => ['ALL_COMPLETE', 'OK', 'COMPLETE', 'VERIFIED', 'LOCAL'].includes(status) ? 'good' :
    ['ERROR', 'INVALID', 'FAILED'].includes(status) ? 'bad' :
    ['STOPPING', 'STOPPED', 'INTERRUPTED', 'PART_COMPLETE', 'BLOCKED', 'MISSING', 'SKIPPED', 'TIMEOUT', 'RESOURCE_LIMIT'].includes(status) ? 'hold' :
    ['STARTING', 'RUNNING', 'DOWNLOAD', 'DOWNLOADING', 'SHA256'].includes(status) ? 'running' : '';
  const clock = value => {
    if (value == null || !Number.isFinite(Number(value))) return '—';
    const seconds = count(value);
    return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
      .map(x => String(x).padStart(2, '0')).join(':');
  };
  const duration = hours => {
    const minutes = Math.round(hours * 60), h = Math.floor(minutes / 60), m = minutes % 60;
    return [h ? h + ' ч' : '', m ? m + ' мин' : ''].filter(Boolean).join(' ') || '0 мин';
  };
  const record = value => value && typeof value === 'object' && !Array.isArray(value) ? value : {name: str(value)};
  const title = value => [value.name || value.label || value.method || value.code || value.id || 'Шаг', value.profile]
    .filter(Boolean).map(str).join(' · ');
  const badge = status => {
    const result = node('span', labels[status] || str(status) || 'Ожидание', 'pbadge');
    result.dataset.tone = tone(status);
    return result;
  };
  let state = null, pending = false, synchronizing = false, inFlight = false, refreshQueued = false, exporting = false;
  let revision = 0, settingsId = null, dirty = false, networkError = '', actionError = '';

  function settings(announce = false) {
    const hours = el('Hours').valueAsNumber, parts = el('Parts').valueAsNumber;
    let message = '', field = '';
    if (!Number.isFinite(hours) || hours < 1 || hours > 12) {
      message = 'Укажите длительность одной части от 1 до 12 часов.'; field = 'Hours';
    } else if (!Number.isInteger(parts) || parts < 1 || parts > 12) {
      message = 'Укажите целое число частей от 1 до 12.'; field = 'Parts';
    }
    put('Budget', message ? 'Проверьте параметры времени и числа частей.' : 'Всего запланировано: до ' + duration(hours * parts));
    if (announce || !message) {
      put('SettingsError', message); visible('SettingsError', !!message);
      el('Hours').setAttribute('aria-invalid', String(field === 'Hours'));
      el('Parts').setAttribute('aria-invalid', String(field === 'Parts'));
    }
    if (message && announce) el(field).focus();
    return message ? null : {hours, parts};
  }

  function rows() {
    const jobs = Array.isArray(state?.jobs) ? state.jobs : [];
    visible('JobsEmpty', !jobs.length); visible('JobsTable', !!jobs.length);
    put('JobsSummary', jobs.length ? 'Операций в журнале: ' + jobs.length : 'Шагов пока нет');
    el('JobsRows').replaceChildren(...jobs.map((value, index) => {
      const job = record(value), row = node('tr'), statusCell = node('td');
      statusCell.append(badge(job.status || job.state));
      let detail = str(job.detail || job.error || '');
      if (number(job.total) > 0) detail = [count(job.done) + ' / ' + count(job.total), detail].filter(Boolean).join(' · ');
      row.append(node('td', index + 1), node('td', title(job)), statusCell,
        node('td', clock(job.elapsed_seconds)), node('td', detail || '—'));
      return row;
    }));
    const sources = Array.isArray(state?.sources) ? state.sources : [];
    put('SourcesCount', sources.length ? '· ' + sources.length : ''); visible('SourcesEmpty', !sources.length);
    el('Sources').replaceChildren(...sources.map(value => {
      const source = record(value), item = node('div', undefined, 'psource');
      item.append(node('strong', title(source)), badge(source.status || source.state));
      if (source.detail || source.error) item.append(node('p', str(source.detail || source.error)));
      return item;
    }));
  }

  function render() {
    const code = str(state?.state), running = activeStates.has(code), id = str(state?.id);
    const connected = !!state && !networkError;
    put('Connection', networkError ? 'Нет связи с сервером' : state ? 'Локальный сервер подключён' : 'Подключение к серверу');
    el('Connection').dataset.state = networkError ? 'offline' : state ? 'online' : '';
    const error = actionError || networkError || str(state?.error);
    put('Error', error); visible('Error', !!error);
    el('Settings').disabled = pending || synchronizing || running || !state;
    el('Start').disabled = pending || synchronizing || !connected || !startStates.has(code);
    put('Start', id ? 'Новый запуск' : 'Начать расчёт');
    el('Start').classList.toggle('pprimary', !state?.can_resume);
    visible('Start', !running && (!state || startStates.has(code)));
    visible('Resume', !!state?.can_resume && !running && !!id);
    el('Resume').disabled = pending || synchronizing || !connected || !state?.can_resume || running || !id;
    visible('Stop', running);
    el('Stop').disabled = pending || code === 'STOPPING' || !id;
    put('Stop', code === 'STOPPING' ? 'Сохраняется…' : 'Остановить');
    el('Refresh').disabled = pending || inFlight;
    el('Export').disabled = exporting || pending || synchronizing || running || !id || state?.report_ready !== true;
    put('Export', exporting ? 'Подготовка ZIP…' : 'Скачать журналы ZIP');
    put('StatusTitle', state ? labels[code] || code : 'Получение состояния');
    put('State', state ? labels[code] || code : 'Ожидание'); el('State').dataset.tone = tone(code);
    const parts = Math.max(1, count(state?.parts_requested) || count(el('Parts').value)), finished = count(state?.parts_completed);
    put('PartsCount', finished + ' / ' + parts);
    el('PartsMeter').max = parts; el('PartsMeter').value = Math.min(finished, parts);
    const done = count(state?.done), total = count(state?.total);
    put('JobsCount', total ? done + ' / ' + total : 'Ожидают запуска');
    el('JobsMeter').max = total || 1; el('JobsMeter').value = Math.min(done, total);
    put('Elapsed', clock(state?.elapsed_seconds ?? 0));
    put('Remaining', running ? clock(state?.remaining_seconds) : '—');
    const current = state?.active;
    let activity = typeof current === 'object' && current ? title(current) : typeof current === 'boolean' ? '' : str(current);
    if (code === 'STOPPING') activity = 'Останавливаемся и сохраняем результаты. Дождитесь готовности архива.';
    else if (!activity) activity = running ? 'Выполняется текущая операция.' : state?.can_resume ?
      'Сохранённый план можно продолжить с выбранными параметрами. Завершённые задания будут пропущены.' : code === 'ALL_COMPLETE' ?
      'План выполнен. Скачайте журнал перед выбором следующего запуска.' : state && !startStates.has(code) ?
      'Запуск сейчас недоступен. Проверьте состояние и сообщение сервера.' : state ?
      'Выберите параметры и нажмите «Начать расчёт».' : 'Настройки и состояние появятся после подключения к локальному серверу.';
    put('Active', activity);
    put('RunId', id || 'пока не создан');
    put('Hardware', str(state?.hardware?.declared) || 'i7-8750H · 16GB · GTX1060 6GB · Win11');
    put('ExportNote', state?.report_ready === true && !running ?
      'Журнал сохранён. Скачайте ZIP и передайте владельцу проекта.' :
      'Архив будет доступен после остановки или завершения. Отправьте его владельцу проекта.');
    rows();
  }

  async function refresh(force = false) {
    if (!force && (root.hidden || document.hidden)) return;
    if (inFlight || pending) { refreshQueued = true; return; }
    inFlight = true;
    const ticket = revision;
    render();
    try {
      const result = await api('pilot');
      if (ticket !== revision) return;
      if (!result || typeof result !== 'object' || Array.isArray(result) || typeof result.state !== 'string') {
        throw Error('Некорректный ответ контроллера калибровки.');
      }
      state = result; networkError = ''; synchronizing = false;
      const id = str(state.id);
      if (activeStates.has(state.state) || (settingsId !== id && !dirty)) {
        if (number(state.hours_per_part) >= 1 && number(state.hours_per_part) <= 12) el('Hours').value = state.hours_per_part;
        if (count(state.parts_requested) >= 1 && count(state.parts_requested) <= 12) el('Parts').value = state.parts_requested;
        settingsId = id; dirty = false; settings();
      }
    } catch (error) {
      if (ticket === revision) networkError = 'Не удалось получить состояние. Проверьте, что MAG открыт на этом компьютере. ' + str(error.message);
    } finally {
      inFlight = false; render();
      if (refreshQueued && !pending) { refreshQueued = false; void refresh(true); }
    }
  }

  async function act(action) {
    if (pending || !state) return;
    const currentId = str(state.id), running = activeStates.has(state.state);
    if (action === 'stop' && (!running || state.state === 'STOPPING' || !currentId)) return;
    if (action !== 'stop' && (running || networkError || synchronizing)) return;
    if (action === 'start' && !startStates.has(state.state)) return;
    if (action === 'resume' && (!state.can_resume || !currentId)) return;
    const values = action === 'stop' ? null : settings(true);
    if (action !== 'stop' && !values) return;
    const body = action === 'stop' ? {action, id: currentId} :
      {action, hours: values.hours, parts: values.parts, id: currentId};
    pending = true; synchronizing = true; revision++; actionError = ''; render();
    try {
      await api('pilot', body);
      dirty = false; settingsId = null;
    } catch (error) {
      actionError = 'Действие не подтверждено сервером. ' + str(error.message);
    } finally {
      pending = false;
      await refresh(true);
      render();
    }
  }

  async function exportLogs() {
    if (exporting || !state?.id || state.report_ready !== true || activeStates.has(state.state)) return;
    const id = str(state.id);
    exporting = true; actionError = ''; render();
    try {
      const response = await fetch('/api/pilot.zip?id=' + encodeURIComponent(id), {cache: 'no-store'});
      if (!response.ok) {
        let detail = 'HTTP ' + response.status;
        try { const result = await response.json(); detail = str(result.error) || detail; } catch (_) { /* Non-JSON error. */ }
        throw Error(detail);
      }
      const kind = (response.headers.get('Content-Type') || '').toLowerCase();
      if (!kind.includes('application/zip') && !kind.includes('application/octet-stream') && !kind.includes('application/x-zip')) {
        throw Error('Сервер не вернул ZIP-архив.');
      }
      const blob = await response.blob();
      if (!blob.size) throw Error('Получен пустой архив.');
      const url = URL.createObjectURL(blob), link = node('a');
      link.href = url; link.download = 'MAG_pilot_' + id.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 100) + '.zip';
      link.hidden = true; root.append(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (error) {
      actionError = 'Не удалось скачать журнал. ' + str(error.message);
    } finally {
      exporting = false; render();
    }
  }

  el('Form').addEventListener('submit', event => { event.preventDefault(); void act('start'); });
  el('Resume').addEventListener('click', () => { void act('resume'); });
  el('Stop').addEventListener('click', () => { void act('stop'); });
  el('Refresh').addEventListener('click', () => { void refresh(true); });
  el('Export').addEventListener('click', () => { void exportLogs(); });
  for (const key of ['Hours', 'Parts']) el(key).addEventListener('input', () => { dirty = true; settings(); });
  document.querySelector('[data-go="pilot"]')?.addEventListener('click', () => { void refresh(true); });
  settings(); void refresh();
  setInterval(() => { void refresh(); }, 2000);
})();

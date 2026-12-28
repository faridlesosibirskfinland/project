#!/usr/bin/env python3
"""Exercise the shipped pilot HTML/JS in Chromium with isolated HTTP fixtures.

No controller, data loader, method or scientific series is started. The mock
HTTP endpoints test UI request fields, state transitions and ZIP download.
Uses an already installed Playwright and Chromium; never installs dependencies.
Run from the project root: python -I -X utf8 -B scripts/check_pilot_ui.py
"""
from __future__ import annotations

import contextlib
import argparse
import base64
from datetime import datetime, timezone
import io
import json
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import re
import sys
import subprocess
import tempfile
import traceback
from urllib.parse import parse_qs, urlparse
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "MAG_REAL" / "web"
ORIGIN = "http://mag-pilot-ui.test"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Tee:
    def __init__(self, screen, receipt):
        self.screen, self.receipt = screen, receipt

    def write(self, text):
        self.screen.write(text)
        self.receipt.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.screen.flush()
        self.receipt.flush()


def idle():
    return {
        "state": "IDLE", "id": "", "error": "", "parts_requested": 1,
        "parts_completed": 0, "hours_per_part": 1.5, "done": 0, "total": 0,
        "active": "", "elapsed_seconds": 0, "remaining_seconds": None,
        "can_resume": False, "report_ready": False,
        "hardware": {"declared": "i7-8750H · 16GB · GTX1060 6GB · Win11"},
        "sources": [], "jobs": [],
    }


API_SHIM = r"""
window.__uiInjected = false;
const api = async (path, payload) => {
  const response = await fetch('/api/' + path, payload ? {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Mag': 'fixture-token'},
    body: JSON.stringify(payload)
  } : {cache: 'no-store'});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'Ошибка сервера');
  return result;
};
"""


class Fixture:
    def __init__(self, page):
        self.page = page
        self.state = idle()
        self.posts = []
        self.exports = []
        self.js_errors = []
        self.fail_get = 0
        self.malformed_get = 0
        self.post_error = None
        self.export_error = None
        self.first_finished = False
        self.hold_next_get = False
        self.held = None
        self.next_id = "pilot_fixture_20261228"
        fragment = (WEB / "pilot.html").read_text(encoding="utf-8")
        self.html = (
            '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<link rel="stylesheet" href="/style.css"><title>MAG UI fixture</title></head>'
            '<body><main class="wrap" style="padding-top:28px">' + fragment + '</main>'
            '<script>' + API_SHIM + '</script><script src="/pilot.js"></script></body></html>'
        )
        self.zip_bytes = io.BytesIO()
        with zipfile.ZipFile(self.zip_bytes, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("summary.json", '{"kind":"UI_FIXTURE","scientific_run":false}\n')
            archive.writestr("events.jsonl", '{"event":"STOPPED","fixture":true}\n')
        page.on("pageerror", lambda error: self.js_errors.append(str(error)))
        page.route(ORIGIN + "/**", self.route)

    @staticmethod
    def answer(route, value, status=200):
        route.fulfill(status=status, content_type="application/json; charset=utf-8",
                      body=json.dumps(value, ensure_ascii=False))

    def route(self, route):
        request = route.request
        url = urlparse(request.url)
        if url.path == "/":
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=self.html)
        elif url.path == "/style.css":
            route.fulfill(status=200, content_type="text/css; charset=utf-8",
                          body=(ROOT / "MAG_Handoff/web/style.css").read_text(encoding="utf-8"))
        elif url.path == "/pilot.js":
            route.fulfill(status=200, content_type="text/javascript; charset=utf-8",
                          body=(WEB / "pilot.js").read_text(encoding="utf-8"))
        elif url.path == "/api/pilot.zip":
            self.exports.append(parse_qs(url.query).get("id", []))
            if self.export_error:
                self.answer(route, {"error": self.export_error}, 503)
            elif not self.state["report_ready"]:
                self.answer(route, {"error": "Журнал ещё сохраняется"}, 409)
            else:
                route.fulfill(status=200, content_type="application/zip",
                              headers={"Content-Disposition": 'attachment; filename="pilot.zip"'},
                              body=self.zip_bytes.getvalue())
        elif url.path == "/api/pilot" and request.method == "GET":
            if self.fail_get:
                self.fail_get -= 1
                route.abort("failed")
            elif self.malformed_get:
                self.malformed_get -= 1
                self.answer(route, [])
            elif self.hold_next_get:
                self.hold_next_get = False
                self.held = (route, json.loads(json.dumps(self.state)))
            else:
                self.answer(route, self.state)
        elif url.path == "/api/pilot" and request.method == "POST":
            payload = json.loads(request.post_data or "{}")
            self.posts.append(payload)
            if self.post_error:
                self.answer(route, {"error": self.post_error}, 409)
                return
            if payload.get("id") != self.state["id"]:
                self.answer(route, {"error": "Обновите страницу расчёта."}, 409)
                return
            action = payload.get("action")
            if action == "start" and not self.first_finished and payload["hours"] * payload["parts"] > 2:
                self.answer(route, {"error": "Первый запуск: суммарно не более 2 часов."}, 409)
                return
            if action in ("start", "resume"):
                if action == "start":
                    self.state = idle()
                    self.state["id"] = self.next_id
                self.state.update(
                    state="RUNNING", hours_per_part=payload["hours"], parts_requested=payload["parts"],
                    can_resume=False, report_ready=False, total=4, elapsed_seconds=3,
                    remaining_seconds=int(payload["hours"] * payload["parts"] * 3600 - 3),
                    active="Измерение скорости и проверка восстановления",
                )
            elif action == "stop":
                self.state.update(state="STOPPING", can_resume=False, report_ready=False)
            else:
                self.answer(route, {"error": "Неверное действие"}, 400)
                return
            self.answer(route, {"id": self.state["id"]})
        else:
            raise AssertionError("Unexpected request: " + request.method + " " + request.url)

    def open(self, expect):
        self.page.goto(ORIGIN)
        expect(self.page.locator("#pConnection")).to_have_text("Локальный сервер подключён")
        expect(self.page.locator("#pStart")).to_be_enabled()

    def refresh(self, expect):
        expect(self.page.locator("#pRefresh")).to_be_enabled()
        self.page.locator("#pRefresh").click()

    def finish(self, state="STOPPED"):
        self.state.update(state=state, active="", report_ready=True, can_resume=state != "ALL_COMPLETE")
        self.first_finished = True

    def release(self):
        require(self.held is not None, "no held HTTP request")
        route, snapshot = self.held
        self.held = None
        self.answer(route, snapshot)


@contextlib.contextmanager
def fixture(browser, expect, **options):
    page = browser.new_page(viewport=options.pop("viewport", {"width": 1360, "height": 1100}),
                            locale="ru-RU", **options)
    page.set_default_timeout(5000)
    server = Fixture(page)
    try:
        server.open(expect)
        yield page, server
        require(not server.js_errors, "JavaScript errors: " + repr(server.js_errors))
    finally:
        if server.held:
            server.release()
        page.close()


def boot_and_scope(browser, expect):
    with fixture(browser, expect) as (page, server):
        expect(page.locator("#pHours")).to_have_value("1.5")
        expect(page.locator("#pParts")).to_have_value("1")
        expect(page.locator("#pBudget")).to_have_text("Всего запланировано: до 1 ч 30 мин")
        expect(page.locator("#pExport")).to_be_disabled()
        expect(page.locator("#pResume")).to_be_hidden()
        expect(page.locator("#pStop")).to_be_hidden()
        notice = page.locator(".pnotice").inner_text()
        require(all(name in notice for name in ("MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF", "ML1", "ML20")),
                "registered methods or datasets absent")
        require("122" in page.locator(".pfootnote").inner_text(), "full study boundary absent")
        require(not server.posts, "opening UI started a job")
        require(page.evaluate("""() => [...document.querySelectorAll('#pilot [id]')]
          .every(node => node.id.startsWith('p'))"""), "unscoped element ID")
        require(page.evaluate("""() => {
          const selectors = [];
          function walk(rules) { for (const rule of rules) {
            if (rule.selectorText) selectors.push(rule.selectorText);
            if (rule.cssRules) walk(rule.cssRules);
          }}
          walk(document.querySelector('#pilot style').sheet.cssRules);
          return selectors.length > 10 && selectors.every(value => value.split(',')
            .every(selector => selector.trim().startsWith('#pilot')));
        }"""), "CSS leaks outside #pilot")


def invalid_settings(browser, expect):
    with fixture(browser, expect) as (page, server):
        for hours, parts, field in [("", "1", "Hours"), ("0.9", "1", "Hours"),
                                    ("12.1", "1", "Hours"), ("1.5", "1.5", "Parts"),
                                    ("1.5", "0", "Parts"), ("1.5", "13", "Parts")]:
            page.locator("#pHours").fill(hours)
            page.locator("#pParts").fill(parts)
            page.locator("#pStart").click()
            expect(page.locator("#pSettingsError")).to_be_visible()
            expect(page.locator("#p" + field)).to_have_attribute("aria-invalid", "true")
            require(not server.posts, "invalid UI parameters reached backend")
        page.locator("#pHours").fill("1.25")
        page.locator("#pParts").fill("1")
        page.locator("#pStart").click()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        require(server.posts == [{"action": "start", "hours": 1.25, "parts": 1, "id": ""}],
                "fractional hours request changed")


def real_js_progress_and_text(browser, expect, preview):
    with fixture(browser, expect) as (page, server):
        page.locator("#pStart").click()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        require(server.posts == [{"action": "start", "hours": 1.5, "parts": 1, "id": ""}],
                "default start contract differs")
        server.state.update(parts_requested=3, parts_completed=1, done=3, total=8,
                            elapsed_seconds=3661, remaining_seconds=91,
                            active="Потоковое чтение входного файла", report_ready=True,
                            jobs=[{"name": "Проверка файла", "profile": "AV", "status": "OK", "elapsed_seconds": 61,
                                   "detail": "Контроль чтения завершён"},
                                  {"name": "Измерение обработки", "profile": "CR", "status": "RUNNING",
                                   "elapsed_seconds": 17, "done": 3, "total": 8, "detail": "Калибровочный фрагмент"}],
                            sources=[{"name": "Avazu", "profile": "AV", "status": "VERIFIED", "detail": "Файл найден"},
                                     {"name": "Criteo", "profile": "CR", "status": "READY", "detail": "Вход доступен"}])
        server.refresh(expect)
        expect(page.locator("#pPartsCount")).to_have_text("1 / 3")
        expect(page.locator("#pJobsCount")).to_have_text("3 / 8")
        expect(page.locator("#pElapsed")).to_have_text("01:01:01")
        expect(page.locator("#pRemaining")).to_have_text("00:01:31")
        expect(page.locator("#pParts")).to_have_value("3")
        expect(page.locator("#pHours")).to_be_disabled()
        expect(page.locator("#pExport")).to_be_disabled()
        expect(page.locator("#pJobsRows tr")).to_have_count(2)
        require(page.locator("#pPartsMeter").evaluate("node => [node.value, node.max]") == [1, 3],
                "part progress not based on API counters")
        require(page.locator("#pJobsMeter").evaluate("node => [node.value, node.max]") == [3, 8],
                "job progress not based on API counters")
        page.screenshot(path=str(preview), full_page=True)
        attack = '<img src=x onerror="window.__uiInjected=true">'
        server.state.update(active=attack, error=attack, hardware={"declared": attack},
                            jobs=[{"name": attack, "profile": attack, "status": attack, "detail": attack}],
                            sources=[{"name": attack, "status": attack, "detail": attack}])
        server.refresh(expect)
        expect(page.locator("#pHardware")).to_have_text(attack)
        expect(page.locator("#pError")).to_have_text(attack)
        require(attack in page.locator("#pJobsRows").inner_text(), "API job text lost")
        require(attack in page.locator("#pSources").inner_text(), "API source text lost")
        require(page.locator("#pilot img, #pilot script").count() == 0, "API text created markup")
        require(page.evaluate("window.__uiInjected") is False, "API text executed code")


def stop_resume_export(browser, expect):
    with fixture(browser, expect, accept_downloads=True) as (page, server):
        server.next_id = "pilot / alpha?part=1&x=2"
        page.locator("#pStart").click()
        expect(page.locator("#pStop")).to_be_enabled()
        run_id = server.state["id"]
        page.locator("#pStop").click()
        expect(page.locator("#pState")).to_have_text("Сохранение и остановка")
        expect(page.locator("#pStop")).to_be_disabled()
        expect(page.locator("#pExport")).to_be_disabled()
        require(server.posts[-1] == {"action": "stop", "id": run_id}, "stop contract differs")
        server.finish()
        server.state.update(done=2, total=4, elapsed_seconds=72)
        server.refresh(expect)
        expect(page.locator("#pResume")).to_be_enabled()
        expect(page.locator("#pExport")).to_be_enabled()
        with page.expect_download() as downloaded:
            page.locator("#pExport").click()
        download = downloaded.value
        with zipfile.ZipFile(download.path()) as archive:
            require(archive.testzip() is None, "downloaded ZIP is damaged")
            require(json.loads(archive.read("summary.json"))["scientific_run"] is False, "wrong ZIP fixture")
            require("events.jsonl" in archive.namelist(), "logs missing from ZIP")
        require(server.exports == [[run_id]], "export ID was not correctly URL encoded")
        require(download.suggested_filename.startswith("MAG_pilot_") and download.suggested_filename.endswith(".zip"),
                "download name missing")
        require(page.url == ORIGIN + "/", "export navigated away from controls")
        server.export_error = "Архив занят; повторите выгрузку."
        page.locator("#pExport").click()
        expect(page.locator("#pError")).to_contain_text(server.export_error)
        expect(page.locator("#pExport")).to_be_enabled()
        require(page.url == ORIGIN + "/", "failed export navigated away")
        page.locator("#pHours").fill("2")
        page.locator("#pParts").fill("2")
        page.locator("#pResume").click()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        require(server.posts[-1] == {"action": "resume", "hours": 2, "parts": 2, "id": run_id},
                "resume lost settings or run identity")
        expect(page.locator("#pJobsCount")).to_have_text("2 / 4")
        expect(page.locator("#pExport")).to_be_disabled()
        server.finish("ALL_COMPLETE")
        server.state.update(parts_completed=2, done=4)
        server.refresh(expect)
        expect(page.locator("#pState")).to_have_text("Все задания выполнены")
        expect(page.locator("#pResume")).to_be_hidden()
        expect(page.locator("#pExport")).to_be_enabled()
        expect(page.locator("#pPartsCount")).to_have_text("2 / 2")
        expect(page.locator("#pStart")).to_be_enabled()
        page.locator("#pStart").click()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        require(server.posts[-1] == {"action": "start", "hours": 2, "parts": 2, "id": run_id},
                "new plan after ALL_COMPLETE must carry current ID")


def refusals_and_network(browser, expect):
    with fixture(browser, expect) as (page, server):
        page.locator("#pHours").fill("2")
        page.locator("#pParts").fill("2")
        page.locator("#pStart").click()
        expect(page.locator("#pError")).to_contain_text("Первый запуск: суммарно не более 2 часов.")
        expect(page.locator("#pStart")).to_be_enabled()
        expect(page.locator("#pHours")).to_have_value("2")
        expect(page.locator("#pParts")).to_have_value("2")
        require(len(server.posts) == 1 and server.state["state"] == "IDLE", "server refusal was ignored")
        server.first_finished = True
        page.locator("#pStart").click()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        server.finish()
        server.refresh(expect)
        expect(page.locator("#pResume")).to_be_enabled()
        page.locator("#pHours").fill("3.5")
        page.locator("#pParts").fill("3")
        server.fail_get = 1
        server.refresh(expect)
        expect(page.locator("#pConnection")).to_have_text("Нет связи с сервером")
        expect(page.locator("#pError")).to_contain_text("Не удалось получить состояние")
        expect(page.locator("#pStart")).to_be_disabled()
        expect(page.locator("#pResume")).to_be_disabled()
        server.refresh(expect)
        expect(page.locator("#pConnection")).to_have_text("Локальный сервер подключён")
        expect(page.locator("#pError")).to_be_hidden()
        expect(page.locator("#pHours")).to_have_value("3.5")
        expect(page.locator("#pParts")).to_have_value("3")
        server.malformed_get = 1
        server.refresh(expect)
        expect(page.locator("#pError")).to_contain_text("Некорректный ответ контроллера")
        server.refresh(expect)
        expect(page.locator("#pResume")).to_be_enabled()
        server.post_error = '<script>window.__uiInjected=true</script>'
        page.locator("#pResume").click()
        expect(page.locator("#pError")).to_contain_text(server.post_error)
        expect(page.locator("#pResume")).to_be_enabled()
        expect(page.locator("#pHours")).to_have_value("3.5")
        require(page.locator("#pilot script").count() == 0, "server refusal interpreted as HTML")


def stale_get_after_action(browser, expect):
    with fixture(browser, expect) as (page, server):
        server.hold_next_get = True
        server.refresh(expect)
        expect(page.locator("#pRefresh")).to_be_disabled()
        page.locator("#pStart").click()
        page.wait_for_function("document.getElementById('pStart').disabled")
        require(server.held is not None and len(server.posts) == 1, "race fixture did not hold old read")
        page.locator("#pForm").dispatch_event("submit")
        require(len(server.posts) == 1, "second action submitted before reconciliation")
        server.release()
        expect(page.locator("#pState")).to_have_text("Выполняется")
        expect(page.locator("#pStop")).to_be_enabled()
        expect(page.locator("#pStart")).to_be_hidden()
        require(server.state["id"] == server.next_id, "stale read changed the active run")


def mobile_and_unknown_state(browser, expect):
    with fixture(browser, expect, viewport={"width": 390, "height": 844}) as (page, server):
        require(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"),
                "page overflows the mobile viewport")
        require(page.locator("#pStart").bounding_box()["width"] >= 130, "mobile action too narrow")
        server.state.update(state="UNRECOGNIZED_STATE", can_resume=False)
        server.refresh(expect)
        expect(page.locator("#pState")).to_have_text("UNRECOGNIZED_STATE")
        expect(page.locator("#pStart")).to_be_disabled()
        require(not server.posts, "unknown state started a run")


class FragmentIds(HTMLParser):
    """Only the DOM properties used by pilot.js; this is not a browser renderer."""
    def __init__(self):
        super().__init__()
        self.stack, self.nodes = [], []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        identifier = attributes.get("id")
        if identifier:
            parent = next((item[1] for item in reversed(self.stack) if item[1]), None)
            self.nodes.append(dict(tag=tag, attributes=attributes, parent=parent))
        if tag not in {"input", "br", "hr", "img", "meta", "link"}:
            self.stack.append((tag, identifier))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                self.stack = self.stack[:index]
                break


DOM_CONTROLS = r"""
'use strict';
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const specs = __SPECS_JSON__;
const sourceFile = __SOURCE_FILE__;
const zip = Buffer.from(__ZIP_BASE64__, 'base64');
const source = fs.readFileSync(sourceFile, 'utf8');
const copy = value => JSON.parse(JSON.stringify(value));
const tick = () => new Promise(resolve => setImmediate(resolve));
async function until(predicate, label) {
  for (let n = 0; n < 60; n++) { if (predicate()) return; await tick(); }
  throw Error('Timed out: ' + label);
}
function initial() { return {
  state:'IDLE', id:'', error:'', parts_requested:1, parts_completed:0, hours_per_part:1.5,
  done:0, total:0, active:'', elapsed_seconds:0, remaining_seconds:null,
  can_resume:false, report_ready:false, hardware:{declared:'i7-8750H · 16GB · GTX1060 6GB · Win11'},
  sources:[], jobs:[]
}; }
async function app() {
  const a = {s:initial(), posts:[], downloads:[], exports:[], made:[], blobs:new Map(), timers:[],
    failGet:0, malformed:0, hold:false, held:null, firstFinished:false, postError:'', exportError:'',
    nextId:'11111111111111111111111111111111'};
  const ids = new Map();
  class Element {
    constructor(tag, attrs={}) {
      this.tagName=tag.toUpperCase(); this.attributes={...attrs}; this.id=attrs.id||'';
      this.hidden='hidden' in attrs; this.disabled='disabled' in attrs;
      this._value=attrs.value||''; this._text=''; this.children=[]; this.parent=null; this.dataset={}; this.events={};
      const classes=new Set((attrs.class||'').split(/\s+/).filter(Boolean));
      this.classList={toggle:(name,force)=>{if(force===undefined)force=!classes.has(name);force?classes.add(name):classes.delete(name);}};
      a.made.push(this);
    }
    get value(){ return this._value; }
    set value(value){ this._value=String(value); }
    get valueAsNumber(){ return this.value.trim()===''?NaN:Number(this.value); }
    get textContent(){ return this._text+this.children.map(child=>child.textContent).join(''); }
    set textContent(value){ this._text=value==null?'':String(value); this.children=[]; }
    set innerHTML(value){ throw Error('Markup assignment is forbidden in API rendering'); }
    append(...items){ for(const item of items){item.parent=this;this.children.push(item);} }
    replaceChildren(...items){ this._text=''; this.children=[]; this.append(...items); }
    remove(){ if(this.parent)this.parent.children=this.parent.children.filter(item=>item!==this); }
    setAttribute(key,value){ this.attributes[key]=String(value); }
    addEventListener(name,fn){ (this.events[name]??=[]).push(fn); }
    fire(name){ for(const fn of this.events[name]||[])fn({preventDefault(){}}); }
    focus(){ document.activeElement=this; }
    click(){ if(this.tagName==='A')a.downloads.push({href:this.href,name:this.download}); else this.fire('click'); }
  }
  for(const spec of specs){ const el=new Element(spec.tag,spec.attributes);ids.set(el.id,el); }
  for(const spec of specs){ if(spec.parent)ids.get(spec.parent).append(ids.get(spec.attributes.id)); }
  const document={hidden:false,activeElement:null,getElementById:id=>ids.get(id)||null,
    createElement:tag=>new Element(tag),querySelector:()=>null};
  a.el=key=>ids.get('p'+key);
  a.disabled=key=>{let el=a.el(key);while(el){if(el.disabled)return true;el=el.parent;}return false;};
  a.set=(key,value)=>{a.el(key).value=value;a.el(key).fire('input');};
  a.tap=key=>{
    assert(!a.el(key).hidden,'hidden action '+key);assert(!a.disabled(key),'disabled action '+key);
    if(key==='Start')a.el('Form').fire('submit'); else a.el(key).fire('click');
  };
  a.refresh=async()=>{await until(()=>!a.el('Refresh').disabled,'refresh available');a.tap('Refresh');await tick();await tick();};
  a.finish=(state='STOPPED')=>{Object.assign(a.s,{state,active:'',report_ready:true,can_resume:state!=='ALL_COMPLETE'});a.firstFinished=true;};
  const api=async(path,payload)=>{
    assert.equal(path,'pilot');
    if(!payload){
      if(a.failGet){a.failGet--;throw Error('Network fixture unavailable');}
      if(a.malformed){a.malformed--;return [];}
      if(a.hold){a.hold=false;const old=copy(a.s);return new Promise(resolve=>{a.held=()=>{a.held=null;resolve(old);};});}
      return copy(a.s);
    }
    const body=copy(payload);a.posts.push(body);
    assert.equal(body.id,a.s.id,'current ID required by controller');
    if(a.postError)throw Error(a.postError);
    if(body.action==='start'||body.action==='resume'){
      assert.deepEqual(Object.keys(body).sort(),['action','hours','id','parts']);
      if(!a.firstFinished&&body.hours*body.parts>2)throw Error('Первый запуск: суммарно не более двух часов.');
      if(body.action==='start'){a.s=initial();a.s.id=a.nextId;}
      Object.assign(a.s,{state:'RUNNING',hours_per_part:body.hours,parts_requested:body.parts,parts_completed:0,
        can_resume:false,report_ready:false,total:4,elapsed_seconds:3,remaining_seconds:5397,active:'Измерение скорости'});
    }else if(body.action==='stop'){
      assert.deepEqual(Object.keys(body).sort(),['action','id']);
      Object.assign(a.s,{state:'STOPPING',can_resume:false,report_ready:false});
    }else throw Error('Unknown action');
    return {id:a.s.id};
  };
  const fetch=async(url,options)=>{
    assert.equal(options.cache,'no-store');
    const parsed=new URL(url,'http://fixture.test');assert.equal(parsed.pathname,'/api/pilot.zip');
    a.exports.push(parsed.searchParams.get('id'));
    const fail=!!a.exportError;
    return {ok:!fail,status:fail?503:200,headers:{get:()=>fail?'application/json':'application/zip'},
      json:async()=>({error:a.exportError}),blob:async()=>new Blob([zip])};
  };
  const urls={createObjectURL:blob=>{const key='blob:fixture-'+a.blobs.size;a.blobs.set(key,blob);return key;},
    revokeObjectURL:key=>a.blobs.delete(key)};
  vm.runInNewContext(source,{document,api,fetch,URL:urls,setInterval:fn=>{a.poll=fn;},
    setTimeout:fn=>{a.timers.push(fn);}}, {filename:sourceFile});
  await until(()=>a.el('Connection').textContent==='Локальный сервер подключён','initial state');
  return a;
}
async function test(name,fn){await fn();console.log('PASS_DOM:',name);}
(async()=>{
  await test('defaults_and_registered_fragment',async()=>{
    const a=await app();assert.equal(a.el('Hours').value,'1.5');assert.equal(a.el('Parts').value,'1');
    assert.equal(a.el('Budget').textContent,'Всего запланировано: до 1 ч 30 мин');
    assert.equal(a.posts.length,0);assert(a.el('Export').disabled);assert(a.el('Resume').hidden);
    assert(!a.el('Start').disabled);assert(specs.every(s=>s.attributes.id.startsWith('p')));
  });
  await test('settings_validation_and_decimal_hours',async()=>{
    const a=await app();
    for(const [hours,parts,field] of [['','1','Hours'],['0.9','1','Hours'],['13','1','Hours'],['1.5','1.2','Parts'],['1.5','0','Parts'],['1.5','13','Parts']]){
      a.set('Hours',hours);a.set('Parts',parts);a.tap('Start');await tick();
      assert(!a.el('SettingsError').hidden);assert.equal(a.el(field).attributes['aria-invalid'],'true');assert.equal(a.posts.length,0);
    }
    a.set('Hours','1.25');a.set('Parts','1');a.tap('Start');await until(()=>a.el('State').textContent==='Выполняется','start');
    assert.deepEqual(a.posts,[{action:'start',hours:1.25,parts:1,id:''}]);
  });
  await test('progress_and_untrusted_text',async()=>{
    const a=await app();a.tap('Start');await until(()=>a.el('Stop').hidden===false,'running');
    Object.assign(a.s,{parts_requested:3,parts_completed:1,done:3,total:8,elapsed_seconds:3661,remaining_seconds:91,report_ready:true});
    await a.refresh();assert.equal(a.el('PartsCount').textContent,'1 / 3');assert.equal(a.el('JobsCount').textContent,'3 / 8');
    assert.equal(a.el('Elapsed').textContent,'01:01:01');assert.equal(a.el('Remaining').textContent,'00:01:31');
    assert.equal(a.el('Parts').value,'3');assert(a.disabled('Hours'));assert(a.el('Export').disabled);
    const attack='<img src=x onerror="alert(1)">';
    Object.assign(a.s,{active:attack,error:attack,hardware:{declared:attack},jobs:[{id:attack,status:attack,detail:attack}],sources:[{name:attack,status:attack,detail:attack}]});
    await a.refresh();assert.equal(a.el('Hardware').textContent,attack);assert.equal(a.el('Error').textContent,attack);
    assert(a.el('JobsRows').textContent.includes(attack));assert(a.el('Sources').textContent.includes(attack));
    assert(!a.made.some(node=>['IMG','SCRIPT'].includes(node.tagName)));
  });
  await test('stop_resume_zip_transport_and_new_plan_id',async()=>{
    const a=await app();a.tap('Start');await until(()=>!a.el('Stop').disabled,'start');const id=a.s.id;
    a.tap('Stop');await until(()=>a.el('State').textContent==='Сохранение и остановка','stopping');
    assert.deepEqual(a.posts.at(-1),{action:'stop',id});assert(a.el('Export').disabled);
    a.finish();Object.assign(a.s,{done:2,total:4});await a.refresh();assert(!a.el('Resume').disabled);assert(a.el('Start').hidden);
    a.s.id='pilot / alpha?part=1&x=2';await a.refresh();a.tap('Export');await until(()=>a.downloads.length===1,'download link');
    assert.equal(a.exports[0],a.s.id);assert(a.downloads[0].name.endsWith('.zip'));assert(a.downloads[0].name.startsWith('MAG_pilot_'));
    assert.equal(Buffer.from(await a.blobs.get(a.downloads[0].href).arrayBuffer()).toString('hex'),zip.toString('hex'));
    a.exportError='Архив занят';a.tap('Export');await until(()=>a.el('Error').textContent.includes('Архив занят'),'export error');
    assert(!a.el('Export').disabled);a.set('Hours','2');a.set('Parts','2');a.tap('Resume');
    await until(()=>a.el('State').textContent==='Выполняется','resume');
    assert.deepEqual(a.posts.at(-1),{action:'resume',hours:2,parts:2,id:a.s.id});assert.equal(a.el('JobsCount').textContent,'2 / 4');
    a.finish('ALL_COMPLETE');Object.assign(a.s,{done:4,parts_completed:2});await a.refresh();assert(a.el('Resume').hidden);assert(!a.el('Start').disabled);
    const old=a.s.id;a.tap('Start');await until(()=>a.el('State').textContent==='Выполняется','new plan');
    assert.deepEqual(a.posts.at(-1),{action:'start',hours:2,parts:2,id:old});
  });
  await test('server_refusal_network_and_malformed_response',async()=>{
    const a=await app();a.set('Hours','2');a.set('Parts','2');a.tap('Start');
    await until(()=>a.el('Error').textContent.includes('Первый запуск')&&!a.el('Start').disabled,'first budget refusal');
    assert.equal(a.el('Hours').value,'2');assert.equal(a.el('Parts').value,'2');assert.equal(a.s.state,'IDLE');
    a.firstFinished=true;a.tap('Start');await until(()=>a.el('State').textContent==='Выполняется','accepted');a.finish();await a.refresh();
    a.set('Hours','3.5');a.set('Parts','3');a.failGet=1;await a.refresh();assert.equal(a.el('Connection').textContent,'Нет связи с сервером');
    assert(a.el('Resume').disabled);await a.refresh();assert(!a.el('Resume').disabled);assert(a.el('Error').hidden);
    assert.equal(a.el('Hours').value,'3.5');assert.equal(a.el('Parts').value,'3');
    a.malformed=1;await a.refresh();assert(a.el('Error').textContent.includes('Некорректный ответ'));await a.refresh();
    a.postError='<script>alert(1)</script>';a.tap('Resume');await until(()=>a.el('Error').textContent.includes(a.postError),'post refusal');
    await until(()=>!a.el('Resume').disabled,'request reconciled');assert.equal(a.el('Hours').value,'3.5');
  });
  await test('stale_get_and_no_duplicate_action',async()=>{
    const a=await app();a.hold=true;a.tap('Refresh');await until(()=>a.held!==null,'held read');
    a.tap('Start');await tick();await tick();assert(a.el('Start').disabled);a.el('Form').fire('submit');await tick();
    assert.equal(a.posts.length,1);a.held();await until(()=>a.el('State').textContent==='Выполняется','reconcile');assert(a.el('Start').hidden);
  });
  await test('controller_terminal_states_and_status_labels',async()=>{
    const a=await app();a.tap('Start');await until(()=>!a.el('Stop').hidden,'start');
    for(const state of ['PART_COMPLETE','STOPPED','INTERRUPTED','ERROR']){
      a.finish(state);await a.refresh();assert(!a.el('Resume').hidden);assert(!a.el('Resume').disabled);assert(a.el('Start').hidden);assert(!a.el('Export').disabled);
    }
    a.s.jobs=['COMPLETE','PENDING','RUNNING','TIMEOUT','RESOURCE_LIMIT','INTERRUPTED','FAILED'].map(status=>({id:status,status}));
    a.s.sources=[{name:'ML1',status:'LOCAL'},{name:'ML20',status:'MISSING'}];await a.refresh();
    for(const text of ['Готово','В очереди','Выполняется','Лимит времени','Лимит ресурсов','Запуск прерван','Сбой'])assert(a.el('JobsRows').textContent.includes(text));
    assert(a.el('Sources').textContent.includes('Файл на компьютере'));
    Object.assign(a.s,{state:'INVALID',can_resume:false});await a.refresh();assert(a.el('Start').hidden);assert(a.el('Resume').hidden);
  });
  console.log('CONTROLS_DOM: 7 / 7');
  console.log('BOUNDARY: actual pilot.js in minimal DOM; no browser rendering, native clicks or browser download verified');
})().catch(error=>{console.error(error.stack||error);process.exitCode=1;});
"""


def run_dom_checks():
    """Explicit fallback; a DOM pass never means that browser tests passed."""
    node = shutil.which("node")
    require(node, "Node.js is not installed; no dependencies are installed by this check")
    html = (WEB / "pilot.html").read_text(encoding="utf-8")
    parser = FragmentIds()
    parser.feed(html)
    identifiers = [item["attributes"]["id"] for item in parser.nodes]
    require(len(identifiers) == len(set(identifiers)), "Duplicate HTML ID")
    require(all(identifier.startswith("p") for identifier in identifiers), "Unscoped HTML ID")
    require(all(name in html for name in ("MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF", "ML1", "ML20")),
            "Registered workload missing from HTML")
    require("CALIBRATION_FIRST" not in html, "Internal token leaked into prominent UI")
    css = html.split("<style>", 1)[1].split("</style>", 1)[0]
    selectors = [selector.strip() for selector in re.findall(r"([^{}]+)\{", css)]
    require(all(selector.startswith("@media") or all(part.strip().startswith("#pilot") for part in selector.split(","))
                for selector in selectors), "Unscoped CSS selector")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", '{"kind":"UI_FIXTURE","scientific_run":false}\n')
        archive.writestr("events.jsonl", '{"event":"STOPPED","fixture":true}\n')
    program = DOM_CONTROLS.replace("__SPECS_JSON__", json.dumps(parser.nodes, ensure_ascii=False))
    program = program.replace("__SOURCE_FILE__", json.dumps(str(WEB / "pilot.js")))
    program = program.replace("__ZIP_BASE64__", json.dumps(base64.b64encode(buffer.getvalue()).decode("ascii")))
    print("RUNTIME:", node)
    result = subprocess.run([node, "-"], input=program, text=True, encoding="utf-8", cwd=ROOT,
                            capture_output=True, timeout=30)
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    require(result.returncode == 0, "Minimal DOM controls failed, exit " + str(result.returncode))
    print("BROWSER_STATUS: NOT_RUN in this mode; run without --node-dom in an environment with Chromium")


def chrome_path():
    if os.environ.get("MAG_CHROME"):
        configured = Path(os.environ["MAG_CHROME"])
        require(configured.is_file(), "MAG_CHROME executable does not exist")
        return str(configured)
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if not base:
                continue
            for suffix in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                candidate = Path(base) / suffix
                if candidate.is_file():
                    return str(candidate)
    return None  # Playwright may already have its bundled browser.


def run_checks(preview):
    from playwright.sync_api import expect, sync_playwright
    checks = [
        ("defaults_scope_no_autostart", boot_and_scope),
        ("settings_validation_fractional_hours", invalid_settings),
        ("shipped_js_progress_safe_text", lambda browser, expect: real_js_progress_and_text(browser, expect, preview)),
        ("stop_resume_encoded_zip_and_export_error", stop_resume_export),
        ("server_refusal_network_recovery_settings", refusals_and_network),
        ("stale_get_and_duplicate_action_guard", stale_get_after_action),
        ("mobile_layout_unknown_state", mobile_and_unknown_state),
    ]
    # Keep browser/driver temporary files inside the writable project workspace.
    # Some managed environments deliberately do not provide a writable /tmp.
    with tempfile.TemporaryDirectory(prefix="pilot_ui_browser_", dir=ROOT / "logs") as folder:
        previous = {key: os.environ.get(key) for key in ("TMPDIR", "TEMP", "TMP")}
        os.environ.update({key: folder for key in previous})
        try:
            with sync_playwright() as pw:
                executable = chrome_path()
                print("BROWSER:", executable or "Playwright installed Chromium")
                options = {"executable_path": executable} if executable else {}
                browser = pw.chromium.launch(headless=True, **options)
                try:
                    for name, check in checks:
                        check(browser, expect)
                        print("PASS:", name)
                finally:
                    browser.close()
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    print("CONTROLS:", len(checks), "/", len(checks))
    print("PREVIEW:", preview.relative_to(ROOT))
    print("BOUNDARY: browser UI fixtures only; no scientific execution or admission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-dom", action="store_true", help="Explicit logic-only fallback; does not report browser PASS")
    options = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log = ROOT / "logs" / ("pilot_ui_" + token + ".log")
    preview = ROOT / "logs" / ("pilot_ui_" + token + ".png")
    code = 1
    with log.open("x", encoding="utf-8") as receipt:
        with contextlib.redirect_stdout(Tee(sys.stdout, receipt)), contextlib.redirect_stderr(Tee(sys.stderr, receipt)):
            print("PURPOSE: shipped pilot UI checks with isolated fixtures")
            print("MODE:", "NODE_DOM" if options.node_dom else "BROWSER")
            print("START_UTC:", datetime.now(timezone.utc).isoformat())
            print("LOG:", log.relative_to(ROOT))
            try:
                if options.node_dom:
                    run_dom_checks()
                else:
                    run_checks(preview)
                code = 0
            except Exception:
                traceback.print_exc()
            print("FINISH_UTC:", datetime.now(timezone.utc).isoformat())
            print("STATUS:", ("PASS_DOM" if options.node_dom else "PASS_BROWSER") if code == 0 else "FAIL", "EXIT:", code)
            print("SEND_LOG:", log.relative_to(ROOT))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

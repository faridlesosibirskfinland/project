#!/usr/bin/env node
'use strict';
// Execute the delivered JavaScript against a minimal DOM, without any server writes.
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert/strict');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'MAG_REAL/web/thesis.html'), 'utf8');
const source = fs.readFileSync(path.join(root, 'MAG_REAL/web/thesis.js'), 'utf8');
class Element {
  constructor(id = '') {this.id=id;this.hidden=false;this.disabled=false;this.dataset={};this.textContent='';this.children=[];this.handlers={};this.attributes={};this.classList={toggle(){}};}
  append(...items) {this.children.push(...items);}
  replaceChildren(...items) {this.children=items;}
  setAttribute(name,value) {this.attributes[name]=value;}
  removeAttribute(name) {delete this.attributes[name];}
  addEventListener(name, callback) {this.handlers[name]=callback;}
  click() {if(!this.disabled)this.handlers.click?.();}
}
const elements = new Map([...html.matchAll(/id="([^"]+)"/g)].map(match=>[match[1],new Element(match[1])]));
const navigation = [...html.matchAll(/data-go="([^"]+)"/g)].map(match=>{const e=new Element();e.dataset.go=match[1];return e;});
assert.deepEqual(navigation.map(e=>e.dataset.go), ['thesis','datasets','instructions']);
assert.equal([...html.matchAll(/<script[^>]+src="([^"]+)"/g)].map(m=>m[1]).join(','), '/thesis.js');
for(const id of ['pilot','real','series','history','details','pStart','rStart','start']) assert(!elements.has(id));
const get = id=>{assert(elements.has(id),'Unknown DOM element '+id);return elements.get(id);};
let state={id:'',state:'BLOCKED',qualified:0,edition:'A3',pending:114,done:0,total:38,archives:{A2:{a:{},b:{},c:{},d:{},e:{},f:{}},A1:Object.fromEntries(['MostPopular','ItemKNN','iALS','EASE'].map(m=>[m,{'nDCG@10':.1,'Recall@10':.1}] ))},active:'',error:'',
  audit:{state:'IDLE',id:'audit-id',done:0,total:54,ok:0,error:''},
  full:{state:'IDLE',id:'full-id',files:{},phase:'',profile:'',size:0,current:0,ok:0,error:''},
  admission:{schema:1,goal:'FULL_SCIENTIFIC_STUDY',scope:{methods:122,combinations:538,blocks:68,operations:1214},
    release:{methods:['MostPopular','ItemKNN','iALS','EASE','UserKNN','PureSVD']},gate:{required:8,qualified:0,launch_allowed:false},blockers:[{code:'MISSING_RELEASE',message:'Требуется полный научный выпуск.'}],
    next_action:{actor:'developer',code:'COMPLETE_FULL_RELEASE',text:'Завершить весь научный выпуск.'}}};
const calls=[], timers=[];let offline=false, httpFailure=null;
const context={document:{getElementById:get,querySelectorAll:selector=>{assert.equal(selector,'[data-go]');return navigation;},
    querySelector:selector=>{assert.equal(selector,'[name=mag]');return {content:'fixture-token'};},createElement:()=>new Element()},
  setInterval:callback=>timers.push(callback),fetch:async(url,options={})=>{
    calls.push({url,options});if(offline)throw Error('Соединение отсутствует');assert.equal(url,'/api/thesis');
    if(httpFailure)return {ok:false,json:async()=>({error:httpFailure})};
    if(options.method==='POST'){
      assert.equal(options.headers['X-Mag'],'fixture-token');const body=JSON.parse(options.body);
      if(body.action){state.state={start:'RUNNING',pause:'PAUSED',resume:'RUNNING',stop:'STOPPED'}[body.action];state.id='a'.repeat(32);}
      else if(body.full){assert.equal(body.id,'full-id');state.full.state=body.full==='stop'?'STOPPED':'RUNNING';}
      else if(body.audit){assert.equal(body.id,'audit-id');state.audit.state=body.audit==='stop'?'STOPPED':'RUNNING';}
      else assert.fail('Unexpected command');
    }
    return {ok:true,json:async()=>structuredClone(state)};
  }};
const settle=async()=>{await new Promise(setImmediate);await new Promise(setImmediate);};
async function refresh(){get('vRefresh').click();await settle();}
async function click(id){get(id).click();await settle();}
async function main(){
  console.log('PURPOSE: delivered full-study JavaScript in minimal DOM; all API replies are explicit fixtures');
  vm.runInNewContext(source,context,{filename:'MAG_REAL/web/thesis.js'});await settle();
  assert.equal(get('thesis').hidden,false);assert.equal(get('datasets').hidden,true);assert.equal(get('instructions').hidden,true);
  assert.equal(get('vMethods').textContent,'122');assert.equal(get('vCombinations').textContent,'538');assert.equal(get('vBlocks').textContent,'68');assert.equal(get('vOperations').textContent,'1214');
  assert(get('vStart').disabled);assert(get('vNextActor').textContent.includes('разработчик'));assert.equal(get('vProgress').value,0);
  navigation[1].click();assert.equal(get('datasets').hidden,false);assert.equal(get('thesis').hidden,true);
  navigation[2].click();assert.equal(get('instructions').hidden,false);navigation[0].click();
  assert(calls.every(call=>!call.options.method));console.log('PASS: exact three tabs, full scope, blocked state and read-only navigation');
  state.state='READY';state.admission.gate.qualified=8;await refresh();assert(get('vStart').disabled);
  state.admission.gate.launch_allowed=true;state.admission.blockers=[];state.admission.next_action={actor:'student',code:'START_FULL_STUDY',text:'Контрольный полный допуск.'};
  await refresh();assert(!get('vStart').disabled);
  assert(get('vCompleted').textContent.includes('10 / 538'));assert(get('vDeferred').textContent.includes('506'));
  get('vEdition').value='A1';get('vEdition').handlers.change();await settle();
  assert(get('vStart').disabled && get('vStatusCard').hidden && get('vMeans').children.length===4);
  get('vEdition').value='A3';get('vEdition').handlers.change();await settle();
  assert(get('vArchive').hidden);await click('vStart');assert(!get('vPause').disabled);assert.equal(get('vPause').hidden,false);
  await click('vPause');assert(!get('vResume').disabled);assert.equal(get('vResume').hidden,false);
  get('vHours').value='4';await click('vResume');assert(!get('vStop').disabled);await click('vStop');assert(!get('vResume').disabled);
  const operations=calls.filter(c=>c.options.method==='POST').map(c=>JSON.parse(c.options.body));
  assert.equal(operations[0].hours,12);assert.equal(operations[2].hours,4);
  assert.deepEqual(operations.map(o=>o.action),['start','pause','resume','stop']);assert(operations.slice(1).every(o=>o.id==='a'.repeat(32)));
  console.log('PASS: qualification count alone does not unlock; authorized scientific lifecycle preserves run id');
  await click('vFullStart');assert.equal(state.full.state,'RUNNING');assert(get('vStart').disabled);assert(get('vInputStart').disabled);await click('vFullStop');
  await click('vInputStart');assert.equal(state.audit.state,'RUNNING');assert(get('vFullStart').disabled);await click('vInputStop');
  console.log('PASS: input commands use their existing ids; conflicting operations are disabled');
  state.state='READY';state.id='';state.admission.gate.launch_allowed=true;await refresh();assert(!get('vStart').disabled);
  httpFailure='Сервер отклонил команду: выпуск ещё не принят.';await refresh();
  assert.equal(get('vConnection').textContent,'Python подключён');assert(!get('vError').hidden);assert.equal(get('vError').textContent,httpFailure);
  for(const id of ['Start','Resume','Pause','Stop','FullStart','FullResume','FullStop','InputStart','InputResume','InputStop'])assert(get('v'+id).disabled);
  httpFailure=null;await refresh();assert(get('vError').hidden);assert(!get('vStart').disabled);
  console.log('PASS: HTTP refusal preserves connected indicator but disables all commands until a fresh snapshot');
  offline=true;await refresh();assert(get('vStart').disabled);assert(get('vFullStart').disabled);assert(!get('vError').hidden);
  offline=false;await refresh();assert(get('vError').hidden);assert.equal(get('vConnection').textContent,'Python подключён');
  state.state='DONE';state.done=38;await refresh();
  assert.equal(get('vTitle').textContent,'A3 завершён');assert(get('vCompleted').textContent.includes('10 / 538'));
  state.admission.schema=99;await refresh();assert(get('vStart').disabled);assert(!get('vError').hidden);
  assert.equal(timers.length,1);console.log('PASS: offline/recovery and unknown API schema fail closed');
  console.log('BOUNDARY: minimal DOM, no Chromium rendering, Windows runtime, data download or model execution');
  console.log('STATUS: PASS_FULL_STUDY_UI');
}
main().catch(error=>{console.error(error);process.exitCode=1;});

import {plan, presets, bounds, parseCSV, encode, decode} from './capacity.mjs';
import evidence from './evidence.mjs';

const $ = id => document.getElementById(id);
const set = (id, value) => { $(id).textContent = value; };
const paths = {
  git:'M6 4v11q0 5 6 5h5M6 11h6q5 0 5-5M4 4a2 2 0 1 0 4 0a2 2 0 1 0-4 0M15 4a2 2 0 1 0 4 0a2 2 0 1 0-4 0M17 20a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
  up:'M6 18 18 6M7 6h11v11', down:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  link:'M9 15l6-6M10 6l2-2a5.7 5.7 0 0 1 8 8l-3 3M7 9l-3 3a5.7 5.7 0 0 0 8 8l2-2',
  reset:'M4 4v6h6M4 10a8.3 8.3 0 1 1 1 7', sliders:'M3 7h4m4 0h10M3 17h10m4 0h4M7 4h4v6H7zM13 14h4v6h-4z',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  upload:'M12 16V3M7 8l5-5 5 5M4 15v5h16v-5',server:'M3 4h18v6H3zM3 14h18v6H3zM7 7h1m-1 10h1',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  info:'M12 11v6m0-10v.3M12 2a10 10 0 1 0 .01 0z',bulb:'M9 17c0-4-4-4-4-9a7 7 0 0 1 14 0c0 5-4 5-4 9zM10 21h4',
  arrow:'M6 9l6 6 6-6',terminal:'M3 5l7 7-7 7m10 0h8',copy:'M9 9h11v12H9zM5 15H3V3h11v2'
};
for (const icon of document.querySelectorAll('[data-icon]')) {
  icon.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[icon.dataset.icon]+'"/></svg>';
}
let state = {...presets.chat}, timer, savedPlan;
function notify(message) {
  set('toast',message);
  $('toast').hidden=false;
  clearTimeout(timer);
  timer=setTimeout(()=>{ $('toast').hidden=true; },3000);
}
function route() {
  const hash=location.hash.slice(1);
  if(hash==='trial') {
    savedPlan=state;
    state={...presets.chat};
  } else if(savedPlan) {
    if(hash==='planner') state=savedPlan;
    savedPlan=undefined;
  }
  $('challenge').hidden=hash!=='trial';
  $('invite').hidden=hash==='trial';
  if(hash.startsWith('plan=')) {
    try { state=decode(hash.slice(5)); }
    catch { state={...presets.chat}; notify('Invalid plan link. Showing the chat example.'); }
  }
  const page=['guide','benchmarks'].includes(hash) ? hash : 'planner';
  for(const s of document.querySelectorAll('main > section')) s.hidden=s.id!==page;
  for(const a of document.querySelectorAll('nav a')) {
    if(a.hash==='#'+page) a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
  render();
  window.scrollTo(0,0);
}
const labels={count:'Requests',input:'Input tokens',output:'Max output tokens',cache:'KV cache (MiB)',slots:'Active slots'};
for(const [key,label] of Object.entries(labels)) {
  const [min,max]=bounds[key];
  const div=document.createElement('div');
  div.className='field';
  div.innerHTML='<div class="between"><label for="'+key+'">'+label+'</label><input type="number" id="'+key+'"></div><input type="range" aria-label="'+label+' slider" id="'+key+'Range">';
  $(['cache','slots'].includes(key)?'machine':'personal').append(div);
  for(const field of div.querySelectorAll('input')) {
    field.min=min;
    field.max=max;
    field.oninput=()=>{
      if (!field.validity.valid || !field.value) return;
      update({...state,[key]:Number(field.value)},field);
    };
    field.onblur=()=>{
      if(!field.validity.valid || !field.value) notify('Use a whole number from '+min+' to '+max+'. Previous value restored.');
      render();
    };
    field.onkeydown=e=>{ if(e.key==='Enter') field.blur(); };
  }
}
function update(next, source) {
  state=next;
  if(location.hash.startsWith('#plan=')) history.replaceState(null,'','#planner');
  render(source);
}
function render(source) {
  const p=plan(state);
  for(const key of Object.keys(bounds)) {
    if($(key)!==source) $(key).value=state[key];
    const range=$(key+'Range');
    range.value=state[key];
    range.style.setProperty('--pct',100*(range.value-range.min)/(range.max-range.min)+'%');
  }
  $('personal').hidden=!!state.rows;
  $('imported').hidden=!state.rows;
  set('imported',p.count+' imported requests in arrival order. Choose a preset to return to uniform sizes.');
  for(const b of document.querySelectorAll('[data-preset]')) {
    b.setAttribute('aria-pressed',encode(state)===encode(presets[b.dataset.preset]));
  }
  set('fit',p.fit);
  set('total',p.count);
  set('verdict',p.waiting ? p.waiting+' queued · '+(p.cause==='cache'?'KV cache limit':'Active slot limit') : 'All requests fit');
  $('verdict').classList.toggle('good',!p.waiting);
  const mib=n=>Number(n.toFixed(3))+' MiB';
  set('reserved',mib(p.reserved));
  set('free',mib(p.free));
  set('usage',Number((100*p.used/p.pages).toFixed(2))+'%');
  set('taken',p.used+' reserved');
  set('remaining',p.pages-p.used+' free');
  const map=$('map');
  map.setAttribute('aria-label',p.used+' of '+p.pages+' pages reserved');
  map.style.setProperty('--columns',Math.max(40,Math.ceil(Math.sqrt(p.pages*6))));
  map.innerHTML='<b></b>'.repeat(p.used)+'<i></i>'.repeat(p.pages-p.used);
  const changes=[];
  if(p.minCache>p.cache) changes.push('cache to '+p.minCache+' MiB');
  if(p.count>p.slots) changes.push('active slots to '+p.count);
  set('tip',p.waiting?'Fit the entire burst':p.cache>p.minCache?'Reduce the cache budget':'This burst fits');
  set('detail',p.waiting?'Increase '+changes.join(' and ')+'.':p.cache>p.minCache?'Keep all requests and free '+(p.cache-p.minCache)+' MiB.':'Minimum supported budget for this burst. Check available GPU memory before launch.');
  set('adjust',p.waiting?'Fit all '+p.count:p.cache>p.minCache?'Use '+p.minCache+' MiB':'See command');
  $('adjust').onclick=()=>{
    if(p.waiting) update({...state,cache:p.targetCache,slots:p.targetSlots});
    else if(p.cache>p.minCache) update({...state,cache:p.minCache});
    else $('copy').focus();
  };
  $('table').innerHTML='<table><tr><th>#</th><th>Input</th><th>Output cap</th><th>Pages</th><th>Status</th></tr>'+
    p.requests.map((r,i)=>'<tr><td>'+(i+1)+'</td><td>'+r.input+'</td><td>'+r.output+'</td><td>'+r.pages+'</td><td>'+(r.admitted?'Fits':i===p.fit?'Waiting':'Behind #'+(p.fit+1))+'</td></tr>').join('')+'</table>';
  set('cmd',p.command);
  set('guideCmd',p.command);
  if(!$('challenge').hidden) {
    const valid=!state.rows && ['count','input','output','slots'].every(k=>state[k]===presets.chat[k]);
    const done=valid && p.cache===96;
    set('goal',done?'Solved · 8 of 8 fit in 96 MiB':'Fit all eight requests using the smallest cache');
    set('task',!valid?'Choose Chat to restore the original workload and slots.':
      done?'Each request reserves 64 pages. Check the launch command below, then tell us what was unclear.':
      p.waiting?'Change only the KV cache. Scroll to the allocation to see why requests queue.':
      'All eight fit. Can you lower the cache budget further?');
    $('hint').hidden=done;
  }
}
$('breakdown').onclick=()=>{
  $('table').hidden=!$('table').hidden;
  $('breakdown').setAttribute('aria-expanded',!$('table').hidden);
};
for(const b of document.querySelectorAll('[data-preset]')) b.onclick=()=>update({...presets[b.dataset.preset]});
$('reset').onclick=()=>update({...presets.chat});
function dialog(id,title) {
  for(const pane of ['importBody','manual','math','feedback']) $(pane).hidden=pane!==id;
  set('dialogTitle',title);
  $('modal').showModal();
}
document.querySelector('.close').onclick=()=>$('modal').close();
$('explain').onclick=()=>dialog('math','How reservations work');
$('import').onclick=()=>{
  set('error','');
  $('file').value='';
  $('csv').value=state.rows?state.rows.join('\n'):'';
  dialog('importBody','Import workload');
  $('csv').focus();
};
$('sample').onclick=()=>{
  $('csv').value='input_tokens,max_new_tokens\n2048,512\n2048,512\n2048,512\n300,128\n64,32\n512,64';
  set('error','');
};
$('file').onchange=async()=>{
  const f=$('file').files[0];
  if(!f) return;
  $('csv').value='';
  set('error','');
  if(f.size>2048) return set('error','Use a CSV under 2 KiB.');
  try { $('csv').value=await f.text(); } catch { set('error','Could not read file. Paste the counts instead.'); }
};
$('use').onclick=()=>{
  try {
    update({...state,rows:parseCSV($('csv').value)});
    $('modal').close();
  } catch(e) { set('error',e.message); }
};
async function copy(text,message) {
  try { await navigator.clipboard.writeText(text); notify(message); }
  catch {
    $('plain').value=text;
    dialog('manual','Copy manually');
    $('plain').select();
  }
}
$('share').onclick=()=>copy(location.href.split('#')[0]+'#plan='+encode(state),'Plan link copied');
$('copy').onclick=()=>copy(plan(state).command,'Command copied');
$('export').onclick=()=>{
  const data={model:'Qwen2.5-0.5B-Instruct',pageKiB:192,estimate:'Empty worker, FIFO burst, maximum output',...plan(state)};
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='fluxserve-plan.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
function batchChart() {
  const batch=evidence.batches[$('scenario').value];
  const max=Math.max(...Object.values(batch).map(b=>b.high));
  set('benchNote',batch.torch.tokens+' generated tokens per batch on each backend. Shorter bars mean less elapsed time.');
  $('chart').innerHTML=Object.entries(batch).map(([k,b])=>'<div class="bar"><strong>'+
    (k==='torch'?'PyTorch':'CUDA')+'</strong><div><i style="width:'+100*b.mid/max+'%"></i></div><b>'+b.mid.toFixed(3)+' s</b><small>'+b.low.toFixed(3)+'–'+b.high.toFixed(3)+' s</small></div>').join('');
}
for(const [length,group] of Object.entries(evidence.arrivals)) {
  $('arrival').add(new Option(length+' tokens · '+group.streams+' streams',length));
}
$('arrival').value='2048';
function policyChart() {
  const {policies}=evidence.arrivals[$('arrival').value];
  const best=[0,1].map(i=>Math.min(...Object.values(policies).map(row=>row[i])));
  $('policies').innerHTML='<table><tr><th>Policy</th><th>Worst gap</th><th>First token</th></tr>'+
    Object.entries(policies).map(([k,row])=>'<tr><td>'+k.replace('fixed','fixed ')+
      '</td>'+row.map((x,i)=>'<td class="'+(x===best[i]?'best':'')+'">'+x.toFixed(1)+' ms</td>').join('')+'</tr>').join('')+'</table>';
}
$('scenario').onchange=batchChart;
$('arrival').onchange=policyChart;
$('hint').onclick=()=>set('task','Look below the page map for Fit all 8. If you already have room, use the suggested smaller budget. Reset restores the challenge.');
function draft() {
  const outcome=$('outcome').value;
  $('draft').hidden=!outcome;
  if(!outcome) return;
  const body=['Activity: '+$('attempt').value,'Outcome: '+outcome,'Focus: '+$('friction').value,
    '', 'What did you expect, and what happened instead?', '',
    'What would you use for this task today?', '',
    '<!-- Please omit prompts, logs, private links and credentials. -->'].join('\n');
  const url=new URL('https://github.com/dilipna/FluxServe/issues/new');
  url.searchParams.set('title','[Trial] '+$('attempt').value+' — '+outcome);
  url.searchParams.set('body',body);
  $('review').href=url.href;
  $('report').value=body.split('<!--')[0].trim();
}
for(const id of ['attempt','outcome','friction']) $(id).onchange=draft;
for(const button of document.querySelectorAll('[data-feedback]')) button.onclick=()=>{
  $('attempt').selectedIndex=!$('challenge').hidden?0:state.rows?2:1;
  $('outcome').selectedIndex=0;
  $('friction').selectedIndex=0;
  draft();
  dialog('feedback','Give feedback');
};
$('report').onfocus=()=>$('report').select();
batchChart();
policyChart();
window.onhashchange=route;
route();

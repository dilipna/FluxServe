/* FluxServe's static admission calculation. Only numeric token counts enter a plan. */
export const pageMiB = 192 / 1024;
export const presets = {
  chat: { count: 8, input: 768, output: 256, slots: 8, cache: 80 },
  docs: { count: 8, input: 2048, output: 512, slots: 8, cache: 120 },
  burst: { count: 16, input: 192, output: 64, slots: 8, cache: 60 }
};
export const bounds = {count:[1,16],input:[1,2048],output:[1,512],cache:[30,480],slots:[1,16]};
function check(k,v) {
  const [a,b] = bounds[k];
  if (!Number.isInteger(v) || v < a || v > b) throw Error(k + ' must be an integer from ' + a + ' to ' + b + '.');
  return v;
}
export function workload(state) {
  const rows = state.rows ?? Array.from({length:check('count',state.count)},()=>[state.input,state.output]);
  if (!Array.isArray(rows)) throw Error('Expected a list of token counts.');
  check('count',rows.length);
  return rows.map((row,i)=>{
    if (!Array.isArray(row) || row.length !== 2) throw Error('Request '+(i+1)+' needs two counts.');
    const input = check('input',row[0]), output = check('output',row[1]);
    const limit=input+output-1;
    return {input,output,limit,pages:Math.ceil(limit/16)};
  });
}
export function parseCSV(text) {
  const lines=text.trim().split(/\r?\n/);
  if (lines[0]?.trim().toLowerCase()==='input_tokens,max_new_tokens') lines.shift();
  if (!lines.length || lines.length>16) throw Error('Use 1 to 16 requests per burst.');
  const rows=lines.map((line,i)=>{
    if (!/^\s*\d+\s*,\s*\d+\s*$/.test(line)) throw Error('Request '+(i+1)+' needs two whole numbers separated by a comma.');
    return line.split(',').map(Number);
  });
  workload({rows});
  return rows;
}
export function plan(state) {
  const requests=workload(state), slots=check('slots',state.slots), cache=check('cache',state.cache);
  const pages=Math.floor(cache/pageMiB);
  let used=0, fit=0, cause='';
  for (const r of requests) {
    if (!cause) {
      if (fit===slots) cause='slots';
      else if (used+r.pages>pages) cause='cache';
    }
    r.admitted=!cause;
    if (!cause) {fit++;used+=r.pages;}
  }
  const required=requests.reduce((n,r)=>n+r.pages,0);
  const minCache=Math.max(30, Math.ceil(required*pageMiB));
  const count=requests.length;
  return {requests,count,slots,cache,pages,used,fit,cause,waiting:count-fit,
    reserved:used*pageMiB, free:(pages-used)*pageMiB,required,minCache,
    targetCache:Math.max(cache,minCache),targetSlots:Math.max(slots,count),
    denseMiB:slots*30,
    command:'python serve.py --cache paged --slots '+slots+' --kv-mib '+cache+' --attention torch'};
}
export function encode(s) {
  plan(s);
  return ['v1',s.cache,s.slots,...(s.rows ? ['mix',...s.rows.flat()] : ['same',s.count,s.input,s.output])].join('-');
}
export function decode(text) {
  if (text.length>220 || !/^v1-\d+-\d+-(same|mix)(-\d+)+$/.test(text)) throw Error('Invalid plan link.');
  const [_,cache,slots,mode,...v]=text.split('-');
  const s={...presets.chat,cache:Number(cache),slots:Number(slots)};
  if(mode==='mix' && v.length%2===0) s.rows=Array.from({length:v.length/2},(_,i)=>v.slice(i*2,i*2+2).map(Number));
  else if(mode==='same' && v.length===3) [s.count,s.input,s.output]=v.map(Number);
  else throw Error('Invalid plan link.');
  plan(s);
  return s;
}

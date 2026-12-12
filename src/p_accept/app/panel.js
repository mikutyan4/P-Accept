"use strict";
const $ = id => document.getElementById(id);
const surface = "__SURFACE__", native = ["thread","global"].includes(surface);
const pending = new Map(), selected = new Set();
const names = {"gpt-6.3-astra":"GPT-6.3 Astra","gpt-6.2-sol":"GPT-6.2 Sol"};
const stages = ["extract","find","blind","dossiers","ranking","duels","calibration","oral","forecast","pdf"];
const live = s => s && ["running","stopping"].includes(s.status);
const node = (tag,text="",cls="") => Object.assign(document.createElement(tag), {textContent:text,className:cls});
const pct = n => n == null ? "—" : (n*100).toFixed(1)+"%";
const score = n => n == null ? "—" : (n*100).toFixed(1)+" / 100";
let lang = 0, cfg, file, linked, busy=false, picking=false, page="setup", sequence=0;
let current, comparison, records=[], skipped=0, offset=0, total=0, timer, pollId=0;
let activeJob="", errorCode="";
try { lang=localStorage.getItem("p-accept-language")==="en"?1:0 } catch {}
function t(key,params={}){
  const label=labels[key]?.[lang] ?? labels.operationFailed[lang];
  return label.replace(/\{(\w+)\}/g,(_,name)=>String(params[name]));
}
function date(s){return new Date(s*1000).toLocaleString(lang?"en-GB":"zh-CN",{dateStyle:"medium",timeStyle:"short"})}
function setError(code=""){
  errorCode=code;
  $("issue").textContent=code?t(code):"";
  if(code)$("issue").scrollIntoView({block:"nearest"});
}

// App-only tools are invoked through the host bridge. The web transport is same-origin only.
const send = message => parent.postMessage({jsonrpc:"2.0",...message},"*");
function rpc(method,params){
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    const timeout=setTimeout(()=>{pending.delete(id);reject(Error("connection"))},method==="tools/call"?110000:12000);
    pending.set(id,r=>{clearTimeout(timeout);r.error?reject(Error("connection")):resolve(r.result)});
    send({id,method,params});
  });
}
window.addEventListener("message",e=>{
  if(!native||e.source!==parent||e.data?.jsonrpc!=="2.0")return;
  const r=e.data;
  if(!r.method&&pending.has(r.id)){pending.get(r.id)(r);pending.delete(r.id)}
  if(r.method==="ping")send({id:r.id,result:{}});
});
async function request(data){
  const r=await fetch(location.pathname,{method:"POST",headers:{"Content-Type":"application/json","X-Panel":"1"},body:JSON.stringify(data)});
  if(!r.ok)throw Error("connection");
  return r;
}
async function invoke(name,args={}){
  const params={name,arguments:args};
  const r=native?await rpc("tools/call",params):await (await request(params)).json();
  if(r.isError)throw Error(r.content[0].text);
  return r.structuredContent||JSON.parse(r.content[0].text);
}
async function connect(){
  await rpc("ui/initialize",{protocolVersion:"2026-01-26",appInfo:{name:"p-accept",version:"__VERSION__"},appCapabilities:{}});
  send({method:"ui/notifications/initialized",params:{}});
  let resize;
  function report(){
    clearTimeout(resize);
    resize=setTimeout(()=>invoke("panel_ready",{surface,width:innerWidth,height:innerHeight,visible:!document.hidden}).catch(()=>{}),250);
  }
  window.addEventListener("resize",report);
  document.addEventListener("visibilitychange",report);
  report();
}
async function action(fn){
  if(busy)return;
  busy=true;
  update();
  setError();
  try{await fn()}catch(e){
    if(["badPdf","changed","reselect"].includes(e.message))file=null;
    setError(e.message);
  }
  finally{busy=false;update()}
}
function show(id){
  pollId++;
  clearTimeout(timer);
  page=id;
  for(const section of document.querySelectorAll("main > section"))section.hidden=section.id!==id;
  const history=["archive","comparison"].includes(id)||(id==="report"&&current.job!=="example");
  $("new").setAttribute("aria-current",String(!history));
  $("history").setAttribute("aria-current",String(history));
  window.scrollTo(0,0);
}
function options(id,list){
  const field=$(id), old=field.value;
  field.replaceChildren(...list.map(v=>new Option(names[v]||v,v)));
  if(list.includes(old))field.value=old;
}
function update(){
  const hasModel=!!cfg?.api&&$("model").value===cfg.api;
  const ready=cfg&&(cfg.login||hasModel);
  $("fields").disabled=busy||!cfg;
  $("start").disabled=busy||!file||!ready||!$("year").checkValidity()||!!activeJob;
  $("example").disabled=busy;
  $("filename").textContent=file?.filename||t("pick");
  $("fileHint").textContent=t(picking?"waiting":file?"replace":native?"fileHint":"drop");
  $("login").textContent="● "+t(!cfg?"checking":hasModel?"key":ready?"logged":"login");
  $("login").classList.toggle("warn",!!cfg&&!ready);
  $("fit").textContent=t($("model").value==="gpt-6.3-astra"?"astra":"other");
  $("quota").textContent=t(hasModel?"apiQuota":"quota");
  $("active").hidden=!activeJob;
  $("active").textContent=t("active")+" →";
  $("baseline").hidden=!linked;
  if(linked)$("baseTitle").textContent=t(linked.retry?"retry":"revision")+" · "+linked.title;
  for(const id of ["model","venue","year"])$(id).disabled=!!linked;
  const year=$("year").valueAsNumber-1;
  const c=cfg?.coverage[$("venue").value+"-"+year];
  $("coverage").hidden=!cfg||!$("year").checkValidity();
  $("coverage").textContent=year+(c?t("indexed",{n:c.count.toLocaleString("en-US"),k:c.oral}):t("noIndex"))+(c&&c.oral<3?" · "+t("shortage"):"");
}
async function configure(){
  cfg=await invoke("settings");
  options("venue",cfg.venues);
  options("model",cfg.api?[...cfg.models,cfg.api]:cfg.models);
  if(cfg.api&&!cfg.login&&!linked)$("model").value=cfg.api;
  await active();
}
async function active(){
  const r=await invoke("history");
  activeJob=r.items.find(live)?.job||"";
}
async function upload(input){
  if(!input)return;
  file=null;
  if(!input.name.toLowerCase().endsWith(".pdf")||input.size>64*1024*1024)throw Error("badPdf");
  const r=await fetch(location.pathname,{method:"POST",headers:{"Content-Type":"application/pdf","X-Panel":"1","X-Filename":encodeURIComponent(input.name)},body:input});
  if(!r.ok)throw Error("badPdf");
  file=await r.json();
}
$("pick").onclick=()=>{
  if(!native){$("localFile").click();return}
  action(async()=>{
    picking=true;update();
    try{
      const r=await invoke("pick_pdf");
      if(r.selection)file=r;
    }finally{picking=false}
  });
};
$("localFile").onchange=()=>{
  const input=$("localFile").files[0];
  $("localFile").value="";
  action(()=>upload(input));
};
if(!native){
  document.addEventListener("dragover",e=>e.preventDefault());
  document.addEventListener("drop",e=>e.preventDefault());
  const zone=$("pick");
  zone.ondragover=e=>{e.preventDefault();zone.classList.add("drag")};
  zone.ondragleave=()=>zone.classList.remove("drag");
  zone.ondrop=e=>{
    e.preventDefault();zone.classList.remove("drag");
    const files=e.dataTransfer.files;
    if(files.length!==1){file=null;update();setError("badPdf");return}
    action(()=>upload(files[0]));
  };
}
$("start").onclick=()=>action(async()=>{
  const s=await invoke("start_review",{selection:file.selection,venue:$("venue").value,year:$("year").valueAsNumber,
    model:$("model").value,lang:$("lang").value,baseline:linked?.baseline||"",retry:linked?.retry||""});
  file=linked=null;
  present(s);
});
function reviewAgain(retry){
  const info=current;
  if(!Array.from($("model").options).some(o=>o.value===info.model))throw Error("invalidModel");
  linked={title:info.title,baseline:retry?info.baseline:info.job,retry:retry?info.job:""};
  file=null;
  for(const k of ["venue","year","model","lang"])if(info[k])$(k).value=info[k];
  show("setup");
}
function counts(s){return t("counts",{n:s.computed+s.cached,cached:s.cached,attempts:s.attempts})}
function progress(s){
  $("status").textContent=t(s.status);
  $("taskTitle").textContent=[s.title,s.venue+" "+s.year,names[s.model]||s.model].join(" · ");
  const stage=s.stage==="peers"?"find":s.stage;
  $("stage").textContent=t(stage);
  $("elapsed").textContent=Math.floor(s.elapsed/60)+"m "+s.elapsed%60+"s";
  $("counts").textContent=counts(s);
  // Use completed stages, not a guessed task denominator that can jump backwards at Accept.
  $("progress").max=stages.length;
  $("progress").value=Math.max(0,stages.indexOf(stage));
  $("steps").replaceChildren(...stages.map((k,i)=>{
    const skipped=k==="oral"&&stages.indexOf(stage)>i&&!s.oral_started;
    return node("li",t(k),skipped?"skip":i===stages.indexOf(stage)?"now":i<stages.indexOf(stage)?"done":"");
  }));
  $("runningHint").textContent=live(s)?t("runningHint"):[s.error?t(s.error):"",t("retryHint"),s.cleanup_failed?t("cleanup"):""].join(" ");
  $("stop").hidden=s.status!=="running";
  $("retry").hidden=live(s);
}
function present(s){
  current=s;
  if(live(s))activeJob=s.job;
  else if(activeJob===s.job)activeJob="";
  if(s.status==="done"){show("report");result(s);return}
  if(page!=="running")show("running");
  progress(s);
  $("resume").hidden=true;
  clearTimeout(timer);
  if(live(s))timer=setTimeout(poll,1800);
}
async function poll(){
  const id=++pollId;
  clearTimeout(timer);
  try{
    const s=await invoke("review_status",{job:current.job});
    if(id===pollId&&page==="running"){setError();present(s)}
  }catch(e){if(id===pollId){setError(e.message);$("resume").hidden=false}}
}
const openJob=async job=>present(await invoke("review_status",{job}));
$("active").onclick=()=>action(()=>openJob(activeJob));
$("resume").onclick=poll;
$("stop").onclick=()=>action(async()=>{
  pollId++;clearTimeout(timer);$("stop").disabled=true;
  try{present(await invoke("stop_review",{job:current.job}))}
  catch(e){$("resume").hidden=false;throw e}
  finally{$("stop").disabled=false}
});
function bar(container,label,value,text){
  const row=node("div","","line"), track=node("div","","bar"), fill=node("i");
  row.append(label,node("b",text||pct(value)));
  fill.style.width=Math.max(0,Math.min(1,value))*100+"%";
  track.append(fill);container.append(row,track);
}
function result(s){
  const r=s.result, example=s.job==="example";
  $("back").textContent=t(example?"backNew":"backHistory");
  $("exampleTag").textContent=t(example?"sample":"done");
  $("title").textContent=example?r.title:s.title;
  $("meta").textContent=[r.venue+" "+r.year,names[r.model]||r.model,s.started?date(s.started):""].filter(Boolean).join(" · ");
  $("tier").textContent=r.tier;
  for(const k of ["adjusted","first","original","prior"])$(k).textContent=pct(r[k]);
  const target=$("standing");
  target.replaceChildren();
  bar(target,t("merit"),r.merit,score(r.merit));
  if(r.score!=null)bar(target,t("score"),r.score,score(r.score));
  if(r.percentile!=null){
    const n=(r.percentile*100).toFixed(1), top=((1-r.percentile)*100).toFixed(1);
    bar(target,t("percentile"),r.percentile,t("position",{n,top}));
  }
  $("explain").textContent=r.oral==="scored"?t(r.fitted?"scored":"other"):
    t(r.oral==="failed"?"oralFailed":r.oral)+" "+t("fallback");
  $("open").disabled=!r.pdf;
  $("open").textContent=t(native?"open":"download");
  $("export").hidden=example;
  if(!r.pdf)$("export").open=true;
  $("save").textContent=t(!r.pdf?"missingPdf":example?"sampleNote":"saved")+(s.cleanup_failed?" "+t("cleanup"):"");
  $("compareBase").hidden=!s.baseline;
  $("usage").textContent=s.attempts!=null?counts(s)+" · "+t("usageNote"):"";
  $("revise").hidden=$("reviseNote").hidden=example||!r.standard;
  $("dimensions").replaceChildren();
  for(const key of ["novelty","methodology","experiments","clarity","veto_resistance","overall"]){
    if(r.dimensions[key]!=null)bar($("dimensions"),t(key),r.dimensions[key]);
  }
  for(const id of ["strengths","weaknesses","peers","oralPeers"]){
    $(id).replaceChildren(...r[id].map(text=>node("li",text)));
  }
  $("oralDetails").hidden=!r.oralPeers.length;
}
function openPdf(language){
  return action(async()=>{
    const job=current.job;
    const args=language?{job,lang:language}:{job};
    $("rendering").textContent=language?t("pdf")+"…":"";
    try{
      if(native){await invoke(language?"export_pdf":"open_pdf",args);return}
      const res=await request({name:"download",arguments:args});
      const url=URL.createObjectURL(await res.blob()), a=node("a");
      a.href=url;a.download="P-Accept-"+job+(language?"-"+language:"")+".pdf";
      document.body.append(a);a.click();a.remove();
      setTimeout(()=>URL.revokeObjectURL(url),30000);
    }catch(e){throw language?Error("exportError"):e}
    finally{$("rendering").textContent=""}
  });
}
$("open").onclick=()=>openPdf();
$("zh").onclick=()=>openPdf("zh");
$("en").onclick=()=>openPdf("en");
$("revise").onclick=()=>action(()=>reviewAgain(false));
$("compareBase").onclick=()=>action(async()=>{
  comparison=await invoke("compare",{jobs:[current.baseline,current.job]});
  show("comparison");compare();
});
$("retry").onclick=()=>action(()=>reviewAgain(true));
$("clear").onclick=()=>action(()=>{linked=null});
$("example").onclick=()=>action(async()=>present({job:"example",status:"done",result:await invoke("example")}));
$("refresh").onclick=()=>action(configure);
$("year").value=new Date().getFullYear()+1;
$("year").oninput=$("model").onchange=$("venue").onchange=update;
$("new").onclick=()=>action(async()=>{show("setup");await configure()});

async function history(more=false){
  const r=await invoke("history",{offset:more?offset:0});
  if(!more){records=[];skipped=offset=0}
  total=r.total;skipped+=r.skipped;offset+=r.items.length+r.skipped;
  records.push(...r.items);
  if(!more)activeJob=records.find(live)?.job||"";
  if(page!=="archive")show("archive");
  archive();
}
function archive(){
  const container=$("records");
  container.replaceChildren();
  if(!records.length)container.append(node("p",t("empty")));
  for(const r of records){
    const card=node("article","","record"), btn=node("button");
    btn.append(node("span",r.title),node("small",[r.venue+" "+r.year,names[r.model]||r.model,date(r.started)].join(" · ")));
    btn.onclick=()=>action(()=>openJob(r.job));
    if(r.status==="done"){
      const box=node("input");
      box.type="checkbox";box.checked=selected.has(r.job);
      box.disabled=!box.checked&&selected.size>=4;
      box.setAttribute("aria-label",t("compare")+" "+r.title);
      box.onchange=()=>{
        if(box.checked)selected.add(r.job);else selected.delete(r.job);
        archive();
      };
      card.append(box);
      if(box.checked)btn.prepend(node("b",String([...selected].indexOf(r.job)+1)+" · ","accent"));
      btn.append(node("small",r.tier));
    }
    card.append(btn,node("strong",r.status==="done"?pct(r.adjusted):t(r.status)));
    container.append(card);
  }
  $("skipped").textContent=skipped?t("skipped")+" · "+skipped:"";
  $("more").hidden=offset>=total;
  $("comparisonActions").hidden=selected.size===0;
  $("compare").textContent=t("compare")+" ("+selected.size+"/4)";
  $("compare").disabled=selected.size<2;
}
$("history").onclick=$("reload").onclick=$("backHistory").onclick=()=>action(()=>history());
$("more").onclick=()=>action(()=>history(true));
$("back").onclick=()=>action(()=>current.job==="example"?show("setup"):history());
$("reset").onclick=()=>{selected.clear();archive()};
$("compare").onclick=()=>action(async()=>{
  comparison=await invoke("compare",{jobs:[...selected]});
  show("comparison");compare();
});
function change(key,value){
  if(value==null)return "";
  const n=(value>0?"+":"");
  if(key==="weaknesses")return n+value;
  return n+(100*value).toFixed(1)+t(["score","merit"].includes(key)?"pts":"pp");
}
function compare(){
  const {results,changes}=comparison;
  const container=$("comparisonList"), wrap=node("div","","scroll"), table=node("table");
  container.replaceChildren();
  results.forEach((r,i)=>{
    const item=node("div","","box");
    item.append(node("b",(i+1)+" · "+r.title),node("p",[r.venue+" "+r.year,names[r.model]||r.model,date(r.started)].join(" · ")));
    if(i){
      const diffs=changes[i-1].differences;
      item.append(node("small",diffs.length?t("mismatchHint")+" "+diffs.map(k=>t(k)).join(" / "):t("consistent"),diffs.length?"warn":"accent"));
    }
    container.append(item);
  });
  const head=node("tr");
  head.append(node("th",t("comparison")),...results.map((_,i)=>node("th","#"+(i+1))));
  table.append(head);
  for(const key of ["tier","adjusted","first","merit","score","percentile","weaknesses"]){
    const row=node("tr");
    row.append(node("th",t(({adjusted:"probability",weaknesses:"issuesCount"})[key]||key)));
    results.forEach((r,i)=>{
      const v=r[key], raw=key==="score"||key==="merit";
      const cell=node("td",key==="tier"?v:key==="weaknesses"?v.length:v==null?"—":raw?(v*100).toFixed(1):pct(v));
      if(i&&key!=="tier"){
        const label=change(key,changes[i-1].delta[key]);
        if(label)cell.append(node("small",label));
        else if(v!=null&&results[0][key]==null)cell.append(node("small",t("added"),"accent"));
      }
      row.append(cell);
    });
    table.append(row);
  }
  wrap.append(table);container.append(wrap);
  results.forEach((r,i)=>{
    const detail=node("details"), list=node("ul");
    list.append(...r.weaknesses.map(w=>node("li",w)));
    detail.append(node("summary","#"+(i+1)+" · "+t("weaknesses")),list);container.append(detail);
  });
}
function translate(){
  document.documentElement.lang=lang?"en":"zh-CN";
  document.title="P-Accept · "+t("new");
  $("locale").textContent=lang?"中文":"EN";
  $("surface").textContent=t(surface)+" · __VERSION__";
  for(const el of document.querySelectorAll("[data-i]"))el.textContent=t(el.dataset.i);
  if(page==="report")result(current);
  if(page==="running")progress(current);
  if(page==="comparison")compare();
  if(page==="archive")archive();
  setError(errorCode);update();
}
$("locale").onclick=()=>{
  lang=1-lang;
  try{localStorage.setItem("p-accept-language",lang?"en":"zh")}catch{}
  translate();
};
$("lang").value=lang?"en":"zh";
show("setup");translate();
action(async()=>{if(native)await connect();await configure()});

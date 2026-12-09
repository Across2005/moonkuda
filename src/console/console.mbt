///| Typed HTML builder and harness console page.
///| This is a regular MoonBit package: it is type-checked, unit-tested and
///| built together with the engine. The engine serves `page()` at /ui.

pub struct Html {
  tag : String
  attrs : Array[(String, String)]
  children : Array[Html]
  text : String
  raw : Bool
}

pub fn txt(s : String) -> Html {
  { tag: "", attrs: [], children: [], text: s, raw: false }
}

pub fn raw(s : String) -> Html {
  { tag: "", attrs: [], children: [], text: s, raw: true }
}

pub fn el(tag : String, attrs : Array[(String, String)], children : Array[Html]) -> Html {
  { tag, attrs, children, text: "", raw: false }
}

fn escape(s : String) -> String {
  let mut out = ""
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c == 38 {
      out = out + "&amp;"
    } else if c == 60 {
      out = out + "&lt;"
    } else if c == 62 {
      out = out + "&gt;"
    } else if c == 39 {
      out = out + "&#39;"
    } else {
      out = out + (c).unsafe_to_char().to_string()
    }
  }
  out
}

pub fn render(h : Html) -> String {
  if h.tag.length() == 0 {
    return if h.raw { h.text } else { escape(h.text) }
  }
  let mut out = "<" + h.tag
  for i in 0..<h.attrs.length() {
    let kv = h.attrs[i]
    if kv.1.length() == 0 {
      out = out + " " + kv.0
    } else {
      out = out + " " + kv.0 + "='" + escape(kv.1) + "'"
    }
  }
  out = out + ">"
  if h.text.length() > 0 { out = out + escape(h.text) }
  for i in 0..<h.children.length() { out = out + render(h.children[i]) }
  out + "</" + h.tag + ">"
}

fn style() -> String {
  "*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.6 system-ui}" +
  "header{padding:16px 24px;border-bottom:1px solid #30363d;display:flex;justify-content:space-between}" +
  "h1{font-size:18px;margin:0}h3{margin:0}small{color:#8b949e}" +
  "main{padding:24px;max-width:1080px;margin:auto}" +
  ".card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:16px}" +
  ".row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}" +
  ".ok{color:#3fb950}.warn{color:#d29922}.bad{color:#f85149}.dim{color:#8b949e}" +
  "table{width:100%;border-collapse:collapse;margin-top:12px}" +
  "th,td{text-align:left;padding:9px;border-bottom:1px solid #30363d}" +
  "button{background:#238636;color:#fff;border:0;border-radius:6px;padding:5px 11px;cursor:pointer}" +
  "button:disabled{background:#30363d;color:#8b949e;cursor:not-allowed}" +
  "code{background:#0d1117;padding:2px 6px;border-radius:4px;color:#79c0ff}" +
  "pre{white-space:pre-wrap;word-break:break-all;background:#0d1117;padding:10px;border-radius:6px;min-height:22px}"
}

fn script() -> String {
  "const B=location.origin;" +
  "function copyBase(){navigator.clipboard.writeText(B+'/v1')}" +
  "function setLog(s){document.getElementById('log').textContent=s}" +
  "async function load(){" +
  "try{" +
  "const h=await (await fetch('/health')).json();" +
  "document.getElementById('dot').className=h.status==='ok'?'ok':'bad';" +
  "document.getElementById('health').textContent='服务在线 · 模型 '+h.models+' · ready '+h.ready;" +
  "document.getElementById('backend').textContent='backend='+h.backend;" +
  "document.getElementById('active').textContent=h.active_model||'(空闲，等待请求唤醒)';" +
  "document.getElementById('base').textContent=B+'/v1';" +
  "}catch(e){document.getElementById('dot').className='bad';document.getElementById('health').textContent='服务不可达: '+e}" +
  "}" +
  "async function scanModels(){" +
  "const btn=document.getElementById('scan');btn.disabled=true;btn.textContent='检索中...';" +
  "try{" +
  "const r=await fetch('/v1/models');const m=await r.json();" +
  "document.getElementById('models').innerHTML=m.data.length?m.data.map(x=>'<tr><td>'+x.id+'</td><td>'+x.arch+'</td><td>'+x.quant+'</td><td>'+x.dim+'</td><td class='+(x.snapshot_ready?'ok':'warn')+'>'+(x.snapshot_ready?'ready':'无快照')+'</td><td><button data-m='+x.id+' onclick=testModel(this.dataset.m) '+(x.snapshot_ready?'':'disabled')+'>测试</button></td></tr>').join(''):'<tr><td colspan=6 class=dim>目录中暂无模型</td></tr>';" +
  "setLog('检索完成: '+m.data.length+' 个模型');" +
  "}catch(e){setLog('检索失败: '+e)}" +
  "btn.disabled=false;btn.textContent='检索模型';" +
  "}" +
  "async function testModel(id){" +
  "setLog('唤醒中: '+id);const t=Date.now();" +
  "try{" +
  "const r=await fetch('/v1/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:id,prompt_tokens:[9419],max_tokens:4,temperature:0})});" +
  "const j=await r.json();" +
  "setLog(id+' | HTTP '+r.status+' | '+(Date.now()-t)+'ms | '+JSON.stringify(j));load();" +
  "}catch(e){setLog(id+' | 失败: '+e)}" +
  "}" +
  script_extra() +
  "load();setInterval(load,5000);"
}

fn script_extra() -> String {
  let s =
    #| async function scanDisk(){
    #|   const btn=document.getElementById('wbscan');
    #|   btn.disabled=true; btn.textContent='扫描中...';
    #|   try{
    #|     const r=await fetch('/api/workbench/scan',{method:'POST'});
    #|     const j=await r.json();
    #|     setLog('全盘扫描已启动: '+j.id+' 根目录 '+j.roots.join(', ')) ;
    #|     pollScan(j.id);
    #|   }catch(e){ setLog('扫描启动失败: '+e); }
    #| }
    #| async function pollScan(id){
    #|   try{
    #|     const r=await fetch('/api/workbench/scan/'+id);
    #|     const j=await r.json();
    #|     document.getElementById('wbprog').textContent='状态 '+j.status+' · 已扫目录 '+j.dirs+' · 扫描文件 '+j.files+' · 命中 '+j.found;
    #|     if(j.status==='running'){ setTimeout(function(){pollScan(id);},1000); return; }
    #|     const b=document.getElementById('wbscan'); b.disabled=false; b.textContent='检索全盘模型';
    #|     loadDisk();
    #|   }catch(e){ setLog('扫描状态读取失败: '+e); }
    #| }
    #| function humanSize(n){
    #|   const u=['B','KB','MB','GB','TB']; let i=0; let v=Number(n);
    #|   while(v>=1024 && i<u.length-1){ v=v/1024; i=i+1; }
    #|   return v.toFixed(i===0?0:1)+' '+u[i];
    #| }
    #| async function loadDisk(){
    #|   try{
    #|     const r=await fetch('/api/workbench/models');
    #|     const j=await r.json();
    #|     const tb=document.getElementById('wbmodels');
    #|     if(!j.models.length){ tb.innerHTML='<tr><td colspan="7" class="dim">尚无扫描结果，点击“检索全盘模型”开始</td></tr>'; return; }
    #|     const rows=j.models.map(function(m){
    #|       const cls=m.state==='ready'?'ok':(m.state==='meta-only'?'warn':(m.state==='forward-pending'?'warn':'bad'));
    #|       const label=m.state==='ready'?'可生成':(m.state==='meta-only'?'仅元数据':(m.state==='forward-pending'?'元数据可用·端到端未实现':'不可读'));
    #|       const shards=m.shards>1?m.shards+' 分片':'';
    #|       const p=encodeURIComponent(m.path);
    #|       return '<tr><td title="'+m.path+'">'+m.path+'</td><td>'+humanSize(m.size)+'</td><td>'+m.arch+'</td><td>'+m.quant+'</td><td>'+shards+'</td><td class="'+cls+'">'+label+'</td><td><button onclick="probe(decodeURIComponent(\''+p+'\'),\'meta\')">meta</button> <button onclick="probe(decodeURIComponent(\''+p+'\'),\'load\')">load</button> <button onclick="probe(decodeURIComponent(\''+p+'\'),\'generate\')">generate</button></td></tr>';
    #|     });
    #|     tb.innerHTML=rows.join('');
    #|   }catch(e){ setLog('清单读取失败: '+e); }
    #| }
    #| async function probe(path,level){
    #|   setLog(level+' 测试中: '+path);
    #|   try{
    #|     const r=await fetch('/api/workbench/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:path,level:level})});
    #|     const j=await r.json();
    #|     setLog(level+' | '+j.status+' | '+j.ms+'ms | '+j.detail);
    #|   }catch(e){ setLog(level+' | 失败: '+e+' | '+path); }
    #| }
    #| 
    #|
  s
}

///| Count how many times `sub` occurs in `s`.
fn count_occurrences(s : String, sub : String) -> Int {
  let n = sub.length()
  if n == 0 { return 0 }
  let mut count = 0
  let mut i = 0
  while i + n <= s.length() {
    let mut hit = true
    for j in 0..<n {
      if s[i + j].to_int() != sub[j].to_int() { hit = false }
    }
    if hit {
      count = count + 1
      i = i + n
    } else {
      i = i + 1
    }
  }
  count
}

fn head_cell(name : String) -> Html {
  el("th", [], [txt(name)])
}

pub fn page() -> String {
  let head = el("head", [], [
    el("meta", [("charset", "utf-8")], []),
    el("meta", [("name", "viewport"), ("content", "width=device-width,initial-scale=1")], []),
    el("title", [], [txt("MoonKUDA Console")]),
    el("style", [], [raw(style())]),
  ])
  let status_card = el("div", [("class", "card")], [
    el("div", [("class", "row")], [
      el("span", [("id", "dot"), ("class", "dim")], [txt("●")]),
      el("b", [("id", "health")], [txt("检测中...")]),
      el("span", [("class", "dim"), ("id", "backend")], []),
    ]),
    el("div", [("class", "row"), ("style", "margin-top:8px")], [
      txt("base_url"),
      el("code", [("id", "base")], []),
      el("button", [("onclick", "copyBase()")], [txt("复制")]),
    ]),
    el("div", [("class", "row"), ("style", "margin-top:6px")], [
      el("span", [("class", "dim")], [txt("活动模型")]),
      el("span", [("id", "active")], []),
    ]),
  ])
  let models_card = el("div", [("class", "card")], [
    el("div", [("class", "row")], [
      el("h3", [], [txt("可用模型")]),
      el("button", [("id", "scan"), ("onclick", "scanModels()")], [txt("检索模型")]),
    ]),
    el("table", [], [
      el("thead", [], [el("tr", [], [
        head_cell("model id"), head_cell("架构"), head_cell("量化"),
        head_cell("维度"), head_cell("状态"), head_cell("检测"),
      ])]),
      el("tbody", [("id", "models")], [
        el("tr", [], [el("td", [("colspan", "6"), ("class", "dim")],
          [txt("尚未检索，点击“检索模型”加载")])]),
      ]),
    ]),
  ])
  let wb_card = el("div", [("class", "card")], [
    el("div", [("class", "row")], [
      el("h3", [], [txt("全盘模型检索")]),
      el("button", [("id", "wbscan"), ("onclick", "scanDisk()")], [txt("检索全盘模型")]),
    ]),
    el("div", [("class", "dim"), ("id", "wbprog")], [txt("尚未扫描")]),
    el("table", [], [
      el("thead", [], [el("tr", [], [
        head_cell("路径"), head_cell("大小"), head_cell("架构"), head_cell("量化"),
        head_cell("分片"), head_cell("可用性"), head_cell("连通性"),
      ])]),
      el("tbody", [("id", "wbmodels")], [
        el("tr", [], [el("td", [("colspan", "7"), ("class", "dim")],
          [txt("尚无扫描结果，点击“检索全盘模型”开始")])]),
      ]),
    ]),
  ])
  let log_card = el("div", [("class", "card")], [
    el("h3", [], [txt("最近检测")]),
    el("pre", [("id", "log")], [txt("点击模型右侧按钮进行唤醒测试")]),
  ])
  let body = el("body", [], [
    el("header", [], [
      el("h1", [], [txt("MoonKUDA Console")]),
      el("small", [], [txt("零预加载 / 请求唤醒 / 空闲释放 / MoonBit 内置")]),
    ]),
    el("main", [], [status_card, models_card, wb_card, log_card]),
    el("script", [], [raw(script())]),
  ])
  "<!doctype html>" + render(el("html", [("lang", "zh-CN")], [head, body]))
}

test "console is a MoonBit package with manual model scan" {
  let p = page()
  assert_eq(p.contains("scanModels"), true)
  assert_eq(p.contains("id='models'"), true)
  assert_eq(p.contains("fetch('/v1/models')"), true)
  assert_eq(p.contains("qwen3-8-0-8b"), false)
  assert_eq(p.contains("尚未检索"), true)
}

test "console exposes the workbench scan endpoint" {
  let p = page()
  assert_eq(p.contains("/api/workbench/scan"), true)
  assert_eq(p.contains("scanDisk"), true)
  assert_eq(p.contains("检索全盘模型"), true)
}

test "console exposes the workbench model list endpoint" {
  let p = page()
  assert_eq(p.contains("/api/workbench/models"), true)
  assert_eq(p.contains("loadDisk"), true)
  assert_eq(p.contains("id='wbmodels'"), true)
}

test "console exposes the three-level connectivity probes" {
  let p = page()
  assert_eq(p.contains("/api/workbench/connect"), true)
  assert_eq(p.contains("probe("), true)
  assert_eq(p.contains("meta"), true)
  assert_eq(p.contains("load"), true)
  assert_eq(p.contains("generate"), true)
}

test "console workbench table shows path size arch quant and state" {
  let p = page()
  assert_eq(p.contains("路径"), true)
  assert_eq(p.contains("大小"), true)
  assert_eq(p.contains("架构"), true)
  assert_eq(p.contains("量化"), true)
  assert_eq(p.contains("可用性"), true)
  assert_eq(p.contains("连通性"), true)
}

test "console does not trigger a disk scan on page load" {
  let p = page()
  assert_eq(p.contains("load();setInterval(load,5000);"), true)
  // scanDisk appears twice: the function definition and the button handler.
  assert_eq(count_occurrences(p, "scanDisk"), 2)
  assert_eq(count_occurrences(p, "loadDisk"), 2)
}


///| Built-in harness console served at /ui. Pure MoonBit string assembly;
///| no extra process, static file or external dependency is required.

pub fn console_html() -> String {
  "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>" +
  "<meta name='viewport' content='width=device-width,initial-scale=1'>" +
  "<title>MoonKUDA Console</title><style>" +
  "*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:14px/1.6 system-ui}" +
  "header{padding:16px 24px;border-bottom:1px solid #30363d;display:flex;justify-content:space-between}" +
  "h1{font-size:18px;margin:0}h3{margin:0 0 12px}small{color:#8b949e}" +
  "main{padding:24px;max-width:1080px;margin:auto}" +
  ".card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:16px}" +
  ".row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}" +
  ".ok{color:#3fb950}.warn{color:#d29922}.bad{color:#f85149}.dim{color:#8b949e}" +
  "table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:9px;border-bottom:1px solid #30363d}" +
  "button{background:#238636;color:#fff;border:0;border-radius:6px;padding:5px 11px;cursor:pointer}" +
  "button:disabled{background:#30363d;color:#8b949e;cursor:not-allowed}" +
  "code{background:#0d1117;padding:2px 6px;border-radius:4px;color:#79c0ff}" +
  "pre{white-space:pre-wrap;word-break:break-all;background:#0d1117;padding:10px;border-radius:6px;min-height:22px}" +
  "</style></head><body><header><h1>MoonKUDA Console</h1>" +
  "<small>零预加载 / 请求唤醒 / 空闲释放</small></header><main>" +
  "<div class=card><div class=row><span id=dot class=dim>●</span><b id=health>检测中...</b>" +
  "<span class=dim id=backend></span></div>" +
  "<div class=row style='margin-top:8px'><span>base_url</span><code id=base></code>" +
  "<button onclick=copyBase()>复制</button></div>" +
  "<div class=row style='margin-top:6px'><span class=dim>活动模型</span><span id=active></span></div></div>" +
  "<div class=card><h3>可用模型</h3><table><thead><tr><th>model id</th><th>架构</th><th>量化</th><th>维度</th><th>状态</th><th>检测</th></tr></thead>" +
  "<tbody id=models></tbody></table></div>" +
  "<div class=card><h3>最近检测</h3><pre id=log>点击模型右侧按钮进行唤醒测试</pre></div>" +
  "</main><script>" +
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
  "const m=await (await fetch('/v1/models')).json();" +
  "document.getElementById('models').innerHTML=m.data.map(x=>'<tr><td>'+x.id+'</td><td>'+x.arch+'</td><td>'+x.quant+'</td><td>'+x.dim+'</td><td class='+(x.snapshot_ready?'ok':'warn')+'>'+(x.snapshot_ready?'ready':'无快照')+'</td><td><button data-m='+x.id+' onclick=testModel(this.dataset.m) '+(x.snapshot_ready?'':'disabled')+'>测试</button></td></tr>').join('');" +
  "}catch(e){document.getElementById('dot').className='bad';document.getElementById('health').textContent='服务不可达: '+e}" +
  "}" +
  "async function testModel(id){" +
  "setLog('唤醒中: '+id);const t=Date.now();" +
  "try{" +
  "const r=await fetch('/v1/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:id,prompt_tokens:[9419],max_tokens:4,temperature:0})});" +
  "const j=await r.json();" +
  "setLog(id+' | HTTP '+r.status+' | '+(Date.now()-t)+'ms | '+JSON.stringify(j));load();" +
  "}catch(e){setLog(id+' | 失败: '+e)}" +
  "}" +
  "load();setInterval(load,5000);" +
  "</script></body></html>"
}

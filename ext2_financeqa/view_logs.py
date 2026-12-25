"""Generate a standalone offline reader from saved FinanceQA logs (Python 3.11+)."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "agent_workspace" / "outputs"
BATCHES = {
    "test_enhanced": "测试集 · 改进版",
    "train_enhanced": "训练集 · 改进版",
    "train_base": "训练集 · 基础版",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def batch(name):
    folder = OUTPUTS / name
    summary = read(folder / "summary.json")
    predictions = read(folder / "predictions.json")
    if len(predictions) != summary["questions"]:
        raise ValueError(f"Incomplete run: {name}")
    items = []
    for prediction in predictions:
        qid = prediction["question_id"]
        record = read(folder / "logs" / (qid + ".json"))
        if record["prediction"] != prediction or record["task"]["question_id"] != qid:
            raise ValueError(f"Inconsistent prediction: {name}/{qid}")
        last = record["attempts"][-1]
        items.append(dict(
            id=qid, question=record["task"]["question"], company=last["input"]["company"],
            cik=record["task"]["company_cik"], answer=prediction["answer"], model=last["model"],
            evidence=last["response"]["evidence"], attempts=[
                {k: a[k] for k in ("calls", "error", "seconds", "usage") if k in a}
                for a in record["attempts"]]))
    return {"label": BATCHES[name], "items": items}


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>证据浏览器 · FinanceQA</title>
<style>
:root{--ink:#142f46;--sea:#026c65;--tint:#e7f6f2;--line:#dbe5ec;--muted:#536c7e;--paper:#f5f8fa}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
button,input,select{font:inherit;color:inherit;border-radius:5px;border:1px solid #cbd9e2;background:white;padding:7px 10px}
button,select,summary{cursor:pointer}
button:hover:not(:disabled),summary:hover{background:#edf7f7}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #ed9e44;outline-offset:-2px}
header{background:#10324b;color:white;display:flex;gap:12px;align-items:center;padding:14px 24px}
header strong{font-size:19px;letter-spacing:.04em}
header small{font-size:13px;color:#9edfd8;font-weight:600;letter-spacing:.08em}
header select{margin-left:auto;background:#1a445c;color:white;border-color:#527386}
body{display:flex;flex-direction:column;height:100vh;height:100dvh}
.workspace{display:grid;grid-template-columns:clamp(270px,27vw,395px) 1fr;min-height:0;flex:1}
aside{display:flex;flex-direction:column;min-height:0;background:var(--paper);border-right:1px solid var(--line)}
.filters{display:grid;gap:9px;padding:18px;border-bottom:1px solid var(--line)}
.filters>*{min-width:0;width:100%}
#count,.meta,.sub{font-size:13px;color:var(--muted)}
nav,main{overflow:auto;min-width:0}
nav button{padding:15px 19px;display:block;border:0;border-bottom:1px solid var(--line);border-radius:0;
 text-align:left;width:100%;background:transparent;line-height:1.45}
nav small{display:block;color:var(--muted);font-size:12px;margin-bottom:5px}
nav [aria-current=true]{box-shadow:inset 4px 0 var(--sea);background:var(--tint);font-weight:600}
nav [aria-current=true] small{color:var(--sea)}
article{max-width:1010px;margin:0 auto;padding:28px clamp(22px,4.3vw,68px) 68px;overflow-wrap:anywhere}
.row{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.row .push{margin-left:auto}
.row button{padding:4px 10px;font-size:13px}
.company{font-weight:600;color:var(--sea)}
h1{font-size:clamp(22px,2.15vw,30px);line-height:1.32;letter-spacing:-.02em;margin:17px 0 13px}
h2{font-size:17px;margin:0}
.response{padding:19px 23px 17px;border-left:3px solid var(--sea);background:#eff8f6;margin:23px 0 30px}
.response p{margin:7px 0 14px;font-size:17px;line-height:1.62;white-space:pre-wrap}
.response h2,.ref{color:var(--sea)}
.ref{font-weight:600;border-color:#a8ccc8;background:white}
.hint{color:var(--muted);font-size:13px;margin:4px 0 16px}
.call{border-top:1px solid var(--line);scroll-margin-top:12px}
.call:last-child{border-bottom:1px solid var(--line)}
summary{padding:13px 4px;line-height:1.55}
summary::marker{color:var(--sea)}
summary>b{margin-right:8px}
.sub{display:block;margin:3px 0 0 21px}
.badge{display:inline-block;background:var(--tint);color:var(--sea);font-size:12px;padding:1px 6px;border-radius:3px;margin-right:7px}
.call[open]>summary{background:var(--paper)}
.content{padding:0 4px 20px}
pre,code{font:13px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
pre{margin:0;background:var(--paper);padding:13px;max-height:380px;overflow:auto}
.source{font-size:13px;color:var(--sea);font-weight:600;margin:18px 0 6px}
.source small{font-size:12px;color:var(--muted);font-weight:400}
.passage{white-space:pre-wrap;line-height:1.65;margin:0}
.passage.table{font:14px/1.65 Consolas,monospace}
.extra summary{font-size:14px;color:var(--sea);padding:8px 2px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:left;border-bottom:1px solid var(--line);padding:6px 12px 6px 0}
td:nth-child(2),th:nth-child(2){text-align:right}
th{color:var(--muted);font-weight:500}
.note{font-size:13px;color:#864415;padding:6px 0}
#mobile{display:none}
@media(max-width:770px){
 header{padding:10px 13px;gap:5px}
 header small,nav{display:none}
 header strong{font-size:16px}
 header select{font-size:14px;max-width:59%}
 .workspace{display:flex;flex-direction:column}
 aside{border:0;flex:none}
 .filters{grid-template-columns:41% minmax(0,1fr);padding:10px;gap:7px}
 #mobile{display:block;grid-column:span 2}
 #count{display:none}
 .filters>*{font-size:14px;padding:6px}
 article{padding:18px 17px 38px}
 .response{padding:14px 15px}
 .response p{font-size:16px}
 .row .push{margin-left:0}
}
</style>
</head>
<body>
<header><small>FINANCEQA</small><strong>证据浏览器</strong><select id="batch" aria-label="选择实验"></select></header>
<div class="workspace">
<aside>
<div class="filters">
 <select id="company" aria-label="公司"></select>
 <input id="query" type="search" aria-label="搜索题目、公司或题号" placeholder="搜索题目、公司或题号">
 <span id="count" aria-live="polite"></span>
 <select id="mobile" aria-label="选择问题"></select>
</div>
<nav id="list" aria-label="题目列表"></nav>
</aside>
<main id="main"><article id="detail"></article></main>
</div>
<script type="application/json" id="logs">__DATA__</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const logs = JSON.parse(byId('logs').textContent);
const batch = byId('batch'), company = byId('company'), query = byId('query');
const list = byId('list'), mobile = byId('mobile'), detail = byId('detail');
const toolNames = {search:'检索年报',read:'展开上下文',annual:'年度财务数据',metrics:'查找指标',calculate:'计算'};
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
                         .replaceAll('"','&quot;').replaceAll("'",'&#39;');
const option = (v, label) => `<option value="${esc(v)}">${esc(label)}</option>`;
const num = n => Number(n).toLocaleString('en-US',{maximumSignificantDigits:16});
const extra = (label, text) => `<details class="extra"><summary>${esc(label)}</summary><pre>${esc(text)}</pre></details>`;
const pretty = x => JSON.stringify(x, null, 2);
let rows = [], index = 0;

function table(head, data) {
  const cells = (row, tag) => row.map(x => `<${tag}>${esc(x ?? '—')}</${tag}>`).join('');
  return `<div class="scroll"><table><thead><tr>${cells(head,'th')}</tr></thead>
    <tbody>${data.map(r => `<tr>${cells(r,'td')}</tr>`).join('')}</tbody></table></div>`;
}

function annual(data) {
  const tables = data.series.map(s => {
    const points = s.points.map(([end, value, id, frame, i]) =>
      [end, num(value), id, frame, ...data.filings_10K[i]]);
    return `<p class="source">${esc(s.namespace)}:${esc(s.tag)} · ${esc(s.unit)}
      <small>${s.period==='instant'?'期末余额':'年度流量'}</small></p>` +
      table(['期末','原单位数值','记录 ID','Frame','申报编号','提交日期'], points);
  }).join('');
  return tables + data.warnings.map(x => `<div class="note">${esc(x)}</div>`).join('');
}

function result(c) {
  const r = c.result;
  if (!c.ok) return `<div class="note">${esc(c.error)}</div>`;
  if (['search','read'].includes(c.tool)) {
    if (!r.length) return '<p class="note">没有匹配的片段。</p>';
    return r.map(h => `<p class="source">${esc(h.ref)} · ${esc(h.section || '未标注章节')}
      <small>　HTML 第 ${esc(h.page)} 页　${esc(h.file)}</small></p>
      <div lang="en" class="passage ${h.text.includes('|')?'table':''}">${esc(h.text)}</div>`).join('');
  }
  if (c.tool==='annual') return annual(r);
  if (c.tool==='calculate') return table(['表达式', '计算结果'],r.results.map(x => [x.expression,x.error ?? x.value]));
  if (c.tool==='metrics') return table(r.columns, r.matches);
  return '<pre>' + esc(pretty(r)) + '</pre>';
}

function call(c, cited, final) {
  const a = c.args;
  const title = a.query ?? a.ref ?? a.names?.join(', ') ?? a.expressions?.join('  /  ') ?? '';
  return `<details class="call" ${final?'id="call'+Number(c.number)+'"':''}>
    <summary><b>${esc(c.number)}　${esc(toolNames[c.tool] || c.tool)}</b>
      ${cited?'<span class="badge">已引用</span>':''}
      <span class="meta">${esc(c.tool)} · ${esc(c.ms)} ms</span>
      <span class="sub">${esc(title)}</span></summary>
    <div class="content">${extra('调用参数', pretty(c.args))}
      ${c.result?.sql ? extra('实际执行的 SQL',c.result.sql.join(';\n\n')):''}
      ${result(c)}${extra('查看原始调用记录', pretty(c))}</div></details>`;
}

function attempts(q) {
  return q.attempts.map((a, i) => {
    const final = i===q.attempts.length-1;
    const header = q.attempts.length > 1 ? `<h3>第 ${i+1} 次尝试</h3>` : '';
    const error = a.error ? `<div class="note">${esc(a.error)}</div>` : '';
    return header + error + a.calls.map(c => call(c, final && q.evidence.includes(c.number), final)).join('');
  }).join('');
}

function show(i) {
  index = i;
  const q = rows[i];
  byId('main').scrollTop = 0;
  if (!q) {
    detail.innerHTML = '<h2>暂未找到匹配的题目</h2><p>请尝试其他关键词，或选择全部公司。</p>';
    return;
  }
  list.querySelector('[aria-current]')?.removeAttribute('aria-current');
  const current = list.children[i];
  current.setAttribute('aria-current','true');
  current.scrollIntoView({block:'nearest'});
  mobile.value = String(i);
  const seconds = q.attempts.reduce((s,t) => s+t.seconds,0);
  const tokens = q.attempts.reduce((s,t) => s+(t.usage.totalTokens || 0),0);
  const refs = q.evidence.map(n => `<button class="ref" data-ref="${Number(n)}">#${Number(n)}
      ${esc(toolNames[q.attempts.at(-1).calls[n-1].tool])}</button>`).join('');
  detail.innerHTML = `
    <div class="row"><span class="company">${esc(q.company)}</span><span class="meta">${esc(q.id)}</span>
      <span class="push meta">${i+1} / ${rows.length}</span>
      <button data-shift="-1" ${i===0?'disabled':''}>上一题</button>
      <button data-shift="1" ${i===rows.length-1?'disabled':''}>下一题</button></div>
    <h1 lang="en">${esc(q.question)}</h1>
    <div class="meta">CIK ${esc(q.cik)}　·　${esc(q.model)}　·　${num(tokens)} tokens　·　${seconds.toFixed(2)} 秒</div>
    <div class="response"><h2>模型回答</h2><p lang="en">${esc(q.answer)}</p>
      <div class="row"><span class="meta">回答引用</span>${refs}</div></div>
    <div class="row"><h2>工具调用</h2><button class="push" id="expand">全部展开</button><button id="close">收起</button></div>
    <p class="hint">按执行顺序排列。引用指向整次调用，年报页码按 HTML 分页计数。</p>
    ${attempts(q)}`;
}

function filter(preferred) {
  const words = query.value.trim().toLowerCase().split(/\s+/);
  const all = logs[batch.value].items;
  rows = all.filter(q => (!company.value || company.value===q.cik) &&
    words.every(w => [q.id, q.company, q.question].join(' ').toLowerCase().includes(w)));
  byId('count').textContent = `当前 ${rows.length} 题　/　共 ${all.length} 题`;
  list.innerHTML = rows.map((q,i) => `<button data-i="${i}"><small>${esc(q.company)} ·
    ${esc(q.id.split('-').at(-1))}</small><span lang="en">${esc(q.question)}</span></button>`).join('');
  mobile.innerHTML = rows.length ? rows.map((q,i) => option(i, `${i+1}/${rows.length}　${q.question}`)).join('')
                                : option('', '暂无匹配');
  show(Math.max(0, rows.findIndex(q => q.id===preferred)));
}

function changeBatch() {
  const previous = rows[index]?.id;
  const cik = company.value;
  const items = logs[batch.value].items;
  const names = new Map(items.map(q => [q.cik, q.company]));
  company.innerHTML = option('', '全部公司') + [...names].map(([c,n]) => option(c,n)).join('');
  company.value = names.has(cik) ? cik : '';
  if (!items.some(q => q.id===previous)) query.value = '';
  filter(previous);
}
batch.onchange = changeBatch;
query.oninput = company.onchange = () => filter(rows[index]?.id);
mobile.onchange = () => show(Number(mobile.value));
list.onclick = e => {
  const b = e.target.closest('button');
  if (b) show(Number(b.dataset.i));
};
detail.onclick = e => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.dataset.shift) show(index + Number(b.dataset.shift));
  else if (b.dataset.ref) {
    const target = byId('call'+b.dataset.ref);
    target.open = true;
    target.scrollIntoView({block:'start'});
    target.querySelector('summary').focus({preventScroll:true});
  } else detail.querySelectorAll('.call').forEach(d => d.open = b.id==='expand');
};
batch.innerHTML = Object.entries(logs).map(([k,b]) => option(k, b.label)).join('');
changeBatch();
</script>
</body>
</html>"""


if __name__ == "__main__":
    data = {name: batch(name) for name in BATCHES}
    # Escape the HTML script delimiter even inside a quoted filing passage.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    target = ROOT / "证据浏览器.html"
    target.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"{target.name}: {sum(len(b['items']) for b in data.values())} records, "
          f"{target.stat().st_size:,} bytes")

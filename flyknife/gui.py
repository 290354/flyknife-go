"""本地 GUI：棋盘 + 野狐实战助手（标准库 HTTP 服务，无外部依赖）。

启动：
    python -m flyknife.gui --port 8770
然后浏览器打开 http://127.0.0.1:8770

## 两种工作模式

1. **人机对弈**（`/api/mode` = `local`）：你在网页上直接和 AI 下。
2. **野狐实战助手**（`/api/mode` = `fox`）：你在野狐下棋，网页只做
   "记录 + 建议"。

野狐模式的完整流程：

    [设置] 我执黑/白、我剩几把刀、对手剩几把刀
      ↓
    [点对手的落子]  → 网页记录（对手用飞刀时勾选"对手连下两手"）
      ↓
    [点"给我建议"]  → AI 返回落子（飞刀回合返回两手）
      ↓
    [在野狐下出去] → 点"我已下这手"回报，回到上一步

## 为什么不用图形库

tkinter 在高 DPI 下模糊、无法做棋盘木纹与最后一手标记，而且跨平台字体
不一致。用浏览器渲染 SVG 棋盘，零依赖、可缩放、能截图分享。
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .advisor import Advisor, Situation, board_matrix, idx_to_coord, parse_coord
from .board import BLACK, WHITE

STATE_LOCK = threading.Lock()


class App:
    def __init__(self, playouts=800, netpath=None, policy_path=None,
                 komi=6.5, mode='hidden', my_color=BLACK, seed=0,
                 value_alpha=1.0, nn_blend=0.3):
        self.playouts = playouts
        self.netpath = netpath
        self.policy_path = policy_path
        self.komi = komi
        self.mode = mode
        self.my_color = my_color
        self.seed = seed
        self.sit = Situation(my_color=my_color, komi=komi, knives_mine=2,
                             knives_opp=2)
        self.advisor = Advisor(playouts=playouts, netpath=netpath,
                               policy_path=policy_path, mode=mode, seed=seed,
                               value_alpha=value_alpha, nn_blend=nn_blend)
        self.ui_mode = 'fox'          # 'fox' = 野狐助手 / 'local' = 人机对弈
        self.last_suggest = None
        self.history = []

    # ---------------- 状态 ----------------
    def snapshot(self):
        s = self.sit.state()
        s['ui_mode'] = self.ui_mode
        s['last_suggest'] = self.last_suggest
        s['ai_name'] = self.advisor.agent.name
        s['net'] = os.path.basename(self.netpath) if self.netpath else None
        s['history_len'] = len(self.history)
        return s

    def new_game(self, my_color=None, komi=None, mode=None, knives=2):
        if my_color is not None:
            self.my_color = my_color
        if komi is not None:
            self.komi = komi
        if mode is not None:
            self.mode = mode
        self.sit = Situation(my_color=self.my_color, komi=self.komi,
                             knives_mine=knives, knives_opp=knives,
                             mode=self.mode)
        self.history = []
        self.last_suggest = None
        return self.snapshot()

    def _push_history(self):
        self.history.append(self.sit.gs.clone())

    def undo(self):
        if not self.history:
            return self.snapshot()
        self.sit.gs = self.history.pop()
        self.sit._sync_knives()
        self.last_suggest = None
        return self.snapshot()


# ---------------------------------------------------------------- HTML

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>飞刀围棋 · 实战助手</title>
<style>
:root{
  --bg:#14161a; --panel:#1c1f26; --panel2:#23272f; --line:#2f343d;
  --txt:#e8eaed; --dim:#98a0ac; --acc:#e8b04b; --acc2:#5aa9e6;
  --ok:#5cc98b; --warn:#e8734b; --board:#dcb579;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--txt);
  font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
  display:flex;height:100vh;overflow:hidden}
#left{flex:0 0 auto;padding:18px;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:12px}
#right{flex:1 1 auto;padding:18px 20px 18px 4px;overflow-y:auto;
  display:flex;flex-direction:column;gap:12px;max-width:520px}
h1{font-size:16px;margin:0 0 2px;letter-spacing:.5px}
h1 span{color:var(--acc)}
.sub{color:var(--dim);font-size:12px;margin-bottom:6px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;
  padding:12px 14px}
.card h2{font-size:12px;margin:0 0 10px;color:var(--dim);
  font-weight:600;letter-spacing:1px;text-transform:uppercase}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.row:last-child{margin-bottom:0}
label{color:var(--dim);font-size:12px;min-width:64px}
button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);
  border-radius:7px;padding:7px 13px;font-size:13px;cursor:pointer;
  font-family:inherit;transition:.15s}
button:hover{border-color:var(--acc);color:var(--acc)}
button:disabled{opacity:.35;cursor:not-allowed}
button.primary{background:var(--acc);color:#241a06;border-color:var(--acc);
  font-weight:600}
button.primary:hover{filter:brightness(1.1);color:#241a06}
button.danger{border-color:#6b3434;color:#e88}
input[type=number]{background:#0e1013;border:1px solid var(--line);
  color:var(--txt);border-radius:6px;padding:6px 8px;width:64px;
  font-family:inherit}
select{background:#0e1013;border:1px solid var(--line);color:var(--txt);
  border-radius:6px;padding:6px 8px;font-family:inherit}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;
  border-radius:20px;font-size:12px;background:var(--panel2);
  border:1px solid var(--line)}
.chip.on{border-color:var(--acc);color:var(--acc)}
.chip.hot{border-color:var(--warn);color:var(--warn)}
.chip.good{border-color:var(--ok);color:var(--ok)}
#boardwrap{position:relative;background:var(--board);border-radius:6px;
  padding:14px;box-shadow:0 8px 32px #0008, inset 0 0 60px #00000022}
svg{display:block;cursor:pointer}
.ghost{fill:none;stroke:#0d0;stroke-width:2;stroke-dasharray:4 3;
  animation:pulse 1.1s infinite}
@keyframes pulse{50%{opacity:.35}}
.big{font-size:22px;font-weight:600;letter-spacing:1px}
.big .b{color:var(--acc)}
.mono{font-variant-numeric:tabular-nums;font-feature-settings:"tnum"}
table{width:100%;border-collapse:collapse;font-size:13px}
td{padding:4px 6px;border-bottom:1px solid var(--line)}
tr:last-child td{border-bottom:none}
td.n{text-align:right;color:var(--dim);font-variant-numeric:tabular-nums}
.bar{height:4px;background:#0e1013;border-radius:2px;overflow:hidden;
  margin-top:3px}
.bar>i{display:block;height:100%;background:var(--acc2)}
.warn{background:#3a2418;border:1px solid #6b4020;color:#f0b48a;
  border-radius:8px;padding:9px 12px;font-size:13px}
.empty{color:var(--dim);font-size:13px;text-align:center;padding:14px 0}
.moves{font-size:12px;color:var(--dim);max-height:110px;overflow-y:auto;
  line-height:1.7;font-variant-numeric:tabular-nums}
.moves b{color:var(--txt);font-weight:500}
.spin{display:inline-block;width:11px;height:11px;border:2px solid #fff4;
  border-top-color:var(--acc);border-radius:50%;animation:sp .7s linear infinite;
  vertical-align:-1px;margin-right:6px}
@keyframes sp{to{transform:rotate(360deg)}}
.hint{font-size:12px;color:var(--dim);margin-top:6px}
</style>
</head>
<body>
<div id="left">
  <div style="text-align:center">
    <h1>飞刀围棋 · <span>实战助手</span></h1>
    <div class="sub" id="subline">9 路 · 第 11–40 手随机发刀 · 每方 2 把</div>
  </div>
  <div id="boardwrap"><svg id="board" width="486" height="486"></svg></div>
  <div class="row" style="justify-content:center">
    <span class="chip" id="c_turn">—</span>
    <span class="chip" id="c_knife">飞刀 —</span>
    <span class="chip" id="c_move">第 0 手</span>
  </div>
</div>

<div id="right">
  <div class="card">
    <h2>模式</h2>
    <div class="row">
      <button id="m_fox" class="primary">野狐助手</button>
      <button id="m_local">人机对弈</button>
    </div>
    <div class="hint" id="modehint">在野狐下棋，这里只做记录与建议</div>
  </div>

  <div class="card">
    <h2>对局设置</h2>
    <div class="row">
      <label>我执</label>
      <select id="s_color"><option value="1">黑</option><option value="2">白</option></select>
      <label>贴目</label>
      <input type="number" id="s_komi" value="6.5" step="0.5" style="width:70px">
    </div>
    <div class="row">
      <label>我剩刀</label>
      <input type="number" id="s_km" value="2" min="0" max="4">
      <label>对手剩刀</label>
      <input type="number" id="s_ko" value="2" min="0" max="4">
      <button id="b_new">新对局</button>
    </div>
    <div class="hint">飞刀用完 / 窗口外发刀概率为 0，AI 会自动退化成普通围棋</div>
  </div>

  <div class="card">
    <h2>记录对手落子</h2>
    <div class="row">
      <input id="opp_coord" placeholder="如 D4 / pass" style="flex:1;
        background:#0e1013;border:1px solid var(--line);color:var(--txt);
        border-radius:6px;padding:7px 9px;font-family:inherit">
      <button id="b_opp">记录</button>
    </div>
    <div class="row">
      <label style="min-width:0">
        <input type="checkbox" id="opp_knife"> 对手本回合用飞刀（连下两手）
      </label>
    </div>
    <div class="hint">勾选后：先录第一手，再录第二手（两格都要填）</div>
    <div class="row" id="opp_second_row" style="display:none">
      <input id="opp_coord2" placeholder="第二手（飞刀）" style="flex:1;
        background:#0e1013;border:1px solid var(--line);color:var(--txt);
        border-radius:6px;padding:7px 9px;font-family:inherit">
    </div>
  </div>

  <div class="card">
    <h2>AI 建议</h2>
    <div class="row">
      <button id="b_think" class="primary">给我建议</button>
      <button id="b_played">我已下这手</button>
      <button id="b_undo">悔一步</button>
    </div>
    <div id="suggest"><div class="empty">点「给我建议」</div></div>
  </div>

  <div class="card">
    <h2>着手记录</h2>
    <div class="moves" id="moves"><div class="empty">空</div></div>
  </div>
</div>

<script>
const S = {st:null, busy:false, ghost:[], showNums:true};
const LET = "ABCDEFGHJ";
const PAD = 40, CELL = (486 - 2*PAD) / 8;

function api(path, body){
  return fetch(path, {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body||{})}).then(r=>r.json());
}

function drawBoard(){
  const svg = document.getElementById('board');
  const st = S.st;
  let h = '';
  // 木纹底
  h += `<rect width="486" height="486" fill="#dcb579"/>`;
  for(let i=0;i<9;i++){
    const p = PAD + i*CELL;
    h += `<line x1="${PAD}" y1="${p}" x2="${486-PAD}" y2="${p}" stroke="#7a5326" stroke-width="1"/>`;
    h += `<line x1="${p}" y1="${PAD}" x2="${p}" y2="${486-PAD}" stroke="#7a5326" stroke-width="1"/>`;
  }
  // 星位
  [[2,2],[6,2],[2,6],[6,6],[4,4]].forEach(([x,y])=>{
    h += `<circle cx="${PAD+x*CELL}" cy="${PAD+y*CELL}" r="3" fill="#7a5326"/>`;
  });
  // 坐标
  for(let i=0;i<9;i++){
    h += `<text x="${PAD+i*CELL}" y="24" font-size="12" fill="#6b4a20"
      text-anchor="middle">${LET[i]}</text>`;
    h += `<text x="20" y="${PAD+i*CELL+4}" font-size="12" fill="#6b4a20"
      text-anchor="middle">${9-i}</text>`;
  }
  // 子
  if(st && st.board){
    for(let y=0;y<9;y++)for(let x=0;x<9;x++){
      const v = st.board[y][x];
      if(!v) continue;
      const cx = PAD+x*CELL, cy = PAD+y*CELL;
      h += `<circle cx="${cx}" cy="${cy}" r="${CELL*0.46}" fill="${v===1?'#15171a':'#f2f4f6'}"
        stroke="${v===1?'#000':'#b9bec6'}" stroke-width="1"/>`;
    }
    // 最后一手
    const ms = st.moves || [];
    if(ms.length){
      const last = ms[ms.length-1];
      if(last[1] !== 'pass'){
        const c = parseCoord(last[1]);
        if(c) h += `<circle cx="${PAD+c[0]*CELL}" cy="${PAD+c[1]*CELL}"
          r="${CELL*0.46}" fill="none" stroke="#e8734b" stroke-width="2.5"/>`;
      }
    }
  }
  // 建议着法（虚线圈）
  (S.ghost||[]).forEach((g,i)=>{
    const c = parseCoord(g);
    if(!c) return;
    const cx = PAD+c[0]*CELL, cy = PAD+c[1]*CELL;
    h += `<circle cx="${cx}" cy="${cy}" r="${CELL*0.44}" class="ghost"/>`;
    h += `<text x="${cx}" y="${cy+5}" font-size="15" font-weight="700"
      fill="#0a7" text-anchor="middle">${i+1}</text>`;
  });
  // 点击热区
  for(let y=0;y<9;y++)for(let x=0;x<9;x++){
    h += `<circle cx="${PAD+x*CELL}" cy="${PAD+y*CELL}" r="${CELL*0.48}"
      fill="transparent" data-x="${x}" data-y="${y}" class="hit"/>`;
  }
  svg.innerHTML = h;
  svg.querySelectorAll('.hit').forEach(el=>{
    el.onclick = ()=>onPoint(+el.dataset.x, +el.dataset.y);
  });
}

function parseCoord(s){
  if(!s || s==='pass') return null;
  const x = LET.indexOf(String(s)[0].toUpperCase());
  const y = 9 - parseInt(String(s).slice(1), 10);
  if(x<0||isNaN(y)||y<0||y>8) return null;
  return [x,y];
}

let pendingPoint = null;
function onPoint(x,y){
  const coord = LET[x] + (9-y);
  const st = S.st;
  if(!st) return;
  if(st.ui_mode === 'local'){
    // 人机对弈：我下这手
    if(!st.my_turn){ return; }
    doMyMove(coord);
  } else {
    // 野狐助手：默认填入"对手落子"输入框
    if(st.my_turn){
      doMyMove(coord);
    } else {
      document.getElementById('opp_coord').value = coord;
    }
  }
}

function render(){
  const st = S.st;
  if(!st) return;
  drawBoard();
  document.getElementById('c_turn').textContent =
    (st.to_move==='B'?'黑':'白') + ' 行棋' + (st.my_turn?'（你）':'（对手）');
  document.getElementById('c_turn').className = 'chip ' + (st.my_turn?'good':'');
  let kn = `飞刀 我 ${st.knives_mine} / 对手 ${st.knives_opp}`;
  document.getElementById('c_knife').textContent = kn;
  document.getElementById('c_knife').className = 'chip ' +
    (st.cur_knife?'hot':(st.opp_knife_p>0.3?'':''));
  document.getElementById('c_move').textContent = '第 ' + st.move_number + ' 手';

  document.getElementById('m_fox').className = st.ui_mode==='fox'?'primary':'';
  document.getElementById('m_local').className = st.ui_mode==='local'?'primary':'';
  document.getElementById('modehint').textContent = st.ui_mode==='fox'
    ? '在野狐下棋，这里只做记录与建议'
    : '直接在棋盘上点，和 AI 对下';

  // 着手记录
  const mv = st.moves || [];
  const box = document.getElementById('moves');
  if(!mv.length){ box.innerHTML = '<div class="empty">空</div>'; }
  else {
    let s = '';
    mv.forEach((m,i)=>{
      s += `<b>${i+1}.</b> ${m[0]==='B'?'黑':'白'} ${m[1]} &nbsp;`;
      if(i%4===3) s += '<br>';
    });
    box.innerHTML = s;
  }
  document.getElementById('b_think').disabled = !st.my_turn || S.busy;
  document.getElementById('b_played').disabled = !S.last;
}

function showSuggest(d){
  S.last = d;
  S.ghost = (d.moves||[]).filter(m=>m!=='pass');
  drawBoard();
  const box = document.getElementById('suggest');
  if(!d || d.error){
    box.innerHTML = `<div class="warn">${d&&d.error?d.error:'无建议'}</div>`;
    return;
  }
  const wr = (100*(d.winrate||0)).toFixed(1);
  let h = `<div class="row" style="margin-bottom:10px">
    <span class="chip good">胜率 ${wr}%</span>
    <span class="chip">领先 ${(d.lead||0).toFixed(1)} 目</span>
    <span class="chip">${d.playouts||0} 模拟 / ${(d.time||0).toFixed(1)}s</span>
    ${d.is_knife_turn?'<span class="chip hot">飞刀回合</span>':''}
  </div>`;
  h += `<div class="big">建议：<span class="b">${(d.moves||[]).join(' + ')}</span></div>`;
  if(d.warning) h += `<div class="warn" style="margin-top:9px">${d.warning}</div>`;
  if(d.candidates && d.candidates.length){
    h += `<table style="margin-top:10px"><tr><td>候选</td>
      <td class="n">访问</td><td class="n">Q</td></tr>`;
    d.candidates.forEach(c=>{
      h += `<tr><td>${c.move}</td><td class="n">${c.visit_pct}%
        <div class="bar"><i style="width:${Math.min(100,c.visit_pct*1.6)}%"></i></div></td>
        <td class="n">${c.q}</td></tr>`;
    });
    h += `</table>`;
  }
  box.innerHTML = h;
}

function refresh(){
  return api('/api/state').then(r=>{ S.st = r; render(); });
}

function doMyMove(coord){
  if(S.busy) return;
  S.busy = true; render();
  api('/api/my_move', {coord}).then(r=>{
    S.busy = false;
    S.st = r.state; S.last = null; S.ghost = [];
    render();
    if(r.suggest) showSuggest(r.suggest);
  }).catch(e=>{ S.busy=false; render(); alert(e); });
}

document.getElementById('b_think').onclick = ()=>{
  S.busy = true;
  document.getElementById('suggest').innerHTML =
    '<div class="empty"><span class="spin"></span>思考中…</div>';
  render();
  api('/api/suggest', {}).then(d=>{
    S.busy = false;
    showSuggest(d);
    if(S.st) render();
  }).catch(e=>{ S.busy=false; alert(e); });
};

document.getElementById('b_played').onclick = ()=>{
  if(!S.last || !S.last.moves || !S.last.moves.length) return;
  doMyMove(S.last.moves[0]);
};

document.getElementById('b_opp').onclick = ()=>{
  const c1 = document.getElementById('opp_coord').value.trim();
  const knife = document.getElementById('opp_knife').checked;
  const c2 = document.getElementById('opp_coord2').value.trim();
  api('/api/opp_move', {coord:c1, coord2: c2, knife}).then(r=>{
    if(r.error){ alert(r.error); return; }
    S.st = r.state; S.last=null; S.ghost=[];
    document.getElementById('opp_coord').value = '';
    document.getElementById('opp_coord2').value = '';
    document.getElementById('opp_knife').checked = false;
    document.getElementById('opp_second_row').style.display='none';
    render();
  }).catch(e=>alert(e));
};

document.getElementById('opp_knife').onchange = (e)=>{
  document.getElementById('opp_second_row').style.display =
    e.target.checked ? 'flex' : 'none';
};

document.getElementById('b_new').onclick = ()=>{
  api('/api/new', {
    my_color: +document.getElementById('s_color').value,
    komi: +document.getElementById('s_komi').value,
    knives: +document.getElementById('s_km').value,
    knives_opp: +document.getElementById('s_ko').value,
  }).then(r=>{ S.st=r; S.last=null; S.ghost=[]; render(); });
};

document.getElementById('b_undo').onclick = ()=>{
  api('/api/undo', {}).then(r=>{ S.st=r; S.last=null; S.ghost=[]; render(); });
};

document.getElementById('m_fox').onclick = ()=>{
  api('/api/mode', {mode:'fox'}).then(r=>{ S.st=r; render(); });
};
document.getElementById('m_local').onclick = ()=>{
  api('/api/mode', {mode:'local'}).then(r=>{ S.st=r; render(); });
};

refresh();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- server

def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False))

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                self._send(200, PAGE, 'text/html')
            elif self.path == '/api/state':
                with STATE_LOCK:
                    self._json(app.snapshot())
            else:
                self._send(404, 'not found', 'text/plain')

        def do_POST(self):
            n = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(n) if n else b'{}'
            try:
                body = json.loads(raw.decode('utf-8') or '{}')
            except Exception:
                body = {}
            path = self.path.split('?')[0]
            try:
                self._route(path, body)
            except Exception as e:                       # 便于调试
                import traceback
                traceback.print_exc()
                self._json({'error': '%s: %s' % (type(e).__name__, e)}, 500)

        def _route(self, path, body):
            with STATE_LOCK:
                if path == '/api/state':
                    return self._json(app.snapshot())
                if path == '/api/new':
                    snap = app.new_game(my_color=body.get('my_color'),
                                        komi=body.get('komi'),
                                        knives=body.get('knives', 2))
                    if body.get('knives_opp') is not None:
                        app.sit.set_knives(opp=body['knives_opp'])
                        snap = app.snapshot()
                    return self._json(snap)
                if path == '/api/mode':
                    app.ui_mode = body.get('mode', 'fox')
                    return self._json(app.snapshot())
                if path == '/api/undo':
                    return self._json(app.undo())
                if path == '/api/opp_move':
                    app._push_history()
                    try:
                        c1 = body.get('coord')
                        c2 = body.get('coord2')
                        if body.get('knife'):
                            # 对手飞刀回合：先把 cur_knife 置真，让引擎扣刀
                            app.sit.gs.cur_knife = True
                            app.sit.opponent_move(c1)
                            if c2:
                                app.sit.opponent_move(c2, second=True)
                        else:
                            app.sit.opponent_move(c1)
                    except Exception:
                        app.history.pop()      # 失败不留脏历史
                        raise
                    app.last_suggest = None
                    return self._json({'state': app.snapshot()})
                if path == '/api/my_move':
                    if not app.sit.my_turn():
                        return self._json({'error': '还没轮到你下，先记对手的手'})
                    app._push_history()
                    try:
                        app.sit.my_move_played(body.get('coord'))
                    except Exception:
                        app.history.pop()
                        raise
                    app.last_suggest = None
                    snap = app.snapshot()
                    out = {'state': snap}
                    # 人机对弈：我下完立刻让 AI 回一手
                    if app.ui_mode == 'local' and not app.sit.my_turn():
                        out['ai_seq'] = _ai_reply(app)
                        out['state'] = app.snapshot()
                    return self._json(out)
                if path == '/api/suggest':
                    if not app.sit.my_turn():
                        return self._json({'error': '还没轮到你下'})
                    d = app.advisor.suggest(app.sit)
                    app.last_suggest = d
                    return self._json(d)
                return self._json({'error': 'unknown endpoint'}, 404)

    return H


def _ai_reply(app):
    """人机对弈：AI 走一手（或飞刀回合走两手）。"""
    from .rules import IllegalMove
    seq = []
    guard = 0
    while not app.sit.my_turn() and app.sit.gs.result is None and guard < 4:
        guard += 1
        moves = app.advisor.agent.think(app.sit.gs)
        for m in moves:
            try:
                app.sit.gs.play(m)
            except IllegalMove:
                app.sit.gs.play(None)
            seq.append(idx_to_coord(m) if m is not None else 'pass')
            if app.sit.my_turn():
                break
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--playouts', type=int, default=800)
    ap.add_argument('--net', default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--value-alpha', type=float, default=1.0,
                    help='网络价值与手写评估的混合权重（1=纯网络价值）')
    ap.add_argument('--nn-blend', type=float, default=0.3,
                    help='手写先验在策略中的占比（0=纯网络）')
    ap.add_argument('--komi', type=float, default=6.5)
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()

    if a.net and not os.path.exists(a.net):
        print('警告：找不到网络权重 %s，退回手写评估' % a.net)
        a.net = None
    app = App(playouts=a.playouts, netpath=a.net, policy_path=a.weights,
              komi=a.komi, value_alpha=a.value_alpha, nn_blend=a.nn_blend)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    url = 'http://%s:%d' % (a.host, a.port)
    print('飞刀围棋 GUI 已启动：%s' % url)
    print('AI: %s | 每手 %d playouts' % (app.advisor.agent.name, a.playouts))
    if a.net:
        print('网络权重: %s' % a.net)
    print('按 Ctrl+C 退出')
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n已退出')


if __name__ == '__main__':
    main()

"""Лёгкий локальный веб-интерфейс и REST API для ElectroDepot Optimizer.

Использует стандартную библиотеку http.server, не требует внешних веб-фреймворков.
Запуск: python -m src.web --port 8000
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

from .io_utils import result_to_dict
from .models import ValidationError, load_problem, validate_problem_dict
from .optimizers.hybrid import get_optimizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>ElectroDepot Optimizer — Планирование зарядки электробусов</title>
<style>
  :root { --bg: #f8fafc; --card: #ffffff; --primary: #2563eb; --ok: #059669; --warn: #d97706; --err: #dc2626; --text: #0f172a; --muted: #64748b; --border: #e2e8f0; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  header { background: #0f172a; color: #fff; padding: 16px 28px; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 20px; }
  header span { color: #94a3b8; font-size: 13px; }
  main { max-width: 1200px; margin: 22px auto; padding: 0 20px 40px; }
  .grid { display: grid; grid-template-columns: 320px 1fr; gap: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
  label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin: 12px 0 4px; text-transform: uppercase; letter-spacing: .04em; }
  select, input, textarea { width: 100%; padding: 8px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 14px; }
  button { margin-top: 16px; width: 100%; padding: 10px; border: none; border-radius: 7px; background: var(--primary); color: #fff; font-size: 14px; font-weight: 600; cursor: pointer; }
  button:hover { background: #1d4ed8; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
  .kpi { background: #f1f5f9; border-radius: 8px; padding: 12px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .ok { background: #dcfce7; color: #166534; }
  .fail { background: #fee2e2; color: #991b1b; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  th, td { border-bottom: 1px solid var(--border); padding: 7px 8px; text-align: left; }
  th { background: #f8fafc; font-weight: 600; color: #334155; }
  .gantt-row { display: flex; align-items: center; margin-bottom: 8px; font-size: 12px; }
  .gantt-label { width: 64px; font-weight: 700; }
  .gantt-track { flex: 1; display: grid; gap: 1px; background: #e2e8f0; padding: 2px; border-radius: 4px; }
  .gantt-cell { height: 22px; border-radius: 2px; background: #f8fafc; }
  .error-box { background: #fee2e2; color: #991b1b; padding: 12px; border-radius: 8px; display: none; margin-bottom: 12px; }
  .muted { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>ElectroDepot Optimizer</h1>
    <span>Система оптимизации расписания и мощности зарядки электробусов в депо (SA/GA + Симплекс-метод)</span>
  </div>
  <span>ИТМО · ПрИС + МетОпт · K3341</span>
</header>
<main>
  <div class="grid">
    <section class="card">
      <h3 style="margin-top:0">Параметры расчёта</h3>
      <label for="scenario">Сценарий депо</label>
      <select id="scenario">
        <option value="depot_scenario.json">Основной (12 электробусов, 4 поста)</option>
        <option value="small_example.json">Малый пример (2 электробуса, 1 пост)</option>
      </select>
      <label for="method">Алгоритм этапа 1</label>
      <select id="method">
        <option value="sa">Имитация отжига (SA) + Симплекс</option>
        <option value="ga">Генетический алгоритм (GA) + Симплекс</option>
      </select>
      <label for="mode">Учёт случайных факторов</label>
      <select id="mode">
        <option value="nominal">Номинальный (без запаса)</option>
        <option value="mean">Среднее значение задержки</option>
        <option value="minimax">Гарантированный результат (минимакс)</option>
      </select>
      <label for="seed">Seed (воспроизводимость)</label>
      <input id="seed" type="number" value="42">
      <label for="maxIter">Итерации этапа 1</label>
      <input id="maxIter" type="number" value="220" min="20" max="1000">
      <button id="runBtn" onclick="runSolve()">Запустить оптимизацию</button>
      <p class="muted" style="margin-top:12px">REST API: <code>POST /api/solve</code>, <code>GET /api/scenarios</code>, <code>GET /api/health</code></p>
    </section>

    <section class="card">
      <div id="errBox" class="error-box"></div>
      <div id="resultArea">
        <p class="muted">Выберите параметры и нажмите «Запустить оптимизацию» для расчёта оптимального плана зарядки.</p>
      </div>
    </section>
  </div>
</main>
<script>
const COLORS = ['#2563eb','#0891b2','#059669','#d97706','#dc2626','#7c3aed','#db2777','#4f46e5','#0d9488','#ea580c','#65a30d','#9333ea'];
async function runSolve() {
  const btn = document.getElementById('runBtn');
  const err = document.getElementById('errBox');
  err.style.display = 'none';
  btn.disabled = true; btn.textContent = 'Расчёт...';
  try {
    const resp = await fetch('/api/solve', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        scenario: document.getElementById('scenario').value,
        method: document.getElementById('method').value,
        mode: document.getElementById('mode').value,
        seed: Number(document.getElementById('seed').value),
        max_iter: Number(document.getElementById('maxIter').value)
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Ошибка расчёта');
    renderResult(data);
  } catch (e) {
    err.textContent = e.message; err.style.display = 'block';
  } finally {
    btn.disabled = false; btn.textContent = 'Запустить оптимизацию';
  }
}
function renderResult(d) {
  const s = d.solution, p = d.problem;
  const badge = s.feasible ? '<span class="badge ok">ДОПУСТИМО</span>' : '<span class="badge fail">НЕДОЗАРЯД</span>';
  const posts = {};
  d.bus_schedules.forEach((b, idx) => {
    if (!posts[b.post_id]) posts[b.post_id] = [];
    posts[b.post_id].push({...b, color: COLORS[idx % COLORS.length]});
  });
  let gantt = '<h4>Диаграмма занятости постов</h4>';
  Object.keys(posts).sort().forEach(pid => {
    const slots = Array(p.num_slots).fill(null);
    posts[pid].forEach(b => b.active_slots.forEach(sl => slots[sl.slot] = {id: b.bus_id, color: b.color, kw: sl.power_kw}));
    const cells = slots.map((c, t) => c
      ? `<div class="gantt-cell" title="${c.id}: ${c.kw} кВт" style="background:${c.color};opacity:.88"></div>`
      : `<div class="gantt-cell" title="слот ${t}"></div>`).join('');
    gantt += `<div class="gantt-row"><div class="gantt-label">${pid}</div><div class="gantt-track" style="grid-template-columns:repeat(${p.num_slots},1fr)">${cells}</div></div>`;
  });
  const rows = d.bus_schedules.map(b =>
    `<tr><td><b>${b.bus_id}</b></td><td>${b.route}</td><td>${b.post_id}</td><td>${b.window[0]}–${b.window[1]}</td><td>${b.required_energy_kwh.toFixed(1)}</td><td>${b.delivered_energy_kwh.toFixed(1)}</td><td>${b.undercharge_kwh.toFixed(3)}</td></tr>`
  ).join('');
  const checks = d.constraint_checks.map(c =>
    `<li><span class="badge ${c.satisfied?'ok':'fail'}">${c.code}</span> ${c.name} — ${c.details}</li>`
  ).join('');
  document.getElementById('resultArea').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
      <h3 style="margin:0">${p.name}</h3>${badge}
    </div>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Стоимость энергии</div><div class="val">${s.energy_cost_rub.toLocaleString('ru-RU',{maximumFractionDigits:2})} ₽</div></div>
      <div class="kpi"><div class="lbl">Недозаряд</div><div class="val">${s.total_undercharge_kwh.toFixed(3)} кВт·ч</div></div>
      <div class="kpi"><div class="lbl">Пик подстанции</div><div class="val">${s.peak_substation_kw.toFixed(1)} / ${p.substation_max_power_kw} кВт</div></div>
      <div class="kpi"><div class="lbl">Время / Сверка SciPy</div><div class="val">${s.solve_time_sec.toFixed(3)} с</div></div>
    </div>
    ${gantt}
    <h4>Проверка ограничений</h4><ul style="font-size:13px;line-height:1.7">${checks}</ul>
    <h4>План по электробусам</h4>
    <table><thead><tr><th>Борт</th><th>Марш.</th><th>Пост</th><th>Окно</th><th>Треб., кВт·ч</th><th>Факт, кВт·ч</th><th>Недозар.</th></tr></thead><tbody>${rows}</tbody></table>
  `;
}
</script>
</body>
</html>
"""


class ElectroDepotHandler(BaseHTTPRequestHandler):
    """Обработчик HTTP-запросов для веб-интерфейса и JSON REST API."""

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            self._send_json(200, {"status": "ok", "service": "ElectroDepot Optimizer"})
        elif self.path == "/api/scenarios":
            files = sorted(p.name for p in DATA_DIR.glob("*.json") if "schema" not in p.name and "output" not in p.name)
            self._send_json(200, {"scenarios": files})
        else:
            self._send_json(404, {"error": f"Неизвестный путь: {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/api/solve":
            self._send_json(404, {"error": f"Неизвестный путь: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw_body) if raw_body else {}

            if "problem" in req:
                problem = validate_problem_dict(req["problem"])
            else:
                name = Path(str(req.get("scenario", "depot_scenario.json"))).name
                problem = load_problem(DATA_DIR / name)

            method = str(req.get("method", "sa"))
            mode = str(req.get("mode", "nominal"))
            seed = int(req.get("seed", 42))
            max_iter = int(req.get("max_iter", 220))
            opt = get_optimizer(method)
            res = opt.solve(problem, {"mode": mode, "seed": seed, "max_iter": max_iter})
            self._send_json(200, result_to_dict(problem, res))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск веб-интерфейса ElectroDepot Optimizer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = HTTPServer((args.host, args.port), ElectroDepotHandler)
    print(f"ElectroDepot Optimizer запущен: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера.")
        server.server_close()


if __name__ == "__main__":
    main()

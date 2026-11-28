"use strict";

const $ = id => document.getElementById(id);
const content = $("content"), controls = $("controls");
const tabs = [...document.querySelectorAll("[role=tab]")];
const tabNames = new Set(tabs.map(x => x.dataset.tab));
const actionNames = ["Fold", "Check", "Call", "Min-raise", "Half-pot", "Pot", "All-in"];
const phases = {
  complete: "Завершён", failed: "Ошибка", train: "Обучение", worker: "Воркер",
  "cohort-matched-regret": "Траверс A/B/C", "cohort-chip-regret": "Траверс Chip EV",
  "value-validation": "Валидация Value", "monitor-holdout": "Контрольная выборка",
  "matched-arena": "Независимая арена",
};
const metrics = {
  teacher_action_top1: "Совпадение с учителем", regret_action_top1: "Совпадение лучшего regret-действия",
  policy_cross_entropy: "Cross-entropy", regret_rmse: "Regret RMSE",
};
const int = x => Number.isFinite(x) ? x.toLocaleString("ru-RU") : "—";
const num = (x, n = 3) => Number.isFinite(x) ? x.toFixed(n) : "—";
const pct = x => Number.isFinite(x) ? `${num(x * 100, 1)}%` : "—";
const mib = x => Number.isFinite(x) ? `${num(x / 1048576, 0)} МиБ` : "—";
const prefsKey = "pokerlab-monitor-v1";
let prefs = { line: "all", head: "policy", format: "all", street: "all", source: "expected" };
try { Object.assign(prefs, JSON.parse(localStorage.getItem(prefsKey) || "{}")); } catch { /* storage optional */ }
let active = tabNames.has(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
let latest, instance, measures = [], history = [], generationPage = 0, selectedGen = 0, shownGeneration;
let fitPoints = [], cursor, work, epoch = 0, lastKey = "", queued = false;

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

function section(title, ...items) {
  const box = el("section", undefined, "surface");
  box.append(el("h2", title), ...items);
  return box;
}
const note = s => el("p", s, "muted");

function table(headers, rows) {
  const box = el("div", undefined, "scroll"), t = el("table");
  const row = (items, tag) => {
    const r = el("tr");
    for (const item of items) {
      const cell = el(tag);
      if (item instanceof Node) cell.append(item);
      else cell.textContent = item ?? "—";
      r.append(cell);
    }
    return r;
  };
  const head = el("thead"), body = el("tbody");
  head.append(row(headers, "th"));
  for (const items of rows) body.append(row(items, "td"));
  t.append(head, body); box.append(t);
  return box;
}

function cards(items) {
  const box = el("div", undefined, "cards");
  for (const [label, value] of items) {
    const tile = el("div", undefined, "surface");
    tile.append(el("small", label), el("strong", value ?? "—", "card-value"));
    box.append(tile);
  }
  return box;
}

function select(label, key, options) {
  const n = el("label", label);
  const s = el("select");
  s.setAttribute("aria-label", label);
  for (const [value, name] of options) {
    const o = el("option", name);
    o.value = value;
    s.append(o);
  }
  s.value = options.some(([x]) => x === prefs[key]) ? prefs[key] : options[0][0];
  s.addEventListener("change", () => {
    prefs[key] = s.value;
    try { localStorage.setItem(prefsKey, JSON.stringify(prefs)); } catch { /* storage optional */ }
    if (key === "line" || key === "head") { cursor = undefined; fitPoints = []; }
    refresh(true);
  });
  n.append(s);
  return n;
}

function installFilters() {
  controls.hidden = active !== "training" && active !== "actions";
  if (controls.hidden) return;
  const lines = [...new Set(measures.map(m => m.line))];
  if (lines.length && prefs.line !== "all" && !lines.includes(prefs.line)) prefs.line = "all";
  const key = `${active}/${lines.join(",")}`;
  if (controls.dataset.key === key) return;
  controls.dataset.key = key;
  controls.replaceChildren(
    select("Линия", "line", [["all", "Все"], ...lines.map(x => [x, x])]),
    select("Сеть", "head", [["policy", "Policy"], ["advantage", "Advantage"], ["value", "Value"]]),
  );
  if (active === "actions") controls.append(
    select("Формат", "format", [["all", "Все"], ["3max", "3‑Max"], ["hu", "HU"]]),
    select("Улица", "street", [["all", "Все"], ["preflop", "Префлоп"], ["flop", "Флоп"], ["turn", "Тёрн"], ["river", "Ривер"]]),
    select("Источник", "source", [["expected", "Вероятности"], ["sampled", "Сыгранные ходы"]]),
  );
}

function overview(s) {
  const p = el("progress");
  p.max = s.total || 1;
  p.value = s.total ? Math.min(s.done ?? 0, p.max) : Number(s.stage === "complete");
  const intro = section("Текущий этап", note(s.detail || "Нет текущей задачи"), p,
    el("small", s.total ? `${int(s.done)} / ${int(s.total)} · ${s.unit}` : "Фаза без счётчика прогресса"));
  const n = s.inference || {};
  content.replaceChildren(intro, cards([
    ["Запуск", s.run], ["Вариант", s.arm], ["Источник", s.source === "archive" ? "Архив" : "Текущий"],
    ["Закоммичено", int(s.committed)], ["Устройство", s.device], ["Время · с", int(Math.round(s.elapsed_seconds))],
    ["Траверсер", s.traverser || "—"], ["Узлов / с", int(Math.round(s.nodes_per_second))],
    ["Батч · среднее / пик", `${num(n.mean_batch_size, 1)} / ${int(n.max_batch_size)}`],
    ["Ожидание в очереди p95 · мс", int(n.queue_p95_ms_bucket)],
    ["Хранилище", `${s.storage} / ${s.artifact_storage}`],
    ["Возобновление", s.resumed ? `${s.recovered_generations ?? 0} поколений, ${s.reused_tasks ?? 0} задач` : "Нет"],
  ]));
}

function fitChart() {
  const box = section("Loss · последние точки", note("Среднее с начала фита. Линии между поколениями не соединяем."));
  if (!fitPoints.length) {
    box.append(note("Промежуточных точек нет. Архив содержит итоговый loss в таблице ниже."));
    return box;
  }
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 720 172");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "График loss для выбранной сети");
  const vals = fitPoints.map(x => x.loss);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const segments = new Map();
  fitPoints.forEach((x, i) => {
    const key = `${x.iteration}/${x.line}`;
    if (!segments.has(key)) segments.set(key, []);
    segments.get(key).push(`${12 + i * 690 / Math.max(1, fitPoints.length - 1)},${160 - 145 * (x.loss - lo) / (hi - lo || 1)}`);
  });
  for (const points of segments.values()) {
    if (points.length < 2) {
      const dot = document.createElementNS(svgNS, "circle");
      const [cx, cy] = points[0].split(",");
      for (const [key, value] of Object.entries({ cx, cy, r: "3", fill: "#86e7bf" })) dot.setAttribute(key, value);
      svg.append(dot);
      continue;
    }
    const line = document.createElementNS(svgNS, "polyline");
    line.setAttribute("points", points.join(" "));
    svg.append(line);
  }
  box.append(svg, el("small", `Диапазон ${num(lo, 5)} … ${num(hi, 5)} · ${fitPoints.length} точек`));
  return box;
}

const selected = () => measures.filter(s => s.head === prefs.head && (prefs.line === "all" || prefs.line === s.line));

function training() {
  const data = selected();
  const rows = data.map(x => {
    const q = x.accuracy, v = x.value?.overall;
    const acc = q?.eligible ? q.correct / q.eligible : v?.winner_top1;
    return [
      x.line, `G${x.iteration}`, x.steps ? `${int(x.step)} / ${int(x.steps)}` : "—", num(x.loss, 5),
      x.validation_iteration ? `G${x.validation_iteration}` : "—",
      q?.metric ? metrics[q.metric] : v ? "Победитель top‑1" : "—",
      pct(acc), int(q?.eligible ?? v?.boundaries),
      q?.loss_metric ? `${metrics[q.loss_metric]} · ${num(q.validation_loss, 5)}` : v ? `NLL · ${num(v.log_loss, 5)}` : "—",
      int(x.rows), mib(x.peak_allocated_bytes),
    ];
  });
  content.replaceChildren(fitChart(), section("Метрики выбранной сети",
    rows.length ? table(["Линия", "Фит", "AdamW", "Loss фита", "Оценка", "Метрика", "Accuracy", "Знаменатель", "Loss валидации", "Строки fit", "Пик GPU"], rows) : note("У выбранной сети пока нет данных.")));
}

function actions() {
  const data = selected();
  if (prefs.head === "value") {
    const rows = [];
    for (const m of data) {
      const q = ({ "all": m.value?.overall, "hu": m.value?.heads_up, "3max": m.value?.three_max })[prefs.format];
      if (q) rows.push([m.line, `G${m.validation_iteration}`, int(q.boundaries), num(q.value_brier, 4), num(q.chip_share_brier, 4), pct(q.winner_top1)]);
    }
    const bins = data.flatMap(m => {
      const q = ({ "all": m.value?.overall, "hu": m.value?.heads_up, "3max": m.value?.three_max })[prefs.format];
      return (q?.probability_bins || []).filter(b => b.seats > 0).map(b =>
        [m.line, `${b.bin * 10}–${(b.bin + 1) * 10}%`, int(b.seats), pct(b.probability_sum / b.seats), pct(b.wins / b.seats)]);
    });
    content.replaceChildren(section("Value · вероятность первого места",
      note("Сеть не выбирает действия. Ниже — прогноз против фактического исхода, только по живым местам."),
      rows.length ? table(["Линия", "Поколение", "Границ", "Brier Value", "Brier долей фишек", "Winner top‑1"], rows) : note("Валидации Value пока нет."),
      bins.length ? table(["Линия", "Корзина", "Мест", "Средний прогноз", "Фактические победы"], bins) : note("Корзины прогноза не записаны в этом снимке.")));
    return;
  }
  const totals = actionNames.map(() => 0), opportunities = actionNames.map(() => 0);
  let n = 0;
  const rows = [];
  for (const m of data) {
    const accepted = (m.actions || []).filter(g => g.source === prefs.source &&
      (prefs.format === "all" || g.format === prefs.format) && (prefs.street === "all" || g.street === prefs.street));
    for (const g of accepted) {
      n += g.decisions;
      g.actions.forEach((v, i) => totals[i] += v);
      g.opportunities.forEach((v, i) => opportunities[i] += v);
      rows.push([m.line, `G${m.validation_iteration}`, g.format, g.street, int(g.decisions), ...g.actions.map(v => pct(v / g.decisions))]);
    }
  }
  if (!n) {
    content.replaceChildren(section("Распределение действий", note("Нет наблюдений для выбранных фильтров.")));
    return;
  }
  const bars = el("div", undefined, "bars");
  totals.forEach((v, i) => {
    const row = el("div", undefined, "bar"), p = el("progress");
    p.max = 1; p.value = v / n;
    p.setAttribute("aria-label", actionNames[i]);
    row.title = `Легальных возможностей: ${int(opportunities[i])}`;
    row.append(el("span", actionNames[i]), p, el("output", pct(v / n))); bars.append(row);
  });
  const subtitle = prefs.source === "sampled" ? "Из сыгранных отложенных турниров." : "Средняя вероятность на общих отложенных ситуациях.";
  content.replaceChildren(section("Распределение действий", note(`${subtitle} Знаменатель: ${int(n)} решений.`), bars),
    section("Разбивка", table(["Линия", "Оценка", "Формат", "Улица", "N", ...actionNames], rows)));
}

function generationsPicker() {
  const bar = el("div", undefined, "controls");
  for (const g of history) {
    const b = el("button", `G${g.iteration}`);
    b.setAttribute("aria-pressed", String(g.iteration === (selectedGen || latest.committed)));
    b.addEventListener("click", () => { selectedGen = g.iteration; refresh(true); });
    bar.append(b);
  }
  if (generationPage) {
    const b = el("button", "Ранние поколения →");
    b.addEventListener("click", () => { selectedGen = -generationPage; refresh(true); });
    bar.append(b);
  }
  if (selectedGen) {
    const b = el("button", "Последнее");
    b.addEventListener("click", () => { selectedGen = 0; refresh(true); });
    bar.prepend(b);
  }
  return bar;
}

function traversalCounters(s) {
  return cards([
    ["Узлов", int(s.nodes)], ["Строк", int(s.examples)], ["gRPC повторы", int(s.traversal?.retries)],
    ["Запросов в работе", int(s.traversal?.inference_in_flight)], ["Пик батча", int(s.inference?.max_batch_size)],
  ]);
}

function traversal() {
  const g = shownGeneration;
  const items = (g?.population?.candidates || []).flatMap(({ member: m }) =>
    (m.dataset_stages || []).map(x => {
      const h = x.regret_hand_bands, q = x.matched_hand_regret;
      return [m.lineage, x.kind, int(x.roots), int(h?.reached?.reduce((a, b) => a + b, 0)),
        int(x.examples), int(q?.chip_leaves), int(q?.rollout_leaves), int(q?.value_leaves), int(q?.exact_leaves),
        int(q?.aborted_roots ?? x.hand_chip_regret?.aborted_roots),
        num(x.inference?.query_weighted_median_batch_size ?? x.inference?.mean_batch_size, 1)];
    }));
  const counters = el("div");
  counters.id = "traversal-live";
  counters.append(traversalCounters(latest));
  content.replaceChildren(section("Траверс · текущая фаза", counters), section(g ? `Данные поколения G${g.iteration}` : "Поколения", generationsPicker(),
    g ? note(g.population?.joint_regret_seconds ? `Общий сбор regret: ${num(g.population.joint_regret_seconds, 2)} с` : "Отдельные фазы сборки") : note("Нет закоммиченных поколений."),
    items.length ? table(["Линия", "Фаза", "Корни", "Достигли", "Строки", "Chip", "Rollout", "Value", "Точные 0/1", "Отмены", "Батч"], items) : note("Отдельных квитанций пока нет.")));
}

function arena() {
  const g = shownGeneration;
  const measured = g?.population?.matched_arena;
  const scores = [
    ...(g?.results || []).map(s => ["single", s]),
    ...(g?.population?.candidates || []).flatMap(c => (c.selection_scores || []).map(s => [c.member.lineage, s])),
  ];
  const data = scores.map(([line, s]) => {
    const ci = s.delta_pct_points_ci95;
    return [line, s.lineup, int(s.seed_blocks), `${num(s.win_pct, 2)}%`, num(s.delta_pct_points, 2),
      ci ? `${num(ci[0], 2)} … ${num(ci[1], 2)}` : "—"];
  });
  const matched = ["chip", "rollout", "value"].includes(latest.arm);
  const absolute = (measured?.lines || []).flatMap(line => line.lineups.map(s =>
    [line.lineage, s.lineup, int(measured.seed_blocks), `${num(s.win_pct, 2)}%`,
      (s.win_pct_ci95 || []).map(x => num(x, 2)).join(" … ")]));
  const paired = (measured?.paired_by_mode || []).map(s => [
    s.lineup, int(s.seed_blocks), `${num(s.win_pct, 2)}%`, `${num(s.base_win_pct, 2)}%`,
    num(s.delta_pct_points, 2), (s.delta_pct_points_ci95 || []).map(x => num(x, 2)).join(" … "),
  ]);
  const n = latest.committed;
  const recent = count => n ? `G${Math.max(1, n - count + 1)}–G${n}` : "—";
  content.replaceChildren(section(g ? `Арена G${g.iteration}` : "Арена", generationsPicker(),
    paired.length ? table(["Формат", "Seed-блоков", "Первые места B", `База G${measured.baseline_generation}`, "Δ п.п.", "Парный 95% ДИ"], paired)
      : absolute.length ? table(["Линия", "Состав", "Seed-блоков", "Первые места", "95% ДИ"], absolute)
      : data.length ? table(["Линия", "Состав", "Seed-блоков", "Первые места", "Δ п.п.", "95% ДИ"], data)
      : note("Арена для этого поколения не записана. Loss и accuracy не заменяют турнирный результат.")),
    section("Политика хранения", cards([
      ["Живые веса", matched ? recent(3) : "По исходному рецепту"],
      ["Regret replay", matched ? recent(2) : "По исходному рецепту"],
      ["Вытесненные веса", matched && n > 3 ? `G1–G${n - 3} · SHA остаются` : "—"],
      ["Хранилище", latest.artifact_storage],
    ]), note("Окно рассчитано по последнему коммиту. Это не повторная физическая проверка MinIO.")));
}

async function json(path, signal) {
  const res = await fetch(path, { signal, cache: "no-store" });
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

function refresh(force = false) {
  if (!latest) return;
  if (active === "overview") { installFilters(); overview(latest); return; }
  const fitKey = active === "training" ? latest.fit_cursor : "";
  const signature = `${active}/${latest.instance}/${latest.committed}/${fitKey}/${selectedGen}/${JSON.stringify(prefs)}`;
  if (!force && signature === lastKey) {
    if (active === "traversal") $("traversal-live")?.replaceChildren(traversalCounters(latest));
    return;
  }
  lastKey = signature;
  if (work) work.abort();
  work = new AbortController();
  const { signal } = work, revision = ++epoch, pane = active;
  (async () => {
    if (pane === "training" || pane === "actions") {
      const data = await json("/api/v1/models", signal);
      if (revision !== epoch) return;
      measures = data.models || [];
      if (pane === "training") {
        const q = new URLSearchParams({ limit: "128", head: prefs.head });
        if (prefs.line !== "all") q.set("line", prefs.line);
        if (cursor !== undefined) q.set("after", String(cursor));
        const points = await json(`/api/v1/fits?${q}`, signal);
        if (revision !== epoch) return;
        fitPoints = (points.reset ? points.points : [...fitPoints, ...points.points]).slice(-128);
        cursor = points.cursor;
      }
      installFilters();
      if (pane === "training") training(); else actions();
    } else {
      const before = selectedGen < 0 ? -selectedGen : 0;
      const keepPage = selectedGen > 0 && history.some(h => h.iteration === selectedGen);
      if (!keepPage) {
        const page = await json(`/api/v1/generations?limit=12${before ? `&before=${before}` : ""}`, signal);
        if (revision !== epoch) return;
        history = page.generations; generationPage = page.next_before ?? 0;
      }
      const g = selectedGen > 0 ? selectedGen : history[0]?.iteration;
      if (before && g) selectedGen = g;
      const detail = g ? await json(`/api/v1/generations/${g}`, signal) : undefined;
      if (revision !== epoch) return;
      shownGeneration = detail;
      controls.hidden = true;
      if (pane === "traversal") traversal(); else arena();
    }
  })().catch(err => {
    if (err.name !== "AbortError" && revision === epoch) {
      lastKey = "";
      content.replaceChildren(section("Не удалось загрузить данные", note(err.message)));
    }
  });
}

function accept(s) {
  if (instance !== s.instance) {
    instance = s.instance; cursor = undefined; fitPoints = []; selectedGen = 0; history = [];
  }
  latest = s;
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const v = latest;
    $("phase").textContent = `${phases[v.stage] || v.stage} · ${v.run}${v.source === "archive" ? " · архив" : ""}`;
    $("generation").textContent = `G${v.iteration} / ${v.iterations}`;
    $("error").hidden = !v.error;
    $("error").textContent = v.error || "";
    refresh();
  });
}

function activate(name, updateHash = true) {
  active = name; lastKey = ""; controls.dataset.key = "";
  if (work) work.abort();
  epoch++;
  for (const t of tabs) {
    const selected = t.dataset.tab === name;
    t.setAttribute("aria-selected", String(selected));
    t.tabIndex = selected ? 0 : -1;
  }
  $("panel").setAttribute("aria-labelledby", `tab-${name}`);
  controls.hidden = true;
  content.replaceChildren(el("div", "Загрузка раздела…", "surface muted"));
  if (updateHash) window.history.replaceState(null, "", `#${name}`);
  refresh(true);
}

for (const tab of tabs) {
  tab.addEventListener("click", () => activate(tab.dataset.tab));
  tab.addEventListener("keydown", e => {
    const direction = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!direction && !["Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const i = e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : (tabs.indexOf(tab) + direction + tabs.length) % tabs.length;
    tabs[i].focus(); activate(tabs[i].dataset.tab);
  });
}
window.addEventListener("hashchange", () => { const t = location.hash.slice(1); if (tabNames.has(t)) activate(t, false); });

function connection(text, state) {
  $("connection").textContent = text;
  $("connection").dataset.state = state;
}
let backoff = 1000;
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/v1/stream`);
  ws.onopen = () => { backoff = 1000; connection("На связи", "online"); };
  ws.onmessage = event => { try { accept(JSON.parse(event.data)); } catch { connection("Некорректный ответ API", "offline"); } };
  ws.onerror = () => ws.close();
  ws.onclose = () => {
    connection("Нет связи · повтор", "offline");
    json("/api/v1/live").then(accept).catch(() => {});
    setTimeout(connect, backoff); backoff = Math.min(15000, backoff * 2);
  };
}
activate(active, false);
json("/api/v1/live").then(s => { if (!latest) accept(s); }).catch(() => {});
connect();

"use strict";

const $ = id => document.getElementById(id);
const content = $("content"), controls = $("controls");
const tabs = [...document.querySelectorAll("[role=tab]")];
const tabNames = new Set(tabs.map(x => x.dataset.tab));
const actionNames = ["Fold", "Check", "Call", "Min-raise", "Half-pot", "Pot", "All-in"];
const actionStreets = [["preflop", "Префлоп"], ["flop", "Флоп"], ["turn", "Тёрн"], ["river", "Ривер"]];
const actionPercent = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const phases = {
  complete: "Завершён", failed: "Ошибка", train: "Обучение", worker: "Воркер",
  collect: "Сбор траверса", holdout: "Holdout", package: "Упаковка",
  "cohort-matched-regret": "Траверс Chip EV", "cohort-chip-regret": "Траверс Chip EV",
  "cohort-prefix-bank": "Банк стартов", "cohort-prefix-selection": "Заполнение квот",
  "cohort-prefix-extra": "Добор стартов 3‑Max",
  "monitor-holdout": "Контрольная выборка",
  "matched-arena": "Независимая арена",
};
const headLabel = h => ({policy: "Policy", advantage: "Advantage", br: "BR"}[h] || h);
const metrics = {
  teacher_action_top1: "Совпадение с учителем", regret_action_top1: "Совпадение лучшего regret-действия",
  policy_cross_entropy: "Cross-entropy", regret_rmse: "Regret RMSE",
  holdout_top1: "Holdout top-1", holdout_ce: "Holdout CE",
};
const int = x => Number.isFinite(x) ? x.toLocaleString("ru-RU") : "—";
const num = (x, n = 3) => Number.isFinite(x) ? x.toFixed(n) : "—";
const pct = x => Number.isFinite(x) ? `${num(x * 100, 1)}%` : "—";
const mib = x => Number.isFinite(x) ? `${num(x / 1048576, 0)} МиБ` : "—";
const prefsKey = "pokerlab-monitor-v1";
let prefs = { line: "all", head: "policy" };
try { Object.assign(prefs, JSON.parse(localStorage.getItem(prefsKey) || "{}")); } catch { /* storage optional */ }
let active = tabNames.has(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
let latest, instance, measures = [], history = [], generationPage = 0, selectedGen = 0, shownGeneration;
let fitPoints = [], cursor, work, epoch = 0, lastKey = "", queued = false;
let coverageReports = [], traversalHistory = [], selectedTraversal = 0, compareTraversal = false;
let selectedCoverageLine = "line-00";
let coverageMetric = "trees";
const coverageTablesKey = "pokerlab-traversal-collapsed-v1";
const collapsedCoverage = new Set();
try {
  const saved = JSON.parse(localStorage.getItem(coverageTablesKey) || "[]");
  if (Array.isArray(saved)) for (const key of saved) collapsedCoverage.add(key);
} catch { /* storage optional */ }
let trendHand = "all", trendStreet = "total";
let actionHistory = [], traversalActionHistory = [];
let decisionAudits, decisionSelection;
let decisionFormat = "all";
const actionView = { generation: "0", network: "advantage:line-00", format: "all", source: "expected",
  compare: false, street: "all", action: "0" };
const traversalActionView = { generation: "0", network: "line-00", format: "all", source: "all-edges",
  compare: false, street: "all", action: "0" };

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
  prefs[key] = s.value;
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
  controls.hidden = active !== "training";
  if (controls.hidden) return;
  const lines = [...new Set(measures.map(m => m.line))];
  const heads = [...new Set(measures.map(m => m.head))];
  if (lines.length && prefs.line !== "all" && !lines.includes(prefs.line)) prefs.line = "all";
  const direct = latest.direct_advantage;
  const key = `${active}/${direct}/${lines.join(",")}/${heads.join(",")}`;
  if (controls.dataset.key === key) return;
  controls.dataset.key = key;
  controls.replaceChildren(
    select("Линия", "line", [["all", "Все"], ...lines.map(x => [x, x])]),
  );
  if (!direct) controls.append(select("Сеть", "head", (heads.length ? heads : ["policy"]).map(h => [h, headLabel(h)])));
}

function overview(s) {
  const p = el("progress");
  p.max = s.total || 1;
  p.value = s.total ? Math.min(s.done ?? 0, p.max) : Number(s.stage === "complete");
  const intro = section("Текущий этап", note(s.detail || "Нет текущей задачи"), p,
    el("small", s.total ? `${int(s.done)} / ${int(s.total)} · ${s.unit}` : "Фаза без счётчика прогресса"));
  const n = s.inference || {};
  content.replaceChildren(intro, cards([
    ["Запуск", s.run], ["Вариант", s.direct_advantage ? "Chip EV · Advantage → regret matching" : s.arm],
    ["Источник", s.source === "archive" ? "Архив" : "Текущий"],
    ["Последнее поколение", s.committed ? `G${s.committed}` : "—"],
    ...(s.parent_run ? [["Источник", `${s.parent_run} · G${s.parent_generation}`]] : []),
    ["Устройство", s.device], ["Время · с", int(Math.round(s.elapsed_seconds))],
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

const openFitCoverage = new Set();
const fitFormats = labels => ["HU", "3‑Max"].flatMap(f => labels.map(label => `${f} · ${label}`));
const fitRanks = "23456789TJQKA";
const fitCoverageLabels = {
  format_street: ["Формат × улица", fitFormats(actionStreets.map(([, label]) => label))],
  format_stack: ["Формат × эфф. стек", fitFormats(["≤5 BB", "5–10 BB", "10–20 BB", ">20 BB"])],
  hand_band: ["Номер раздачи", ["№1", "№2–6", "№7–10", "№11–15", "№16–20", "№21+"]],
  call_price: ["Цена колла", ["Без колла", "≤20%", "20–33⅓%", ">33⅓%"]],
  pot_shape: ["Тип банка", ["Двое без олл‑ина", "Трое без олл‑ина", "Есть олл‑ин", "Оспариваемый побочный"]],
  private_hand: ["Рука героя", Array.from({length: 169}, (_, i) => {
    const a = Math.floor(i / 13), b = i % 13;
    return fitRanks[Math.max(a, b)] + fitRanks[Math.min(a, b)] + (a === b ? "" : a < b ? "s" : "o");
  })],
  board_texture: ["Текстура борда", ["Префлоп", ...["Без пары", "С парой"].flatMap(pair =>
    ["разные масти", "до двух одной масти", "≥3 одной масти"].flatMap(suit =>
      [`${pair}, ${suit}`, `${pair}, ${suit}, связан`]))]],
};

function fitCoverageSection(lines) {
  const summary = table(["Линия", "Фит", "Уник. в пуле", "Уник. в фите", "Из резерва", "HU", "3‑Max",
    "Комбинации карт постфлоп: фит / пул"], lines.map(x => {
    const r = x.fit_coverage;
    const mix = r.axes[0].sampled;
    return [x.line, `G${x.iteration}`, int(r.unique_pool), int(r.sampled_rows), int(r.priority_rows || 0),
      fmtShare(coverageSum(mix.slice(0, 4)), r.sampled_rows), fmtShare(coverageSum(mix.slice(4)), r.sampled_rows),
      `${int(r.postflop_card_sampled || 0)} / ${int(r.postflop_card_pool || 0)}`];
  }));
  const details = lines.map(x => {
    const d = el("details");
    const key = `${x.line}/${x.iteration}/${x.fit_coverage.selection_sha256}`;
    d.append(el("summary", `${x.line} · G${x.iteration} · разрезы выборки`));
    const renderAxes = () => {
      if (d.children.length > 1) return;
      d.append(table(["Ось", "Группа", "Пул", "Цель", "Фит", "Доля фита"], x.fit_coverage.axes.flatMap(a => {
        const [axis, labels] = fitCoverageLabels[a.name];
        return a.available.flatMap((n, i) => n || a.sampled[i] ? [
          [axis, labels[i], int(n), int(a.goal?.[i]), int(a.sampled[i]), fmtShare(a.sampled[i], x.fit_coverage.sampled_rows)],
        ] : []);
      })));
    };
    d.open = openFitCoverage.has(key);
    if (d.open) renderAxes();
    d.addEventListener("toggle", () => {
      if (d.open) { openFitCoverage.add(key); renderAxes(); }
      else openFitCoverage.delete(key);
    });
    return d;
  });
  return section("Покрытие replay за весь фит",
    note("Без повторов наблюдений. Цели мягкие; карточные комбинации не равны числу независимых деревьев."), summary, ...details);
}

function training() {
  const data = selected();
  const rows = data.map(x => {
    const q = x.accuracy;
    const acc = q?.eligible ? q.correct / q.eligible : undefined;
    return [
      x.line, x.fit_label || `G${x.iteration}`, x.steps ? `${int(x.step)} / ${int(x.steps)}` : "—", num(x.loss, 5),
      x.validation_iteration ? (x.fit_label || `G${x.validation_iteration}`) : "—",
      q?.metric ? metrics[q.metric] : "—",
      pct(acc), int(q?.eligible),
      q?.loss_metric ? `${metrics[q.loss_metric]} · ${num(q.validation_loss, 5)}` : "—",
      num(x.entropy, 5), int(x.rows), int(x.effective_batch_size), mib(x.peak_allocated_bytes),
    ];
  });
  content.replaceChildren(fitChart(), section("Метрики выбранной сети",
    rows.length ? table(["Линия", "Фит", "AdamW", "Loss фита", "Оценка", "Метрика", "Accuracy", "Знаменатель", "Loss валидации", "Entropy", "Строк в пуле", "Эфф. батч", "Пик GPU"], rows) : note("У выбранной сети пока нет данных.")));
  const replays = data.filter(x => x.three_max_replay && x.validation_iteration === x.iteration);
  if (replays.length) {
    content.append(section("3‑Max в minibatch", note("Только целевые ситуации. Доля пула — от строк в reservoir до выборки, доля фита — от всех строк, прошедших через AdamW."),
      table(["Линия", "Фит", "Уник. в пуле", "Целевые: доля пула", "Целевые: доля фита", "Из них добавлено", "HU в фите", "3‑Max в фите"], replays.map(x => {
        const r = x.three_max_replay;
        const mix = r.sampled_by_format_street;
        return [x.line, `G${x.iteration}`, int(r.unique_observations), fmtShare(coverageSum(r.pool), x.rows),
          fmtShare(coverageSum(r.draws), r.sampled_rows), int(coverageSum(r.bonus)),
          mix ? fmtShare(coverageSum(mix.slice(0, 4)), r.sampled_rows) : "—",
          mix ? fmtShare(coverageSum(mix.slice(4)), r.sampled_rows) : "—"];
      }))));
  }
  const fitCoverage = data.filter(x => x.fit_coverage && x.validation_iteration === x.iteration);
  if (fitCoverage.length) content.append(fitCoverageSection(fitCoverage));
}

const actionNetworkKey = m => `${m.head}:${m.line}`;
const actionNetworkLabel = m => `${m.head === "policy" ? "Policy" : "Advantage"} · ${m.line}`;
const actionPct = (mass, n) => n ? `${actionPercent.format(100 * mass / n)}%` : "—";
const actionPP = pp => `${pp > 0 ? "+" : ""}${actionPercent.format(pp)} п.п.`;

function groupActionRows(groups, format, include) {
  const rows = new Map([...actionStreets, ["all", "Все улицы"]].map(([key, label]) => [
    key, { label, n: 0, mass: actionNames.map(() => 0), legal: actionNames.map(() => 0) },
  ]));
  const add = (r, g) => {
    r.n += g.decisions;
    g.actions.forEach((v, i) => { r.mass[i] += v; });
    g.opportunities.forEach((v, i) => { r.legal[i] += v; });
  };
  for (const g of groups || []) {
    if (!include(g.source) || (format !== "all" && g.format !== format) ||
        !rows.has(g.street) || g.street === "all") continue;
    add(rows.get(g.street), g);
    add(rows.get("all"), g);
  }
  return rows;
}

function actionRows(generation, filters) {
  const network = generation?.models.find(m => actionNetworkKey(m) === filters.network);
  return groupActionRows(network?.groups, filters.format, source => source === filters.source);
}

function actionShift(n, decisions, old, oldDecisions) {
  if (!decisions || !oldDecisions) return undefined;
  const pp = coverageDelta(n, decisions, old, oldDecisions);
  return Math.abs(pp) < 1e-9 ? 0 : pp;
}

function actionMatrix(current, previous, showLegal = true, countLabel = "Решений") {
  let peak = 0;
  for (const [key, row] of current) {
    if (!row.n || key === "all") continue;
    const before = previous?.get(key);
    row.mass.forEach((n, i) => {
      const score = previous ? actionShift(n, row.n, before.mass[i], before.n) : 100 * n / row.n;
      if (score !== undefined) peak = Math.max(peak, Math.abs(score));
    });
  }
  const cell = (mass, row, old, before, heat, legal) => {
    if (!row.n) return "—";
    const elCell = el("span", undefined, "coverage-cell");
    elCell.append(el("strong", actionPct(mass, row.n)));
    if (legal !== undefined) elCell.title = `Действие легально в ${int(legal)} из ${int(row.n)} решений`;
    if (previous) {
      const pp = actionShift(mass, row.n, old, before.n);
      const shade = heat ? coverageDeltaColor(pp, peak) : "";
      if (shade) elCell.style.setProperty("--coverage-heat", shade);
      elCell.append(el("small", pp === undefined ? "Δ —" : actionPP(pp), "coverage-change"));
    } else if (heat) {
      elCell.style.setProperty("--coverage-heat", `hsl(${coverageHue(100 * mass / row.n, peak)} 69% 25%)`);
    }
    return elCell;
  };
  const rows = Array.from(current, ([key, row]) => {
    const old = previous?.get(key);
    return [
      row.label, int(row.n),
      ...row.mass.map((n, i) => cell(n, row, old?.mass[i], old, key !== "all", showLegal ? row.legal[i] : undefined)),
      cell(coverageSum(row.mass), row, old ? coverageSum(old.mass) : 0, old, false),
    ];
  });
  const grid = table(["Улица", countLabel, ...actionNames, "Всего"], rows);
  grid.classList.add("coverage-table", "action-matrix");
  const legend = el("div", undefined, "coverage-legend");
  if (previous) {
    if (peak) legend.append(el("small", `−${actionPercent.format(peak)} п.п.`),
      el("span", undefined, "coverage-scale coverage-delta-scale"), el("small", `+${actionPercent.format(peak)} п.п.`));
    else legend.append(el("small", "Нет различий среди улиц с наблюдениями в обоих поколениях."));
  } else if (peak) {
    legend.append(el("small", "0%"), el("span", undefined, "coverage-scale"), el("small", actionPct(peak, 100)));
  }
  const matrix = el("div");
  matrix.append(legend, grid);
  return matrix;
}

function actionPicker(label, key, options, view = actionView) {
  const wrapper = el("label", label), input = el("select");
  input.setAttribute("aria-label", label);
  for (const [value, text] of options) {
    const option = el("option", text);
    option.value = value;
    input.append(option);
  }
  if (options.length && !options.some(([x]) => x === view[key])) view[key] = options[0][0];
  input.value = view[key];
  input.disabled = !options.length;
  input.addEventListener("change", () => { view[key] = input.value; actions(); });
  wrapper.append(input);
  return wrapper;
}

function actionTrend(title, view, history, rowsFor) {
  const bar = el("div", undefined, "controls");
  bar.append(actionPicker("Улица для графика", "street", [["all", "Все улицы"], ...actionStreets], view),
    actionPicker("Действие для графика", "action", actionNames.map((name, i) => [String(i), name]), view));
  const points = history.map(g => {
    const rows = rowsFor(g, view);
    const row = rows?.get(view.street);
    return [g.iteration ?? g.generation, row?.mass[Number(view.action)] || 0, row?.n || 0];
  });
  const box = section(title, bar,
    percentageGraph(points, "Доля выбранного действия по поколениям"));
  const details = el("details");
  details.append(el("summary", "Числа по поколениям"),
    table(["Поколение", "Решений", "Доля"], points.map(([g, v, n]) => [`G${g}`, int(n), actionPct(v, n)])));
  box.append(details);
  return box;
}

function traversalActionRows(generation, view) {
  const line = generation?.lines.find(l => l.line === view.network);
  if (!generation || !line || (!line.traversal_actions && !generation.protocol?.endsWith("-v3")) ||
      (view.source !== "branches" && !line.sampled_actions_complete)) return undefined;
  return groupActionRows(line.traversal_actions, view.format, source =>
    view.source === "all-edges" || (view.source === "sampled" ? source !== "branches" : source === view.source));
}

function traversalActions() {
  const box = section("Действия в regret-траверсе");
  if (!traversalActionHistory.length) {
    box.append(note("Данные появятся после сохранения regret-шардов."));
    return box;
  }
  const v = traversalActionView, picker = el("div", undefined, "controls");
  picker.append(actionPicker("Поколение траверса", "generation", [["0", "Последний собранный траверс"],
    ...traversalActionHistory.slice().reverse().map(g => [String(g.generation), `G${g.generation}`])], v));
  const g = traversalActionHistory.find(g => String(g.generation) === v.generation) || traversalActionHistory.at(-1);
  picker.append(actionPicker("Обучаемая линия", "network", g.lines.map(l => [l.line, l.line]), v));
  const line = g.lines.find(l => l.line === v.network);
  picker.append(actionPicker("Формат траверса", "format", [["all", "Все"], ["3max", "3‑Max"], ["hu", "HU"]], v));
  const modes = [["branches", "Перебранные ветки героя"]];
  if (line?.sampled_actions_complete) modes.unshift(
    ["all-edges", "Все посещённые действия"], ["sampled", "Только сэмплированные ходы"],
    ["prefix-hero", "Герой до цели"], ["prefix-opponents", "Соперники до цели"], ["tree-opponents", "Соперники в дереве"],
  );
  picker.append(actionPicker("Что считали", "source", modes, v));
  const prior = traversalActionHistory.filter(x => x.generation < g.generation).at(-1);
  const previousRows = traversalActionRows(prior, v);
  const mode = el("input");
  mode.type = "checkbox"; mode.checked = v.compare; mode.disabled = !previousRows;
  mode.addEventListener("change", () => { v.compare = mode.checked; actions(); });
  const label = el("label", previousRows ? `Сравнить с G${prior.generation}` : "Нет сопоставимого предыдущего траверса");
  label.prepend(mode); picker.append(label);
  box.append(picker);
  const current = traversalActionRows(g, v);
  if (!current) {
    box.append(note("Для этой линии данные о действиях не сохранены. Если исходные шарды уже удалены, восстановить перебор нельзя."));
    return box;
  }
  box.append(note("Считаются действия во время сбора для выбранной линии, включая шаги её соперников. Перебор героя включает все легальные ветки и не равен частоте его игры. Сэмплированные ходы — это реальные выборки из стратегий во время симуляции."));
  if (!line.sampled_actions_complete) box.append(note("Этот траверс не записывал сэмплированные ходы. Из сохранённых решений восстановлены только точные счётчики перебранных веток героя."));
  const grid = actionMatrix(current, v.compare ? previousRows : undefined, false, "Действий");
  box.append(grid);
  return box;
}

function actions() {
  if (!actionHistory.length) {
    content.replaceChildren(section("Распределение действий", note("Наблюдения будут доступны после коммита поколения.")), traversalActions());
    return;
  }
  const picker = el("div", undefined, "controls");
  picker.append(actionPicker("Поколение", "generation", [["0", "Последнее доступное"],
    ...actionHistory.slice().reverse().map(g => [String(g.iteration), `G${g.iteration}`])]));
  const generation = actionHistory.find(g => String(g.iteration) === actionView.generation) || actionHistory.at(-1);
  const networks = new Map(actionHistory.flatMap(g => g.models.map(m => [actionNetworkKey(m), actionNetworkLabel(m)])));
  picker.append(actionPicker("Нейросеть", "network", [...networks]),
    actionPicker("Формат", "format", [["all", "Все"], ["3max", "3‑Max"], ["hu", "HU"]]),
    actionPicker("Источник", "source", [["expected", "Вероятности"], ["sampled", "Сыгранные ходы"]]));
  const prior = actionHistory.filter(g => g.iteration < generation.iteration).at(-1);
  const mode = el("input");
  mode.type = "checkbox"; mode.checked = actionView.compare; mode.disabled = !prior;
  mode.addEventListener("change", () => { actionView.compare = mode.checked; actions(); });
  const label = el("label", prior ? `Сравнить с G${prior.iteration}` : "Сравнить с предыдущим");
  label.prepend(mode); picker.append(label);
  const current = actionRows(generation, actionView);
  const previous = actionView.compare && prior ? actionRows(prior, actionView) : undefined;
  const source = actionView.source === "sampled" ? "Доли сыгранных действий" : "Средние вероятности действий";
  const summary = section(`Действия G${generation.iteration} · ${networks.get(actionView.network) || "нет сети"}`, picker,
    note(`${source} на контрольных раздачах. Проценты считаются от числа решений на улице; «Все улицы» взвешено по числу решений. Прочерк означает отсутствие наблюдений.`));
  if (previous) summary.append(note("Цвет показывает изменение доли: рост — зелёный, снижение — красный, без изменения — нейтральный. Сравнение доступно только при наличии наблюдений в обоих поколениях."));
  summary.append(actionMatrix(current, previous));
  content.replaceChildren(summary, actionTrend("Динамика действий на контрольных раздачах", actionView, actionHistory, actionRows),
    traversalActions(), actionTrend("Динамика действий в regret-траверсе", traversalActionView, traversalActionHistory, traversalActionRows));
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
  if (["cohort-prefix-bank", "cohort-prefix-extra"].includes(s.stage)) {
    return cards([[s.stage === "cohort-prefix-extra" ? "Доп. префиксы 3‑Max" : "Префиксы", `G${s.iteration} · ${int(s.done)} / ${int(s.total)}`],
      ["Узлы", int(s.nodes)], ["Средний батч", num(s.inference?.mean_batch_size, 1)],
      ["Пик батча", int(s.inference?.max_batch_size)]]);
  }
  if (!["cohort-matched-regret", "cohort-chip-regret", "regret", "collect"].includes(s.stage)) {
    return note(`Сейчас не идёт сбор: ${phases[s.stage] || s.stage}. Итоги завершённого траверса остаются ниже.`);
  }
  return cards([
    ["Текущий сбор", `G${s.iteration} · ${int(s.done)} / ${int(s.total)} ${s.unit || ""}`],
    ["Узлов", int(s.nodes)], ["Строк", int(s.examples)], ["gRPC повторы", int(s.traversal?.retries)],
    ["Запросов в работе", int(s.traversal?.inference_in_flight)], ["Пик батча", int(s.inference?.max_batch_size)],
  ]);
}

const coverageStreets = ["Префлоп", "Флоп", "Тёрн", "Ривер"];
const fmtShare = (n, attempts) => attempts ? `${num(100 * n / attempts, 3)}%` : "—";
const plus = n => `${n > 0 ? "+" : ""}${n.toLocaleString("ru-RU")}`;
const coverageSum = a => a.reduce((x, y) => x + y, 0);

function coverageHue(n, peak) {
  return peak > 0 ? 120 * Math.log1p(n) / Math.log1p(peak) : 0;
}

function coverageDelta(n, attempts, old, previousAttempts) {
  return 100 * (n * previousAttempts - old * attempts) / (attempts * previousAttempts);
}

function coverageDeltaColor(pp, peak) {
  if (!pp || !peak) return "";
  const strength = Math.log1p(100 * Math.abs(pp)) / Math.log1p(100 * peak);
  return `hsl(${pp > 0 ? 120 : 0} 69% 25% / ${strength})`;
}

function coverageBasis(report) {
  return (coverageMetric === "rows" ? report?.total.rows : report?.total.attempts) || 0;
}

function coverageCell(n, report, old, previous, peak) {
  const cell = el("span", undefined, "coverage-cell");
  const basis = coverageBasis(report), oldBasis = coverageBasis(previous);
  cell.append(el("strong", int(n)), el("small", fmtShare(n, basis), "coverage-share"));
  if (previous && basis && oldBasis) {
    const pp = coverageDelta(n, basis, old, oldBasis);
    const color = peak === undefined ? "" : coverageDeltaColor(pp, peak);
    if (color) cell.style.setProperty("--coverage-heat", color);
    cell.append(el("small", `Δ ${plus(n - old)}`, "coverage-change"),
      el("small", `${pp > 0 ? "+" : ""}${num(pp, 3)} п.п.`, "coverage-change"));
  } else if (!previous && peak !== undefined) {
    cell.style.setProperty("--coverage-heat", `hsl(${coverageHue(n, peak)} 69% 25%)`);
  }
  return cell;
}

function coverageValues(h) {
  const rows = coverageMetric === "rows";
  const streets = (rows ? h?.street_rows : h?.street_trees) || [0, 0, 0, 0];
  const total = coverageSum(streets);
  return [rows ? total : h?.decision_trees || 0, ...streets, total];
}

function wholeCoverage(report) {
  const street_trees = [0, 0, 0, 0], street_rows = [0, 0, 0, 0], decision_trees_hu_3max = [0, 0];
  const street_coverage_hu_3max = Array.from({length: 2}, () => ({street_trees: [0, 0, 0, 0], street_rows: [0, 0, 0, 0]}));
  const three_way_side_pot_trees = [0, 0], pot_rows = [0, 0];
  const pruned_hu_3max = [0, 0];
  let three_max_target = 0, three_max_shortfall = 0, extra_3max_selected = 0, pruned_empty = 0;
  report?.hands.forEach(h => {
    h.street_trees.forEach((n, i) => { street_trees[i] += n; });
    h.street_rows?.forEach((n, i) => { street_rows[i] += n; });
    h.decision_trees_hu_3max?.forEach((n, i) => { decision_trees_hu_3max[i] += n; });
    h.street_coverage_hu_3max?.forEach((f, k) => {
      f.street_trees.forEach((n, i) => { street_coverage_hu_3max[k].street_trees[i] += n; });
      f.street_rows.forEach((n, i) => { street_coverage_hu_3max[k].street_rows[i] += n; });
    });
    h.three_way_side_pot_trees?.forEach((n, k) => { three_way_side_pot_trees[k] += n; });
    h.three_way_side_pot_coverage?.forEach((p, k) => { pot_rows[k] += coverageSum(p.street_rows); });
    three_max_target += h.three_max_target || 0;
    three_max_shortfall += h.three_max_shortfall || 0;
    extra_3max_selected += h.extra_3max_selected || 0;
    h.pruned_hu_3max?.forEach((n, i) => { pruned_hu_3max[i] += n; });
    pruned_empty += h.pruned_empty || 0;
  });
  return {decision_trees: report?.total.decision_trees || 0, street_trees, street_rows, decision_trees_hu_3max,
    street_coverage_hu_3max, three_way_side_pot_trees, pot_rows, three_max_target, three_max_shortfall, extra_3max_selected,
    pruned_hu_3max, pruned_empty};
}

function coverageTable(report, previous, lastHand) {
  const now = new Map(report.hands.map(h => [h.hand, h]));
  const before = new Map((previous?.hands || []).map(h => [h.hand, h]));
  const hands = Array.from({length: lastHand}, (_, i) => i + 1);
  const basis = coverageBasis(report), oldBasis = coverageBasis(previous);
  const peak = Math.max(0, ...hands.flatMap(h => coverageValues(now.get(h)).slice(1, -1).map((n, i) =>
    previous ? basis && oldBasis ? Math.abs(coverageDelta(n, basis, coverageValues(before.get(h))[i + 1], oldBasis)) : 0 : n)));
  const legend = el("div", undefined, "coverage-legend");
  if (previous) {
    if (peak) {
      legend.append(el("small", `−${num(peak, 3)} п.п. · снижение`),
        el("span", undefined, "coverage-scale coverage-delta-scale"),
        el("small", `+${num(peak, 3)} п.п. · рост`));
    } else {
      legend.append(el("small", "Доли совпали — все ячейки нейтральные."));
    }
  } else {
    legend.append(el("small", "0 · меньше"), el("span", undefined, "coverage-scale"),
      el("small", `${int(peak)} · больше`));
  }
  const row = (label, attempts, current, old, shade) => {
    const name = el("span", label);
    name.append(el("small", report.banked ? `Квота ${int(attempts)}` : `${int(attempts)} поп.`, "coverage-change"));
    if (report.banked) {
      const [hu, three] = current?.decision_trees_hu_3max || [0, 0];
      name.append(el("small", `3‑Max ${int(three)} · HU ${int(hu)}`, "coverage-change"));
      const missing = attempts - (current?.decision_trees || 0);
      if (missing > 0) name.append(el("small", `Недобор ${int(missing)}`, "coverage-change"));
      const [skipHU, skipThree] = current?.pruned_hu_3max || [0, 0];
      const skipEmpty = current?.pruned_empty || 0;
      if (skipHU || skipThree || skipEmpty) {
        const parts = [skipThree && `3‑Max ${int(skipThree)}`, skipHU && `HU ${int(skipHU)}`, skipEmpty && `пустых ${int(skipEmpty)}`];
        name.append(el("small", `Снято: ${parts.filter(Boolean).join(" · ")}`, "coverage-change"));
      }
    }
    const baseline = coverageValues(old);
    return [name, ...coverageValues(current).slice(1).map((n, i) =>
      coverageCell(n, report, baseline[i + 1], previous, shade && i < 4 ? peak : undefined)),
    ];
  };
  const rows = hands.map(h => row(`№${h}`, now.get(h)?.attempts || 0, now.get(h), before.get(h), true));
  rows.push(row("Всего", report.total.attempts, wholeCoverage(report), wholeCoverage(previous), false));
  const grid = table(["Раздача", ...coverageStreets, "Всего"], rows);
  grid.classList.add("coverage-table");
  const matrix = el("div");
  matrix.append(legend, grid);
  return matrix;
}

function networkCoverage(report, line) {
  const data = report?.lines.find(l => l.line === line);
  if (!data?.hands?.length) return undefined;
  return {generation: report.generation, total: data, hands: data.hands, banked: report.prefix_bank,
    formatStreets: report.format_streets_available, potCoverage: report.pot_coverage_available};
}

function coverageDisclosure(key, title, ...items) {
  const box = el("details", undefined, "surface coverage-disclosure");
  box.dataset.coverageDetail = key;
  box.open = !collapsedCoverage.has(key);
  box.append(el("summary", title), ...items);
  box.addEventListener("toggle", () => {
    const closed = !box.open;
    if (!box.isConnected || closed === collapsedCoverage.has(key)) return;
    if (closed) collapsedCoverage.add(key);
    else collapsedCoverage.delete(key);
    try { localStorage.setItem(coverageTablesKey, JSON.stringify([...collapsedCoverage])); } catch { /* storage optional */ }
  });
  return box;
}

function formatCoverageValues(report, hand, format) {
  return report?.formatStreets ? coverageValues(hand?.street_coverage_hu_3max?.[format]).slice(1) : undefined;
}

const formatShareColor = (n, all) => `hsl(${120 * n / all} 69% 25%)`;
const coverageHeatColumns = [...coverageStreets, "Всего"];
const coverageHeatTicks = ["П", "Ф", "Т", "Р", "Σ"];

function coverageHeatmap(key, title, data, colorAndLabel) {
  const grid = el("table", undefined, "coverage-heatmap");
  grid.dataset.format = key;
  grid.append(el("caption", title));
  const head = el("thead"), headers = el("tr"), body = el("tbody");
  const handHeader = el("th", "№");
  handHeader.scope = "col";
  handHeader.setAttribute("aria-label", "Раздача");
  headers.append(handHeader);
  for (const [i, name] of coverageHeatColumns.entries()) {
    const th = el("th", coverageHeatTicks[i]);
    th.scope = "col";
    th.title = name;
    th.setAttribute("aria-label", name);
    headers.append(th);
  }
  head.append(headers);
  grid.append(head, body);
  for (const {hand, cells} of data) {
    const tr = el("tr"), th = el("th", hand ?? "Σ");
    const name = hand === null ? "Все раздачи" : `Раздача №${hand}`;
    th.scope = "row";
    th.title = name;
    if (hand === null) th.setAttribute("aria-label", name);
    tr.append(th);
    for (const [i, cell] of cells.entries()) {
      const td = el("td"), square = el("span", undefined, "coverage-heat-square");
      const [color, description] = cell.hu === undefined ? ["", "Нет разбивки по формату"] :
        !cell.all ? ["", "Нет наблюдений"] : colorAndLabel(cell);
      const label = `${name} · ${coverageHeatColumns[i]} · ${title}: ${description}`;
      td.title = label;
      td.setAttribute("aria-label", label);
      if (color) square.style.setProperty("--heat-color", color);
      else square.dataset.empty = "";
      td.append(square);
      tr.append(td);
    }
    body.append(tr);
  }
  return grid;
}

function formatCoverageHeatmaps(report, lastHand) {
  const metric = coverageMetric === "rows" ? "строки regret" : "деревья";
  const panel = el("div", undefined, "coverage-heat-panel");
  panel.append(el("h3", `Баланс форматов · ${metric}`));
  if (!report.formatStreets) panel.append(note("У этого поколения нет разбивки по формату и улицам."));
  const hands = new Map(report.hands.map(h => [h.hand, h]));
  const totals = wholeCoverage(report);
  const data = [...Array.from({length: lastHand}, (_, i) => i + 1), null].map(hand => {
    const h = hand === null ? totals : hands.get(hand);
    const hu = formatCoverageValues(report, h, 0), three = formatCoverageValues(report, h, 1);
    return {hand, cells: coverageValues(h).slice(1).map((all, i) => ({all, hu: hu?.[i], three: three?.[i]}))};
  });
  const share = key => cell => [formatShareColor(cell[key], cell.all),
    `${int(cell[key])} из ${int(cell.all)} (${fmtShare(cell[key], cell.all)})`];
  const diff = ({all, hu, three}) => {
    const pp = 100 * (three - hu) / all;
    const neutral = "var(--coverage-balance-neutral)";
    const color = pp ? `color-mix(in srgb, ${neutral}, var(--coverage-balance-${pp > 0 ? "three" : "hu"}) ${Math.abs(pp)}%)` : neutral;
    return [color, `${pp > 0 ? "+" : ""}${num(pp)} п.п. (3‑Max ${int(three)}, HU ${int(hu)})`];
  };
  const maps = el("div", undefined, "coverage-heatmaps scroll");
  maps.append(coverageHeatmap("hu", "HU", data, share("hu")),
    coverageHeatmap("3max", "3‑Max", data, share("three")),
    coverageHeatmap("difference", "3‑Max − HU", data, diff));
  const legend = el("div", undefined, "coverage-heat-legends");
  const scale = (name, kind, marks) => {
    const row = el("div", undefined, "coverage-heat-legend");
    const key = el("span", undefined, `coverage-scale ${kind}`);
    key.setAttribute("aria-hidden", "true");
    row.append(el("small", name), el("small", marks[0]), key, el("small", marks[1]));
    return row;
  };
  legend.append(scale("Доли:", "", ["0%", "100%"]),
    scale("Разница:", "coverage-heat-difference-scale", ["−100 п.п. · HU", "+100 п.п. · 3‑Max"]),
    el("small", "Середина шкалы разницы — паритет. Пустой квадрат — нет данных."));
  panel.append(maps, legend);
  return panel;
}

function formatCoverageSection(report, previous, lastHand, format) {
  const now = new Map(report.hands.map(h => [h.hand, h]));
  const old = new Map((previous?.hands || []).map(h => [h.hand, h]));
  const hands = Array.from({length: lastHand}, (_, i) => i + 1);
  const points = hands.map(h => [`№${h}`, now.get(h), old.get(h), false]);
  const totals = wholeCoverage(report);
  points.push(["Всего", totals, wholeCoverage(previous), true]);
  const hasTreeTotals = report.formatStreets || report.banked;
  const getCells = (r, h) => formatCoverageValues(r, h, format);
  const entries = points.map(([name, h, before, total]) => ({
    name, h, total,
    current: getCells(report, h), previous: getCells(previous, before),
    shares: coverageValues(h).slice(1), previousShares: coverageValues(before).slice(1),
  }));
  const peak = Math.max(0, ...entries.flatMap(e => e.total || !e.current || !e.previous ? [] :
    e.current.slice(0, 4).map((n, i) => e.shares[i] && e.previousShares[i] ?
      Math.abs(coverageDelta(n, e.shares[i], e.previous[i], e.previousShares[i])) : 0)));
  const rows = entries.map(e => {
    const hand = el("span", e.name);
    if (hasTreeTotals) {
      const unique = e.h?.decision_trees_hu_3max?.[format] || 0;
      const n = e.h?.decision_trees || 0;
      hand.append(el("small", `Уник. ${int(unique)}${n ? ` · ${fmtShare(unique, n)}` : ""}`, "coverage-change"));
    }
    if (format === 1 && e.h?.three_max_target) {
      hand.append(el("small", `Цель ${int(e.h.three_max_target)} · Недобор ${int(e.h.three_max_shortfall || 0)}`, "coverage-change"));
      if (e.h.extra_3max_selected) hand.append(el("small", `Назначено из добора: ${int(e.h.extra_3max_selected)}`, "coverage-change"));
    }
    return [hand, ...e.shares.map((all, i) => {
      if (!e.current) return "—";
      const n = e.current[i], cell = el("span", undefined, "coverage-cell");
      cell.append(el("strong", int(n)), el("small", fmtShare(n, all), "coverage-share"));
      if (e.previous && all && e.previousShares[i]) {
        const pp = coverageDelta(n, all, e.previous[i], e.previousShares[i]);
        cell.append(el("small", `Δ ${plus(n - e.previous[i])}`, "coverage-change"),
          el("small", `${pp > 0 ? "+" : ""}${num(pp, 3)} п.п.`, "coverage-change"));
        if (!e.total && i < 4) cell.style.setProperty("--coverage-heat", coverageDeltaColor(pp, peak));
      } else if (!previous && !e.total && i < 4 && all) {
        cell.style.setProperty("--coverage-heat", formatShareColor(n, all));
      }
      return cell;
    })];
  });
  const grid = table(["Раздача", ...coverageStreets, "Всего"], rows);
  grid.classList.add("coverage-table", "format-coverage-table");
  grid.dataset.format = format === 1 ? "3max" : "hu";
  const title = format === 1 ? "3‑Max · 3 игрока" : "HU · 2 игрока";
  const explanation = report.formatStreets
    ? `Число ${coverageMetric === "rows" ? "строк" : "деревьев"} и доля от той же ячейки «Все раздачи». ${
      previous && !previous.formatStreets ? `У G${previous.generation} нет разбивки по формату; дельты недоступны.` :
      previous ? "Цвет показывает изменение доли, не силу модели." : "Цвет показывает долю от 0% до 100%, не силу модели."}`
    : "Разбивка по улицам недоступна. Прочерк — нет данных, не ноль. Известные уникальные деревья указаны в строках.";
  const box = coverageDisclosure(format === 1 ? "3max" : "hu", title, note(explanation));
  if (format === 1 && report.potCoverage) {
    const count = coverageMetric === "rows" ? totals.pot_rows : totals.three_way_side_pot_trees;
    const unit = coverageMetric === "rows" ? "строк" : "уник. деревьев";
    box.append(note(`Трое ещё претендуют на банк: ${int(count[0])} ${unit}. Оспариваемый побочный банк уже есть: ${int(count[1])} ${unit}.`));
  }
  if (format === 1 && report.total.extra_3max_prefixes) {
    box.append(note(`Проверено дополнительных естественных префиксов: ${int(report.total.extra_3max_prefixes)}.`));
  }
  box.append(grid);
  return box;
}

function percentageGraph(points, label) {
  const observed = points.filter(([, , n]) => n > 0);
  if (observed.length < 2) return note("Для графика нужно хотя бы два поколения с наблюдениями.");
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 720 170");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const part = (tag, a, text) => {
    const e = document.createElementNS(ns, tag);
    for (const [key, value] of Object.entries(a)) e.setAttribute(key, value);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const high = Math.max(1, ...observed.map(([, n, d]) => 100 * n / d));
  const first = points[0][0], last = points.at(-1)[0];
  const at = g => 54 + (g - first) * 638 / (last - first);
  const coords = points.map(([g, n, d]) => d ? [at(g), 139 - 114 * (100 * n / d) / high] : undefined);
  const text = (x, y, value, anchor = "middle") => part("text", {x, y, "text-anchor": anchor}, value);
  svg.append(text(48, 29, `${num(high, 1)}%`, "end"), text(48, 143, "0%", "end"));
  // Missing/empty cohorts are not zeroes and do not get connected by a line.
  let segment = [];
  const flush = () => {
    if (segment.length > 1) svg.append(part("polyline", {points: segment.join(" ")}));
    segment = [];
  };
  coords.forEach((p, i) => {
    if (!p || (i && points[i][0] !== points[i - 1][0] + 1)) flush();
    if (p) segment.push(p.join(","));
  });
  flush();
  const labelEvery = Math.ceil(points.length / 10);
  points.forEach(([g, n, d], i) => {
    if (i % labelEvery === 0 || i === points.length - 1) svg.append(text(at(g), 161, `G${g}`));
    if (!coords[i]) return;
    const [cx, cy] = coords[i], dot = part("circle", {cx, cy, r: 3});
    dot.append(part("title", {}, `G${g}: ${actionPct(n, d)}`));
    svg.append(dot);
  });
  return svg;
}

function coverageTrend(series, lastHand) {
  const bar = el("div", undefined, "controls");
  const picker = (label, current, values, set) => {
    const wrapper = el("label", label), input = el("select");
    for (const [key, name] of values) {
      const option = el("option", name);
      option.value = key;
      input.append(option);
    }
    input.value = current;
    input.addEventListener("change", () => { set(input.value); traversal(); });
    wrapper.append(input);
    return wrapper;
  };
  const numbers = Array.from({length: lastHand}, (_, i) => i + 1);
  if (trendHand !== "all" && !numbers.includes(Number(trendHand))) trendHand = "all";
  const sums = coverageMetric === "rows" ? [["total", "Все строки"]] :
    [["total", "Сумма по улицам"], ["unique", "Уникальные деревья"]];
  if (coverageMetric === "rows" && trendStreet === "unique") trendStreet = "total";
  bar.append(
    picker("Раздача", trendHand, [["all", "Все"], ...numbers.map(h => [String(h), `№${h}`])], x => { trendHand = x; }),
    picker("Показатель", trendStreet, [...sums, ...coverageStreets.map((s, i) => [String(i), s])], x => { trendStreet = x; }),
  );
  const points = series.map(r => {
    const h = trendHand === "all" ? wholeCoverage(r) : r.hands.find(x => String(x.hand) === trendHand);
    const data = coverageValues(h);
    const n = data[trendStreet === "total" ? 5 : trendStreet === "unique" ? 0 : 1 + Number(trendStreet)];
    return [r.generation, n, coverageBasis(r)];
  });
  const denominator = coverageMetric === "rows" ? "строк" : "попыток";
  const box = section(`Динамика покрытия · ${selectedCoverageLine}`, bar, percentageGraph(points, `Доля от ${denominator} по поколениям`));
  if (points.length) box.append(table(["Поколение", "Количество", `% от ${denominator}`],
    points.map(([g, n, d]) => [`G${g}`, int(n), fmtShare(n, d)])));
  return box;
}

function traversal() {
  const counters = el("div");
  counters.id = "traversal-live";
  counters.append(traversalCounters(latest));
  const available = [...new Set([...coverageReports.map(r => r.generation), ...traversalHistory.map(g => g.iteration)])]
    .sort((a, b) => b - a);
  const g = available.includes(selectedTraversal) ? selectedTraversal : available[0];
  const picker = el("div", undefined, "controls");
  const control = el("select");
  control.setAttribute("aria-label", "Поколение");
  const newest = el("option", "Последнее доступное");
  newest.value = "0"; control.append(newest);
  const reports = new Map(coverageReports.map(r => [r.generation, r]));
  for (const it of available) {
    const r = reports.get(it);
    const option = el("option", `G${it}${r?.parent ? " · базовый прогон" : r && it > latest.committed ? " · траверс готов" : ""}`);
    option.value = it; control.append(option);
  }
  control.value = available.includes(selectedTraversal) ? String(selectedTraversal) : "0";
  control.disabled = !available.length;
  control.addEventListener("change", () => { selectedTraversal = Number(control.value); traversal(); });
  const label = el("label", "Поколение");
  label.append(control); picker.append(label);
  const report = reports.get(g);
  const networks = report?.lines.map(l => l.line) || [];
  if (networks.length && !networks.includes(selectedCoverageLine)) selectedCoverageLine = networks[0];
  const network = el("select");
  network.setAttribute("aria-label", "Нейросеть");
  for (const line of networks) {
    const option = el("option", `Advantage · ${line}`);
    option.value = line;
    network.append(option);
  }
  network.value = selectedCoverageLine;
  network.disabled = networks.length === 0;
  network.addEventListener("change", () => { selectedCoverageLine = network.value; traversal(); });
  const netLabel = el("label", "Нейросеть");
  netLabel.append(network); picker.append(netLabel);
  const metric = el("select");
  metric.setAttribute("aria-label", "Единица покрытия");
  for (const [value, text] of [["trees", "Деревья"], ["rows", "Строки regret"]]) {
    const option = el("option", text);
    option.value = value;
    metric.append(option);
  }
  metric.value = coverageMetric;
  metric.addEventListener("change", () => { coverageMetric = metric.value; traversal(); });
  const metricLabel = el("label", "Считать");
  metricLabel.append(metric); picker.append(metricLabel);
  const series = coverageReports.map(r => networkCoverage(r, selectedCoverageLine)).filter(Boolean);
  const current = networkCoverage(report, selectedCoverageLine);
  const prev = series.filter(r => r.generation < g).at(-1);
  const delta = el("input");
  delta.type = "checkbox"; delta.checked = compareTraversal; delta.disabled = !current || !prev;
  delta.addEventListener("change", () => { compareTraversal = delta.checked; traversal(); });
  const compare = el("label", prev ? `Сравнить с G${prev.generation}` : "Сравнить с предыдущим");
  compare.prepend(delta); picker.append(compare);
  if (document.fullscreenEnabled) {
    const full = el("button", document.fullscreenElement ? "Выйти из полноэкранного режима" : "На весь экран");
    full.id = "coverage-fullscreen";
    full.type = "button";
    full.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
      } catch (err) {
        full.title = err.message;
      }
    });
    picker.append(full);
  }
  const results = section(g ? `Покрытие G${g}${networks.length ? ` · ${selectedCoverageLine}` : ""}` : "Поколения", picker);
  const live = section("Траверс · текущая фаза", counters);
  if (!current) {
    results.append(note(g ? "Матрица для этой сети ещё недоступна. Для старых поколений её можно восстановить только из сохранившихся regret-шардов."
      : "Поколение появится здесь после сохранения всех regret-шардов, не дожидаясь фита."));
    content.replaceChildren(results, live);
    return;
  }
  const t = current.total;
  if (report.parent) results.append(note(`Базовый траверс G${g} из прогона ${report.run}, до перезапуска обучения.`));
  const comparison = compareTraversal ? prev : undefined;
  // Include zero rows between targeted hand numbers and use the same
  // target range for every line of this generation.
  const currentLastHand = Math.max(0, ...report.hands.map(h => h.hand));
  const lastHand = Math.max(currentLastHand, ...(comparison?.hands || []).map(h => h.hand));
  const trendLastHand = Math.max(lastHand, ...series.flatMap(r => r.hands.map(h => h.hand)));
  results.append(formatCoverageHeatmaps(current, currentLastHand));
  const all = coverageDisclosure("all", "Все раздачи", cards([[current.banked ? "Квота деревьев" : "Попытки", int(t.attempts)],
     [current.banked ? "Траверс стартов завершён" : "Достигли целевой раздачи", `${int(t.reached)} · ${fmtShare(t.reached, t.attempts)}`],
     ["Деревья с решением", `${int(t.decision_trees)} · ${fmtShare(t.decision_trees, t.attempts)}`],
     ["Строки regret", int(t.rows)], ["Узлы", int(t.nodes)]]), note(comparison
     ? `Цвет показывает изменение доли относительно G${comparison.generation} в процентных пунктах. Снижение — красным, рост — зелёным, без изменений — нейтрально. Итоги не окрашены.`
     : coverageMetric === "rows" ? "В ячейках — строки regret и доля от всех строк выбранной сети."
     : `В ячейках — деревья с решением героя и доля от ${current.banked ? "квоты" : "попыток"} выбранной сети. Итог по улицам может считать одно дерево несколько раз.`),
     coverageTable(current, comparison, lastHand),
     note("Формат определяется живыми участниками турнира в начале раздачи, а не игроками, оставшимися в банке."));
  content.replaceChildren(results, live, all, formatCoverageSection(current, comparison, lastHand, 1),
    formatCoverageSection(current, comparison, lastHand, 0), coverageTrend(series, trendLastHand));
}

const decisionLineNames = Array.from({length: 5}, (_, i) => `line-0${i}`);

function decisionLine(row, name) {
  return row?.lines?.find(l => l.lineage === name);
}

function decisionPairs(line, fixtures) {
  if (!line) return [];
  const byCase = new Map(line.decisions.map(d => [d.fixture, d]));
  return fixtures.flatMap(f => byCase.has(f.id) ? [[f, byCase.get(f.id)]] : []);
}

function decisionScore(line, fixtures) {
  const tests = decisionPairs(line, fixtures);
  if (!tests.length) return;
  let correct = 0, mass = 0;
  for (const [f, d] of tests) {
    correct += Number(d.advantage_top_slot === f.reference_best_slot);
    mass += d.advantage_regret_matching[f.reference_best_slot];
  }
  return { tests: tests.length, correct, accuracy: correct / tests.length, mass: mass / tests.length };
}

function decisionDelta(value, previous, scale = 100) {
  if (!Number.isFinite(previous)) return "—";
  const pp = (value - previous) * scale;
  if (Math.abs(pp) < 0.05) return "0,0 п.п.";
  return `${pp > 0 ? "+" : "−"}${actionPercent.format(Math.abs(pp))} п.п.`;
}

function decisionAction(f, slot) {
  const a = f.legal_actions.find(x => x.slot === slot);
  if (!a) return slot === -1 ? "Ничья" : "—";
  const names = {fold: "Fold", check: "Check", call: "Call", min_raise: "Min-raise",
    half_pot_raise: "Half-pot", pot_raise: "Pot", all_in: "All-in"};
  return `${names[a.name] || a.name}${a.raise_to ? ` до ${a.raise_to}` : ""}`;
}

function decisionDetail(row, previous, name, fixtures) {
  const line = decisionLine(row, name), old = decisionLine(previous, name);
  if (!line) return;
  const oldByCase = new Map(decisionPairs(old, fixtures).map(([f, d]) => [f.id, d]));
  const points = decisionPairs(line, fixtures).map(([f, d]) => {
    const before = oldByCase.get(f.id), best = f.reference_best_slot;
    const mass = d.advantage_regret_matching[best];
    const position = el("span", f.id);
    position.append(el("small", `${f.players === 3 ? "3‑Max" : "HU"} · ${f.hero_cards.join(" ")} · ${f.board.join(" ")}`, "coverage-change"));
    return [position, decisionAction(f, best), decisionAction(f, d.advantage_top_slot), pct(mass),
      decisionDelta(mass, before?.advantage_regret_matching[best]),
      `${num(d.advantage_decision_loss_pp, 2)} п.п.`,
      decisionDelta(d.advantage_decision_loss_pp, before?.advantage_decision_loss_pp, 1)];
  });
  const box = section(`G${row.generation} · ${name}`,
    note(`SHA ${line.advantage_sha256} · цена ошибки: меньше — лучше.`),
    table(["Позиция", "Эталон", "Top‑1 сети", "P(эталона)", "Δ P", "Цена ошибки", "Δ цены"], points));
  box.id = "decision-details";
  box.tabIndex = -1;
  return box;
}

function decisions() {
  const all = decisionAudits?.fixtures || [], rows = decisionAudits?.generations || [];
  const filter = el("select");
  filter.setAttribute("aria-label", "Формат тестовых раздач");
  for (const [value, name, players] of [["all", "Все", 0], ["3max", "3‑Max", 3], ["hu", "HU", 2]]) {
    const count = players ? all.filter(f => f.players === players).length : all.length;
    const option = el("option", count ? `${name} · ${count} позиций` : name);
    option.value = value;
    filter.append(option);
  }
  filter.value = decisionFormat;
  filter.addEventListener("change", () => { decisionFormat = filter.value; decisions(); });
  const label = el("label", "Формат");
  label.append(filter);
  const fixtureFormat = {all: 0, "3max": 3, hu: 2}[decisionFormat];
  const fixtures = all.filter(f => !fixtureFormat || f.players === fixtureFormat);
  const byGen = new Map(rows.map(r => [r.generation, r]));
  const cells = rows.map(row => {
    const previous = byGen.get(row.generation - 1);
    const title = el("span", `G${row.generation}`);
    if (row.parent) title.append(el("small", "База", "coverage-change"));
    return [title, ...decisionLineNames.map(name => {
      const now = decisionScore(decisionLine(row, name), fixtures);
      if (!now) return "—";
      const old = decisionScore(decisionLine(previous, name), fixtures);
      const cell = el("button", undefined, "decision-cell");
      cell.type = "button";
      cell.setAttribute("aria-label", `Разобрать G${row.generation} · ${name}`);
      cell.setAttribute("aria-pressed", String(decisionSelection?.generation === row.generation && decisionSelection.line === name));
      cell.append(el("strong", `Top‑1 ${now.correct}/${now.tests}`), el("small", `P(эталона) ${pct(now.mass)}`));
      if (old) {
        const d = el("small", `Δ Top‑1 ${decisionDelta(now.accuracy, old.accuracy)} · Δ P ${decisionDelta(now.mass, old.mass)}`, "decision-delta");
        const pp = 100 * (now.mass - old.mass);
        if (Math.abs(pp) >= 0.05) d.dataset.trend = pp > 0 ? "up" : "down";
        cell.append(d);
      }
      cell.addEventListener("click", () => {
        decisionSelection = {generation: row.generation, line: name};
        decisions();
        $("decision-details")?.focus();
      });
      return cell;
    })];
  });
  const summary = section("Точность на фиксированных раздачах", el("p", "Эталон для заданного сценария, не GTO."),
    el("p", "Top‑1: эталонное действие стоит первым (ничьи не засчитываются). P(эталона): средняя вероятность эталонного действия. Дельта — к предыдущему поколению той же сети.", "muted"),
    el("div", undefined, "controls"));
  summary.lastElementChild.append(label);
  if (fixtures.length) {
    summary.append(note(`${fixtures.length} фиксированных ${fixtures.length === 3 ? "позиции" : "позиций"} на ривере · ${int(decisionAudits.blocks_per_case)} симуляций на позицию.`));
  } else {
    summary.append(note("Проверок для выбранного формата пока нет. Прочерк означает отсутствующий отчёт, а не нулевую точность."));
  }
  if (rows.length) summary.append(table(["Поколение", ...decisionLineNames], cells));
  const chosen = decisionSelection && byGen.get(decisionSelection.generation);
  const detail = chosen && decisionDetail(chosen, byGen.get(chosen.generation - 1), decisionSelection.line, fixtures);
  content.replaceChildren(summary, ...(detail ? [detail] : []));
}

function arena() {
  const g = shownGeneration;
  const measured = g?.population?.matched_arena;
  const scores = [
    ...(g?.results || []).map(s => [s.label || "single", s]),
    ...(g?.population?.candidates || []).flatMap(c => (c.selection_scores || []).map(s => [c.member.lineage, s])),
  ];
  const detail = el("div", undefined, "surface muted");
  detail.textContent = "Нажмите строку набора или кнопку «Детали», чтобы увидеть статистику каждого игрока.";
  const showDetail = (line, s) => {
    if (!s.players?.length) {
      detail.className = "surface muted";
      detail.textContent = "Для этого набора нет детализации по игрокам.";
      return;
    }
    const players = s.players.map(p => [
      p.name || p.path, `${num(100 * p.win_rate, 2)}%`, int(p.wins),
      num(p.bb_per_hand, 4), int(p.hands), int(p.profit_chips),
    ]);
    detail.className = "surface";
    detail.replaceChildren(el("h3", `${line} · ${s.lineup || ""}`),
      table(["Игрок", "Первые места", "Побед", "bb/hand", "Рук", "Профит"], players));
  };
  const data = scores.map(([line, s]) => {
    const ci = s.delta_pct_points_ci95;
    const button = el("button", "Детали", "pill");
    button.type = "button";
    button.addEventListener("click", event => { event.stopPropagation(); showDetail(line, s); });
    return [line, s.lineup, int(s.seed_blocks), `${num(s.win_pct, 2)}%`, num(s.bb_per_hand, 4),
      num(s.delta_pct_points, 2), ci ? `${num(ci[0], 2)} … ${num(ci[1], 2)}` : "—", button];
  });
  const matched = latest.arm === "chip";
  const absolute = (measured?.lines || []).flatMap(line => line.lineups.map(s =>
    [line.lineage, s.lineup, int(measured.seed_blocks), `${num(s.win_pct, 2)}%`,
      (s.win_pct_ci95 || []).map(x => num(x, 2)).join(" … ")]));
  const first = latest.parent_generation || 1;
  const n = latest.committed || latest.parent_generation;
  const recent = count => n ? `G${Math.max(first, n - count + 1)}–G${n}` : "—";
  const grid = absolute.length
    ? table(["Линия", "Состав", "Seed-блоков", "Первые места", "95% ДИ"], absolute)
    : data.length
      ? table(["Набор", "Состав", "Seed-блоков", "Первые места", "bb/hand", "Δ п.п.", "95% ДИ", ""], data)
      : undefined;
  if (grid && data.length) {
    const bodyRows = [...grid.querySelectorAll("tbody tr")];
    data.forEach(([line, s], i) => {
      const row = bodyRows[i];
      if (!row) return;
      row.style.cursor = "pointer";
      row.addEventListener("click", () => showDetail(line, s));
    });
  }
  content.replaceChildren(section(g ? `Арена G${g.iteration}` : "Арена", generationsPicker(),
    grid || note("Арена для этого поколения не записана. Loss и accuracy не заменяют турнирный результат."),
    grid ? detail : document.createDocumentFragment()),
    section("Политика хранения", cards([
      ["Живые веса", matched ? recent(3) : "По исходному рецепту"],
      ["Regret replay", matched ? recent(2) : "По исходному рецепту"],
      ["Вытесненные веса", matched && n - 3 >= first ? `G${first}–G${n - 3} · SHA остаются` : "—"],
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
  if (latest.direct_advantage) prefs.head = "advantage";
  if (active === "overview") { installFilters(); overview(latest); return; }
  const fitKey = active === "training" ? latest.fit_cursor : "";
  const coverageKey = active === "traversal" ? `${latest.coverage_revision}/${latest.iteration}/${latest.stage}` : "";
  const actionKey = active === "actions" ? `${latest.actions_through}/${latest.coverage_revision}` : "";
  const decisionKey = active === "decisions" ? latest.decision_revision : "";
  const signature = `${active}/${latest.instance}/${latest.committed}/${fitKey}/${coverageKey}/${actionKey}/${decisionKey}/${selectedGen}/${JSON.stringify(prefs)}`;
  if (!force && signature === lastKey) {
    if (active === "traversal") $("traversal-live")?.replaceChildren(traversalCounters(latest));
    return;
  }
  lastKey = signature;
  if (work) work.abort();
  work = new AbortController();
  const { signal } = work, revision = ++epoch, pane = active;
  (async () => {
    if (pane === "training") {
      const data = await json("/api/v1/models", signal);
      if (revision !== epoch) return;
      measures = data.models || [];
      const q = new URLSearchParams({ limit: "128", head: prefs.head });
      if (prefs.line !== "all") q.set("line", prefs.line);
      if (cursor !== undefined) q.set("after", String(cursor));
      const points = await json(`/api/v1/fits?${q}`, signal);
      if (revision !== epoch) return;
      fitPoints = (points.reset ? points.points : [...fitPoints, ...points.points]).slice(-128);
      cursor = points.cursor;
      installFilters();
      training();
    } else if (pane === "decisions") {
      const data = await json("/api/v1/decision-audits", signal);
      if (revision !== epoch) return;
      decisionAudits = data;
      controls.hidden = true;
      decisions();
    } else if (pane === "actions") {
      const [data, coverage] = await Promise.all([json("/api/v1/actions", signal), json("/api/v1/traversal", signal)]);
      if (revision !== epoch) return;
      actionHistory = data.generations || [];
      traversalActionHistory = coverage.generations || [];
      controls.hidden = true;
      actions();
    } else if (pane === "traversal") {
      const [coverage, page] = await Promise.all([
        json("/api/v1/traversal", signal), json("/api/v1/generations?limit=50", signal),
      ]);
      if (revision !== epoch) return;
      coverageReports = coverage.generations || [];
      traversalHistory = page.generations || [];
      controls.hidden = true;
      traversal();
    } else {
      const before = selectedGen < 0 ? -selectedGen : 0;
      const keepPage = selectedGen > 0 && history.some(h => h.iteration === selectedGen);
      if (!keepPage) {
        const page = await json(`/api/v1/generations?limit=12${before ? `&before=${before}` : ""}`, signal);
        if (revision !== epoch) return;
        history = page.generations; generationPage = page.next_before ?? 0;
      }
      const g = selectedGen > 0 ? selectedGen : (latest.committed || history[0]?.iteration);
      if (before && g) selectedGen = g;
      const detail = g ? await json(`/api/v1/generations/${g}`, signal) : undefined;
      if (revision !== epoch) return;
      shownGeneration = detail;
      controls.hidden = true;
      arena();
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
    if (latest?.run !== s.run) {
      selectedTraversal = 0;
      actionView.generation = "0";
      traversalActionView.generation = "0";
      decisionSelection = undefined;
    }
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
  document.body.dataset.pane = name;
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
document.addEventListener("fullscreenchange", () => {
  const full = $("coverage-fullscreen");
  if (full) full.textContent = document.fullscreenElement ? "Выйти из полноэкранного режима" : "На весь экран";
});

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

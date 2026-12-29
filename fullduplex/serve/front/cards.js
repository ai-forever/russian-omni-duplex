const tools = document.getElementById("tools");
const count = document.getElementById("count");
const routeMaps = new Map();
let leaflet;
const labels = {
  get_weather: "Погода",
  knowledge__solve_math: "Уравнения и графики",
  knowledge__right_triangle: "Геометрия",
  knowledge__wiki_lookup: "Википедия",
  routes__plan_route: "Маршруты",
};
const examples = {
  get_weather: "Какая погода в Казани?",
  knowledge__solve_math: "Построй график синуса.",
  knowledge__wiki_lookup: "Найди статью о Байкале.",
  routes__plan_route: "Как дойти от Кремля до Большого театра?",
};
function add(parent, tag, text, cls) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (cls) item.className = cls;
  parent.append(item);
  return item;
}

export function resetTools(enabled, names) {
  for (const map of routeMaps.values()) map.remove();
  routeMaps.clear();
  tools.replaceChildren();
  document.getElementById("heading").textContent = enabled ? "Инструменты" : "Обычный разговор";
  count.hidden = !enabled;
  count.textContent = 0;
  if (!enabled)
    return add(tools, "p", "Говорите свободно. Можно перебивать и менять тему разговора.");
  for (const name of names) {
    const row = add(tools, "div", "", "ot-capability");
    const text = add(row, "div", "");
    add(text, "h3", labels[name] || name);
    if (examples[name]) add(text, "p", examples[name]);
  }
}
function link(card, name, url) {
  if (!/^https?:\/\//i.test(url)) return;
  const a = add(card, "a", name);
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
}
function plot(card, points, equalScale = false) {
  const valid = points.filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.y));
  if (valid.length < 2) return;
  const canvas = add(card, "canvas", "");
  canvas.width = 600;
  canvas.height = 260;
  const ctx = canvas.getContext("2d");
  const scale = (key, len) => {
    const values = valid.map((p) => p[key]);
    const lo = Math.min(...values), hi = Math.max(...values);
    return { center: (lo + hi) / 2, step: (len - 40) / (hi - lo || 1) };
  };
  const xs = scale("x", 600), ys = scale("y", 260);
  if (equalScale) xs.step = ys.step = Math.min(xs.step, ys.step);
  const x = (v) => 300 + (v - xs.center) * xs.step;
  const y = (v) => 130 + (v - ys.center) * ys.step;
  ctx.strokeStyle = "#dbe1ec";
  ctx.beginPath();
  ctx.moveTo(0, 260 - y(0));
  ctx.lineTo(600, 260 - y(0));
  ctx.moveTo(x(0), 0);
  ctx.lineTo(x(0), 260);
  ctx.stroke();
  ctx.strokeStyle = "#5160df";
  ctx.lineWidth = 3;
  ctx.beginPath();
  let connected = false;
  for (const p of points) {
    if (!Number.isFinite(p?.x) || !Number.isFinite(p?.y)) {
      connected = false;
      continue;
    }
    if (connected) ctx.lineTo(x(p.x), 260 - y(p.y));
    else ctx.moveTo(x(p.x), 260 - y(p.y));
    connected = true;
  }
  ctx.stroke();
}
function loadLeaflet() {
  const base = "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.";
  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = base + "css";
  css.integrity = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=";
  const js = document.createElement("script");
  js.src = base + "js";
  js.integrity = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=";
  function load(node) {
    return new Promise((resolve, reject) => {
      node.crossOrigin = "anonymous";
      node.onload = resolve;
      node.onerror = reject;
      document.head.append(node);
    });
  }
  return Promise.all([load(css), load(js)]).catch((error) => {
    css.remove();
    js.remove();
    leaflet = null;
    throw error;
  });
}
async function route(card, view) {
  const points = [];
  for (const point of view.coordinates.slice(0, 5000)) {
    if (!Array.isArray(point)) return;
    const [lon, lat] = point;
    if (!Number.isFinite(lon) || !Number.isFinite(lat) || Math.abs(lat) > 90 || Math.abs(lon) > 180)
      return;
    points.push([lat, lon]);
  }
  if (points.length < 2) return;
  const container = add(card, "div", "", "route-map");
  container.setAttribute("aria-label", "Карта маршрута");
  container.hidden = true;
  const notice = add(card, "p", "Не удалось загрузить карту улиц.");
  notice.hidden = true;
  function unavailable() {
    if (!container.isConnected) return;
    routeMaps.get(card)?.remove();
    routeMaps.delete(card);
    container.hidden = true;
    notice.hidden = false;
  }
  try {
    leaflet ??= loadLeaflet();
    await leaflet;
    if (!container.isConnected) return;
    container.hidden = false;
    drawMap(card, container, unavailable, points);
  } catch {
    unavailable();
  }
}
function drawMap(card, container, unavailable, points) {
  const L = window.L;
  const map = L.map(container, { scrollWheelZoom: false, zoomAnimation: false });
  routeMaps.set(card, map);
  map.attributionControl.setPrefix(false);
  map.zoomControl.setPosition("topright");
  const line = { interactive: false, color: "#fff", weight: 8 };
  L.polyline(points, line).addTo(map);
  const path = L.polyline(points, { ...line, color: "#4556d8", weight: 5 }).addTo(map);
  for (const [position, label] of [[points[0], "А"], [points.at(-1), "Б"]]) {
    L.marker(position, {
      icon: L.divIcon({ className: "route-pin", html: label, iconSize: [24, 24] }),
      title: label === "А" ? "Начало маршрута" : "Конец маршрута",
    }).addTo(map);
  }
  const fit = () => map.fitBounds(path.getBounds(), { padding: [36, 36], maxZoom: 17 });
  fit();
  map.on("resize", fit);
  let loadedZoom;
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors',
  })
    .on("tileload", ({ coords }) => { loadedZoom = coords.z; })
    .on("load", () => { if (loadedZoom !== map.getZoom()) queueMicrotask(unavailable); })
    .addTo(map);
}

export function renderTool(event) {
  let card = document.getElementById("tool-" + event.id);
  // Providers may reuse call IDs in later rounds of the conversation.
  if (card && event.type === "tool.start") {
    card.removeAttribute("id");
    card = null;
  }
  if (!card) {
    if (+count.textContent === 0) tools.replaceChildren();
    count.textContent = +count.textContent + 1;
    card = add(tools, "article", "", "ot-tool-card");
    card.id = "tool-" + event.id;
    tools.prepend(card);
  }
  routeMaps.get(card)?.remove();
  routeMaps.delete(card);
  card.replaceChildren();
  add(card, "strong", labels[event.name] || event.name);
  if (event.type !== "tool.result") {
    if (event.cancelled) return add(card, "p", "Отменено");
    return add(card, "p", event.type === "tool.start" ? "Выполняется…" : "Не удалось получить данные");
  }
  const r = event.result || {};
  const view = r._view || {};
  const steps = Array.isArray(r.steps) ? r.steps : [];
  if (r.current) {
    add(card, "p", r.city + " · " + r.current.temperature_c + " °C · " + r.current.condition);
    for (const day of Array.isArray(r.daily) ? r.daily : []) {
      if (!day) continue;
      add(card, "p", day.date + " · " + day.min_c + "…" + day.max_c + " °C · " + day.condition);
    }
  }
  if (r.result || r.summary || r.message) add(card, "p", r.result || r.summary || r.message);
  for (const step of steps) add(card, "p", step);
  for (const item of Array.isArray(r.items) ? r.items : []) {
    if (!item) continue;
    const row = add(card, "p", "");
    link(row, item.title, item.url);
    add(row, "span", " " + (item.snippet || ""));
  }
  if (r.source?.url) link(card, r.source.name, r.source.url);
  if (Array.isArray(view.plot?.points)) plot(card, view.plot.points);
  if (Array.isArray(view.vertices) && view.vertices.length)
    plot(card, [...view.vertices, view.vertices[0]], true);
  if (view.kind === "route") {
    if (Array.isArray(view.coordinates)) route(card, view);
    if (!steps.length && Array.isArray(view.steps) && view.steps.length) {
      const details = add(card, "details", "");
      add(details, "summary", "Шаги маршрута");
      for (const step of view.steps) add(details, "p", step);
    }
  }
  if (view.map_url) link(card, "Открыть на карте", view.map_url);
  if (view.attribution) add(card, "p", view.attribution);
  const details = add(card, "details", "");
  add(details, "summary", "Данные инструмента");
  add(details, "p", JSON.stringify(r, null, 2));
}

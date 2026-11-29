/* Alerta Chacra 3 km — static client. Reads data/*.json produced by `python -m app.build`. */
"use strict";

const FROST_COLORS = [null, "--frost-1", "--frost-2", "--frost-3", "--frost-4"];
const BURN_COLORS = ["--burn-0", "--burn-1", "--burn-2", "--burn-3"];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const $ = (id) => document.getElementById(id);

let D = null;          // current payload
let overlay = null;
let markers = null;
let selected = null;

const map = L.map("map", { zoomControl: true, scrollWheelZoom: true }).setView([-9.3, -77.55], 9);
L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
  maxZoom: 15,
  attribution: "Mapa © OpenTopoMap (CC-BY-SA) · datos © OpenStreetMap",
}).addTo(map);
const styleEl = document.createElement("style");
styleEl.textContent = ".px{image-rendering:pixelated;image-rendering:crisp-edges}";
document.head.appendChild(styleEl);

/* ---------- colour scales ---------- */
function hexToRgb(h) {
  const n = parseInt(h.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function ramp(stops, x) {             // stops: [[value, "#hex"], ...]
  if (x <= stops[0][0]) return hexToRgb(stops[0][1]);
  for (let k = 1; k < stops.length; k++) {
    if (x <= stops[k][0]) {
      const [x0, c0] = stops[k - 1], [x1, c1] = stops[k];
      const a = hexToRgb(c0), b = hexToRgb(c1), f = (x - x0) / (x1 - x0);
      return a.map((v, i) => Math.round(v + f * (b[i] - v)));
    }
  }
  return hexToRgb(stops[stops.length - 1][1]);
}
const T_STOPS = [[-10, "#3b0f70"], [-5, "#2166ac"], [0, "#67a9cf"], [5, "#d1e5f0"], [10, "#fddbc7"], [18, "#ef8a62"], [26, "#b2182b"]];
const RH_STOPS = [[0, "#8c510a"], [30, "#d8b365"], [60, "#c7eae5"], [100, "#01665e"]];
const W_STOPS = [[0, "#f7fcf5"], [4, "#a1d99b"], [8, "#31a354"], [12, "#006d2c"], [18, "#00441b"]];

function frostTier(t) {
  const off = D.meta.frost_offset || 0;      // calibrated warning rule (see verification tab)
  return D.meta.frost_levels.reduce((n, lv) => n + (t <= lv + off ? 1 : 0), 0);
}
function burnClass(f) {
  return D.meta.burn_levels.reduce((n, lv) => n + (f >= lv ? 1 : 0), 0);
}

/* ---------- layer rendering ---------- */
function layerValues() {
  const layer = $("layer").value, k = +$("when").value;
  if (layer === "frost") return { kind: "frost", v: D.nights[k].tmin.map((x) => x / 10) };
  if (layer === "burn") return { kind: "burn", v: D.days[k].ffwi_max };
  if (layer === "t") return { kind: "t", v: D.hourly.t[k].map((x) => x / 10) };
  if (layer === "rh") return { kind: "rh", v: D.hourly.rh[k] };
  return { kind: "wind", v: D.hourly.wind[k].map((x) => x / 10) };
}

function colorFor(kind, x) {
  if (kind === "frost") {
    const tier = frostTier(x);
    return tier ? [...hexToRgb(css(FROST_COLORS[tier])), 200] : [0, 0, 0, 0];
  }
  if (kind === "burn") {
    const c = burnClass(x);
    return [...hexToRgb(css(BURN_COLORS[c])), c === 0 ? 70 : 190];
  }
  if (kind === "t") return [...ramp(T_STOPS, x), 175];
  if (kind === "rh") return [...ramp(RH_STOPS, x), 175];
  return [...ramp(W_STOPS, x), 175];
}

function draw() {
  if (!D) return;
  const { rows, cols, lat, lon } = D.meta;
  const { kind, v } = layerValues();
  const cv = document.createElement("canvas");
  cv.width = cols; cv.height = rows;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const rgba = colorFor(kind, v[r * cols + c]);
      const o = ((rows - 1 - r) * cols + c) * 4;      // row 0 of the data is the south edge
      img.data.set(rgba, o);
    }
  }
  ctx.putImageData(img, 0, 0);
  const dlat = (lat[1] - lat[0]) / (rows - 1) / 2, dlon = (lon[1] - lon[0]) / (cols - 1) / 2;
  const bounds = [[lat[0] - dlat, lon[0] - dlon], [lat[1] + dlat, lon[1] + dlon]];
  if (!overlay) map.fitBounds(bounds, { padding: [10, 10] });
  if (overlay) overlay.remove();
  overlay = L.imageOverlay(cv.toDataURL(), bounds, { opacity: 0.85, className: "px", interactive: false }).addTo(map);
  if (markers) markers.bringToFront();
  legend(kind);
}

function legend(kind) {
  const el = $("legend");
  if (kind === "frost") {
    el.innerHTML = "<b>Mínima de la noche</b>" + D.meta.frost_names.slice(1).map((n, i) =>
      `<div class="row"><i style="background:${css(FROST_COLORS[i + 1])}"></i>${n} (≤ ${D.meta.frost_levels[i]} °C)</div>`).join("");
  } else if (kind === "burn") {
    el.innerHTML = "<b>Peligro de que una quema se escape</b>" + D.meta.burn_names.map((n, i) =>
      `<div class="row"><i style="background:${css(BURN_COLORS[i])}"></i>${n}</div>`).join("");
  } else {
    const [stops, title, unit] = { t: [T_STOPS, "Temperatura", "°C"], rh: [RH_STOPS, "Humedad", "%"],
      wind: [W_STOPS, "Viento", "m/s"] }[kind];
    const grad = stops.map(([x, c]) => `${c} ${(100 * (x - stops[0][0]) / (stops.at(-1)[0] - stops[0][0])).toFixed(0)}%`).join(",");
    el.innerHTML = `<b>${title} (${unit})</b><div class="bar" style="background:linear-gradient(90deg,${grad})"></div>
      <div class="ticks"><span>${stops[0][0]}</span><span>${stops.at(-1)[0]}</span></div>`;
  }
}

/* ---------- time selector ---------- */
function fillWhen() {
  const layer = $("layer").value, sel = $("when");
  let opts;
  if (layer === "frost") opts = D.nights.map((n, i) => [i, `Noche del ${n.label}`]);
  else if (layer === "burn") opts = D.days.map((d, i) => [i, d.label]);
  else opts = D.meta.hours.map((h, i) => [i, `${h} (hora de Perú)`]);
  sel.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
}

/* ---------- places ---------- */
function chip(text, colorVar) {
  const c = css(colorVar), light = colorVar === "--frost-1" || colorVar === "--burn-1";
  return `<span class="chip ${light ? "light" : ""}" style="background:${c}">${text}</span>`;
}
function worstNight(p) { return p.nights.reduce((a, n) => (n.tier > a.tier ? n : a), p.nights[0] || { tier: 0 }); }
function worstDay(p) { return p.days.reduce((a, d) => (d.level > a.level ? d : a), p.days[0] || { level: 0 }); }

function renderPlaces() {
  const score = (p) => (p.kind === "pueblo" ? 100 : 0) + worstNight(p).tier * 4 + worstDay(p).level;
  const list = [...D.places].sort((a, b) => score(b) - score(a));   // towns first, then mountain sites
  $("places").innerHTML = list.map((p) => {
    const n = worstNight(p), d = worstDay(p);
    const chips = (n.tier ? chip(D.meta.frost_names[n.tier], FROST_COLORS[n.tier]) : "") +
      (d.level !== undefined ? chip("quema " + D.meta.burn_names[d.level], BURN_COLORS[d.level]) : "");
    return `<li data-name="${p.name}"><div><div class="name">${p.name}</div>
      <div class="sub">${p.province} · ${p.alt} m${p.kind === "montaña" ? " · montaña" : ""}</div></div>
      <div class="chips">${chips}</div></li>`;
  }).join("");
  $("places").querySelectorAll("li").forEach((li) => li.addEventListener("click", () => select(li.dataset.name)));

  if (markers) markers.remove();
  markers = L.layerGroup(D.places.map((p) => {
    const n = worstNight(p);
    return L.circleMarker([p.lat, p.lon], {
      radius: 6, weight: 2, color: "#fff", fillOpacity: 1,
      fillColor: n.tier ? css(FROST_COLORS[n.tier]) : "#2f3a34",
    }).bindTooltip(p.name).on("click", () => select(p.name));
  })).addTo(map);
}

function messageBlock(text) {
  const id = "m" + Math.random().toString(36).slice(2);
  return `<div class="msg" id="${id}">${escapeHtml(text)}</div>
    <div class="actions"><a class="btn wa" target="_blank" rel="noopener"
      href="https://wa.me/?text=${encodeURIComponent(text)}">Compartir por WhatsApp</a>
    <button class="btn copy" data-copy="${id}">Copiar</button></div>`;
}
function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function select(name) {
  const p = D.places.find((x) => x.name === name);
  if (!p) return;
  selected = name;
  document.querySelectorAll("#places li").forEach((li) => li.classList.toggle("sel", li.dataset.name === name));
  const nights = p.nights.map((n) => {
    const rows = n.bands.map((b) => `<tr><td>${b.band}</td><td>${b.tmin.toFixed(1)} °C</td><td>${b.tmin_time}</td>
      <td>${b.hours_below0} h</td><td>${D.meta.frost_names[b.tier]}</td></tr>`).join("");
    return `<h4>Noche del ${n.label}</h4>${messageBlock(n.message)}
      <table class="bands"><tr><th>Zona</th><th>Mínima</th><th>Hora</th><th>Horas de helada</th><th>Nivel</th></tr>${rows}</table>`;
  }).join("");
  const days = p.days.map((d) => `<h4>${d.label}</h4>${messageBlock(d.message)}`).join("");
  $("detail").innerHTML = `<button class="close" aria-label="Cerrar">×</button>
    <h3>${p.name}</h3><div class="sub">${p.province} · píxel de 3 km a ${p.alt} m</div>
    ${p.kind === "montaña" ? `<p class="sub">Zona de montaña: los valores son del aire a 2 m promediado en 3 km, sirven para accesos y campamentos base, no para cumbres.</p>` : ""}
    <h3>Helada</h3>${nights || "<p>Sin noches completas en este pronóstico.</p>"}
    <h3>Quema</h3>${days || "<p>Sin días completos en este pronóstico.</p>"}`;
  $("detail").hidden = false;
  $("detail").querySelector(".close").onclick = () => { $("detail").hidden = true; selected = null; };
  $("detail").querySelectorAll("[data-copy]").forEach((b) => b.addEventListener("click", () => {
    navigator.clipboard?.writeText($(b.dataset.copy).textContent).then(() => { b.textContent = "Copiado"; });
  }));
  map.panTo([p.lat, p.lon]);
  $("detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- pixel popup ---------- */
map.on("click", (e) => {
  if (!D) return;
  const { rows, cols, lat, lon } = D.meta;
  const r = Math.round((e.latlng.lat - lat[0]) / (lat[1] - lat[0]) * (rows - 1));
  const c = Math.round((e.latlng.lng - lon[0]) / (lon[1] - lon[0]) * (cols - 1));
  if (r < 0 || r >= rows || c < 0 || c >= cols) return;
  const k = r * cols + c, layer = $("layer").value, w = +$("when").value;
  let body = `<b>Píxel de 3 km a ${D.dem[k]} m</b><br>`;
  if (layer === "frost") body += `Mínima de la noche: ${(D.nights[w].tmin[k] / 10).toFixed(1)} °C`;
  else if (layer === "burn") body += `Índice de Fosberg máximo: ${D.days[w].ffwi_max[k]} (${D.meta.burn_names[burnClass(D.days[w].ffwi_max[k])]})`;
  else body += `${D.meta.hours[w]}<br>Temperatura ${(D.hourly.t[w][k] / 10).toFixed(1)} °C · Humedad ${D.hourly.rh[w][k]} %
    · Viento ${(D.hourly.wind[w][k] / 10 * 3.6).toFixed(0)} km/h`;
  L.popup().setLatLng(e.latlng).setContent(body).openOn(map);
});

/* ---------- loading ---------- */
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw new Error(url + " " + r.status);
  return r.json();
}

async function load(id) {
  $("status").textContent = "Cargando…";
  try {
    D = await getJSON(id === "live" ? "data/live.json" : `data/replay-${id}.json`);
  } catch (err) {
    $("status").textContent = "No se pudo cargar este pronóstico.";
    return false;
  }
  const m = D.meta;
  $("status").textContent = m.mode === "live"
    ? `Generado ${m.generated_utc}` : `Repetición: ${m.title} (mismo modelo, GFS archivado de Open-Meteo)`;
  $("meta").textContent = `Fuente: ${m.source}`;
  fillWhen(); draw(); renderPlaces();
  if (selected) select(selected);
  return true;
}

async function loadVerification() {
  try {
    const v = await getJSON("data/verification.json");
    $("ver-intro").innerHTML = `Periodo: <b>${v.period}</b>. Referencia: ${v.reference}.
      El error típico de la temperatura de noche es <b>${v.sigma_t_night} °C</b>; con él se calcula la confianza de cada alerta.`;
    const names = Object.keys(v.frost);
    const best = (key, f) => names.reduce((a, n) => (f(v[key][n]) > f(v[key][a]) ? n : a), names[0]);
    const bf = best("frost", (x) => x.csi), bb = best("burn", (x) => x.csi);
    $("ver-tables").innerHTML = `<h3>Helada (≤ 0 °C)</h3><table class="ver"><tr><th>Pronóstico</th><th>Detección</th><th>Falsas alarmas</th><th>Índice de acierto</th><th>Error de temperatura de noche</th></tr>
      ${names.map((n) => `<tr class="${n === bf ? "best" : ""}"><td>${n}</td><td>${(100 * v.frost[n].pod).toFixed(0)} %</td>
        <td>${(100 * v.frost[n].far).toFixed(0)} %</td><td>${v.frost[n].csi.toFixed(2)}</td><td>${v.rmse_t_night[n].toFixed(2)} °C</td></tr>`).join("")}</table>
      <h3>Peligro de quema alto o muy alto</h3><table class="ver"><tr><th>Pronóstico</th><th>Detección</th><th>Falsas alarmas</th><th>Índice de acierto</th><th>Nivel exacto</th></tr>
      ${names.map((n) => `<tr class="${n === bb ? "best" : ""}"><td>${n}</td><td>${(100 * v.burn[n].pod).toFixed(0)} %</td>
        <td>${(100 * v.burn[n].far).toFixed(0)} %</td><td>${v.burn[n].csi.toFixed(2)}</td><td>${(100 * v.burn[n].exact_class).toFixed(0)} %</td></tr>`).join("")}</table>`;
  } catch (err) {
    $("ver-intro").textContent = "La verificación todavía no está disponible.";
  }
}

async function init() {
  try {
    const sc = await getJSON("data/scenarios.json");
    $("scenario").insertAdjacentHTML("beforeend",
      sc.map((s) => `<option value="${s.id}">Repetición: ${s.title}</option>`).join(""));
  } catch (err) { /* no replay scenarios yet */ }
  $("scenario").addEventListener("change", (e) => load(e.target.value));
  $("layer").addEventListener("change", () => { fillWhen(); draw(); });
  $("when").addEventListener("change", draw);
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === t.dataset.tab));
    if (t.dataset.tab === "mapa") map.invalidateSize();
  }));
  const params = new URLSearchParams(location.search);
  const first = params.get("escenario") || "live";
  if (!(await load(first)) && first === "live") {
    const opt = $("scenario").options[1];
    if (opt) { $("scenario").value = opt.value; await load(opt.value); }
  } else {
    $("scenario").value = first;
  }
  loadVerification();
}
init();

/* Alerta Chacra — static client. Reads data/*.json produced by `python -m app.build`. */
"use strict";

const FROST_COLORS = ["--green", "--frost-1", "--frost-2", "--frost-3", "--frost-4"];
const BURN_COLORS = ["--burn-0", "--burn-1", "--burn-2", "--burn-3"];
const FROST_HEAD = ["No se espera helada", "Noche muy fría: vigile", "Va a helar", "Helada fuerte", "Helada severa"];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const $ = (id) => document.getElementById(id);
const num = (x, d = 0) => x.toLocaleString("es", { minimumFractionDigits: d, maximumFractionDigits: d });
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ICON_FROST = '<svg viewBox="0 0 24 24"><path d="M12 2v20M4 7l16 10M20 7 4 17M9 3.5l3 2.5 3-2.5M9 20.5l3-2.5 3 2.5"/></svg>';
const ICON_FIRE = '<svg viewBox="0 0 24 24"><path d="M12 3c1 3.5 5 5.5 5 10a5 5 0 0 1-10 0c0-1.8.8-3 1.8-4 .4 1.6 1.2 2.4 2.2 2.6C10.6 9.200 11 6 12 3z"/></svg>';
const ICON_OK = '<svg viewBox="0 0 24 24"><path d="M4 13l5 5L20 6"/></svg>';
const ICON_WA = '<svg viewBox="0 0 24 24"><path d="M12 3a9 9 0 0 0-7.7 13.6L3 21l4.6-1.2A9 9 0 1 0 12 3z"/></svg>';

let D = null;            // current payload
let scenarios = [];
let mode = "live";
let placeName = null;
let nightIdx = 0, dayIdx = 0;
let layer = "frost", when = 0;
let overlay = null, markers = null;

/* ---------- map ---------- */
const map = L.map("map", { zoomControl: true, scrollWheelZoom: false }).setView([-9.3, -77.55], 9);
L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
  maxZoom: 15, attribution: "© OpenTopoMap (CC-BY-SA) · © OpenStreetMap",
}).addTo(map);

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
const T_STOPS = [[-10, "#0E2A5C"], [-5, "#2A66B0"], [0, "#7FB2E5"], [5, "#DCEBF7"], [10, "#FBE3B8"], [18, "#E9973A"], [26, "#B8321C"]];
const RH_STOPS = [[0, "#8C510A"], [30, "#D8B365"], [60, "#C7EAE5"], [100, "#01665E"]];
const W_STOPS = [[0, "#F4F8EE"], [4, "#A7D4A0"], [8, "#3E9C5C"], [12, "#1F6B45"], [18, "#0E3F29"]];

function frostTier(t) {
  const off = D.meta.frost_offset || 0;      // calibrated warning rule (see the accuracy section)
  return D.meta.frost_levels.reduce((n, lv) => n + (t <= lv + off ? 1 : 0), 0);
}
function burnClass(f) { return D.meta.burn_levels.reduce((n, lv) => n + (f >= lv ? 1 : 0), 0); }

function layerValues() {
  if (layer === "frost") return D.nights[when].tmin.map((x) => x / 10);
  if (layer === "burn") return D.days[when].ffwi_max;
  if (layer === "t") return D.hourly.t[when].map((x) => x / 10);
  if (layer === "rh") return D.hourly.rh[when];
  return D.hourly.wind[when].map((x) => x / 10);
}
function colorFor(x) {
  if (layer === "frost") {
    const tier = frostTier(x);
    return tier ? [...hexToRgb(css(FROST_COLORS[tier])), 205] : [0, 0, 0, 0];
  }
  if (layer === "burn") {
    const c = burnClass(x);
    return [...hexToRgb(css(BURN_COLORS[c])), c === 0 ? 70 : 190];
  }
  return [...ramp({ t: T_STOPS, rh: RH_STOPS, wind: W_STOPS }[layer], x), 175];
}

function draw() {
  if (!D) return;
  const { rows, cols, lat, lon } = D.meta;
  const v = layerValues();
  const cv = document.createElement("canvas");
  cv.width = cols; cv.height = rows;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      img.data.set(colorFor(v[r * cols + c]), ((rows - 1 - r) * cols + c) * 4);   // data row 0 is the south edge
    }
  }
  ctx.putImageData(img, 0, 0);
  const dlat = (lat[1] - lat[0]) / (rows - 1) / 2, dlon = (lon[1] - lon[0]) / (cols - 1) / 2;
  const bounds = [[lat[0] - dlat, lon[0] - dlon], [lat[1] + dlat, lon[1] + dlon]];
  if (!overlay) map.fitBounds(bounds, { padding: [8, 8] });
  if (overlay) overlay.remove();
  overlay = L.imageOverlay(cv.toDataURL(), bounds, { opacity: 0.85, className: "px", interactive: false }).addTo(map);
  legend();
}

function legend() {
  const el = $("legend");
  if (layer === "frost") {
    el.innerHTML = "<b>Mínima de la noche</b>" + D.meta.frost_names.slice(1).map((n, i) =>
      `<div class="row"><i style="background:${css(FROST_COLORS[i + 1])}"></i>${n} (${D.meta.frost_levels[i]} °C o menos)</div>`).join("");
  } else if (layer === "burn") {
    el.innerHTML = "<b>Peligro de que una quema se escape</b>" + D.meta.burn_names.map((n, i) =>
      `<div class="row"><i style="background:${css(BURN_COLORS[i])}"></i>${n}</div>`).join("");
  } else {
    const [stops, title, unit] = { t: [T_STOPS, "Temperatura", "°C"], rh: [RH_STOPS, "Humedad", "%"], wind: [W_STOPS, "Viento", "m/s"] }[layer];
    const span = stops.at(-1)[0] - stops[0][0];
    const grad = stops.map(([x, c]) => `${c} ${(100 * (x - stops[0][0]) / span).toFixed(0)}%`).join(",");
    el.innerHTML = `<b>${title} (${unit})</b><div class="barg" style="background:linear-gradient(90deg,${grad})"></div>
      <div class="ticks"><span>${stops[0][0]}</span><span>${stops.at(-1)[0]}</span></div>`;
  }
}

function fillWhen() {
  const hourly = layer !== "frost" && layer !== "burn";
  $("when-chips").hidden = hourly;
  $("when-range").hidden = !hourly;
  if (hourly) {
    when = Math.min(when, D.meta.hours.length - 1);
    $("hour").max = D.meta.hours.length - 1;
    $("hour").value = when;
    $("hour-label").textContent = hourLabel(D.meta.hours[when]);
    return;
  }
  const items = layer === "frost" ? D.nights.map((n) => "Noche del " + shortDay(n.label)) : D.days.map((d) => cap(shortDay(d.label)));
  when = Math.min(when, items.length - 1);
  $("when-chips").innerHTML = items.map((t, i) => `<button class="chipbtn ${i === when ? "on" : ""}" data-when="${i}" type="button">${t}</button>`).join("");
}

/* ---------- labels ---------- */
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const nb = (s) => s.replace(/(\d) (\d{3})/g, "$1\u00a0$2").replace(/ m$/, "\u00a0m");   // keep "4 000 m" on one line
const shortDay = (label) => label.split(" ").slice(0, 2).join(" ");          // "martes 8 de diciembre" -> "martes 8"
function hourLabel(h) {                                                       // "2026-12-08 19:00" (Peru time)
  const [d, t] = h.split(" ");
  const day = new Date(d + "T12:00:00").toLocaleDateString("es-PE", { weekday: "short", day: "numeric" });
  return `${cap(day)}, ${t}`;
}
const place = () => D.places.find((p) => p.name === placeName) || D.places[0];
function worstNight(p) { return p.nights.reduce((a, n) => (n.tier > a.tier ? n : a), p.nights[0] || { tier: 0 }); }
function worstDay(p) { return p.days.reduce((a, d) => (d.level > a.level ? d : a), p.days[0] || { level: 0 }); }
function worstBand(n) {
  const all = n.bands.length ? n.bands : [{ band: "en el pueblo", ...n.here }];
  return all.reduce((a, b) => (b.tier > a.tier || (b.tier === a.tier && b.tmin < a.tmin) ? b : a), all[0]);
}
function shareUrl(p) { return `${location.origin}${location.pathname}?pueblo=${encodeURIComponent(p.name)}`; }
function shareBlock(text, p) {
  const full = `${text}\n${shareUrl(p)}`;
  return `<div class="share">
      <a class="btn wa" target="_blank" rel="noopener" href="https://wa.me/?text=${encodeURIComponent(full)}">${ICON_WA}Enviar por WhatsApp</a>
      <button class="btn plain" type="button" data-copy="${esc(full)}">Copiar aviso</button>
    </div>
    <details class="msg"><summary>Leer el aviso completo</summary><pre>${esc(text)}</pre></details>`;
}

function swap(id) {                          // replay the short fade when a card changes its content
  const el = $(id);
  el.classList.remove("swap");
  void el.offsetWidth;
  el.classList.add("swap");
}

/* ---------- my town ---------- */
function renderTabs() {
  const p = place();
  nightIdx = Math.min(nightIdx, Math.max(0, p.nights.length - 1));
  dayIdx = Math.min(dayIdx, Math.max(0, p.days.length - 1));
  $("night-tabs").innerHTML = p.nights.map((n, i) =>
    `<button type="button" class="${i === nightIdx ? "on" : ""}" data-night="${i}">${mode === "live" && i === 0 ? "Esta noche" : cap(shortDay(n.label))}</button>`).join("");
  $("day-tabs").innerHTML = p.days.map((d, i) =>
    `<button type="button" class="${i === dayIdx ? "on" : ""}" data-day="${i}">${cap(shortDay(d.label))}</button>`).join("");
}

function renderFrost() {
  const p = place(), n = p.nights[nightIdx];
  if (!n) { $("frost-body").innerHTML = "<p>Este pronóstico no trae una noche completa.</p>"; return; }
  const tier = n.tier, b = tier ? worstBand(n) : { band: "", ...n.here };   // no frost: show the town itself
  const color = css(FROST_COLORS[tier]);
  const lines = n.message.split("\n");
  const k = lines.findIndex((l) => l.startsWith("Qué hacer:"));
  const advice = k >= 0 ? cap(lines.slice(k, -1).join(" ").replace("Qué hacer: ", "")) : "";
  const bands = n.bands.map((x) => `<li><i class="dot" style="background:${css(FROST_COLORS[x.tier])}"></i>
      <span class="b-name">${nb(cap(x.band))}</span><span class="b-val">${num(x.tmin, 1)} °C</span>
      <span class="b-lv">${D.meta.frost_names[x.tier]}</span></li>`).join("");
  swap("frost-body");
  $("frost-card").dataset.tier = tier;
  $("frost-body").innerHTML = `
    <div class="panel frost-${tier}">
      <div class="verdict-line">
        <span class="badge">${tier ? ICON_FROST : ICON_OK}</span>
        <div><h2>${FROST_HEAD[tier]}</h2>
          <p class="where">${esc(p.name)}, noche del ${n.label}${tier ? ", " + nb(b.band) : ""}</p></div>
      </div>
      <div class="facts">
        <div class="fact"><b>${num(b.tmin, 0)} °C</b><span>mínima</span></div>
        <div class="fact"><b>${b.first_below0 || b.tmin_time}</b><span>${b.first_below0 ? "empieza a helar" : "hora más fría"}</span></div>
        <div class="fact"><b>${b.hours_below0} h</b><span>bajo cero</span></div>
      </div>
    </div>
    ${advice ? `<p class="do">${esc(advice)}</p>` : ""}
    <ul class="bands">${bands}</ul>
    ${shareBlock(n.message, p)}`;
}

function renderBurn() {
  const p = place(), d = p.days[dayIdx];
  if (!d) { $("burn-body").innerHTML = "<p>Este pronóstico no trae un día completo.</p>"; return; }
  const lines = d.message.split("\n").slice(1, -1);
  swap("burn-body");
  $("burn-card").dataset.level = d.level;
  $("burn-body").innerHTML = `
    <div class="panel burn-${d.level}">
      <div class="verdict-line">
        <span class="badge">${ICON_FIRE}</span>
        <div><h2>Peligro ${D.meta.burn_names[d.level]}</h2>
          <p class="where">${esc(p.name)}, ${d.label}</p></div>
      </div>
    </div>
    <p class="strip-title">Peligro hora por hora</p>
    <div class="strip" role="img" aria-label="Peligro por hora, de ${d.hours[0]} a ${d.hours.at(-1)}">
      ${d.hourly_level.map((lv, i) => `<i style="background:${css(BURN_COLORS[lv])}" title="${d.hours[i]}: ${D.meta.burn_names[lv]}"></i>`).join("")}
    </div>
    <div class="strip-ticks"><span>${d.hours[0]}</span><span>${d.hours[Math.floor(d.hours.length / 2)]}</span><span>${d.hours.at(-1)}</span></div>
    <p class="burn-text">${lines.map(esc).join(" ")}</p>
    ${shareBlock(d.message, p)}`;
}

function pixelIndex(p) {
  const { rows, cols, lat, lon } = D.meta;
  const r = Math.round((p.lat - lat[0]) / (lat[1] - lat[0]) * (rows - 1));
  const c = Math.round((p.lon - lon[0]) / (lon[1] - lon[0]) * (cols - 1));
  return Math.max(0, Math.min(rows - 1, r)) * cols + Math.max(0, Math.min(cols - 1, c));
}

function renderChart() {
  const p = place(), k = pixelIndex(p), hours = D.meta.hours;
  const t = D.hourly.t.map((g) => g[k] / 10);
  const small = window.innerWidth < 720;                     // a narrower drawing keeps the labels readable on a phone
  const W = small ? 360 : 900, H = small ? 230 : 270, L0 = 34, R0 = 14, T0 = 16, B0 = 30;
  const lo = Math.floor(Math.min(...t, 0) - 1), hi = Math.ceil(Math.max(...t) + 1);
  const x = (i) => L0 + (W - L0 - R0) * i / (t.length - 1);
  const y = (v) => T0 + (H - T0 - B0) * (hi - v) / (hi - lo);
  const hh = hours.map((h) => +h.slice(11, 13));
  let shade = "", start = null;
  hh.forEach((h, i) => {
    const night = h >= 18 || h < 6;
    if (night && start === null) start = i;
    if ((!night || i === hh.length - 1) && start !== null) {
      shade += `<rect x="${x(start)}" y="${T0}" width="${x(night ? i : i - 1) - x(start)}" height="${H - T0 - B0}" fill="#1B2140" opacity=".06" rx="6"/>`;
      start = null;
    }
  });
  const ticks = hh.map((h, i) => (h % (small ? 12 : 6) === 0 ? `<text x="${x(i)}" y="${H - 10}" text-anchor="middle">${h === 0 ? cap(hourLabel(hours[i]).split(",")[0]) : h + " h"}</text>` : "")).join("");
  const iMin = t.indexOf(Math.min(...t));
  const yl = [lo, Math.round((lo + hi) / 2), hi].map((v) => `<text x="${L0 - 6}" y="${y(v) + 4}" text-anchor="end">${v}°</text>`).join("");
  $("chart-title").textContent = `Temperatura hora por hora en ${p.name} (${num(p.alt)} m)`;
  $("chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Temperatura de las próximas ${t.length} horas; mínima ${num(t[iMin], 1)} grados a las ${hours[iMin].slice(11)}">
    <defs><linearGradient id="tfill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#E9B13A" stop-opacity=".30"/><stop offset="1" stop-color="#E9B13A" stop-opacity="0"/></linearGradient></defs>
    ${shade}
    <rect x="${L0}" y="${y(0)}" width="${W - L0 - R0}" height="${Math.max(0, H - B0 - y(0))}" fill="#4E8FD0" opacity=".16"/>
    <path d="M${x(0).toFixed(1)} ${H - B0}${t.map((v, i) => `L${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("")}L${x(t.length - 1).toFixed(1)} ${H - B0}Z" fill="url(#tfill)"/>
    <line x1="${L0}" x2="${W - R0}" y1="${y(0)}" y2="${y(0)}" stroke="#4E8FD0" stroke-width="1.5" stroke-dasharray="5 5"/>
    <text x="${W - R0}" y="${y(0) - 5}" text-anchor="end" style="fill:#2A66B0;font-weight:600">0 °C: hiela</text>
    <path d="${t.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("")}" fill="none" stroke="#1B2140" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${x(iMin)}" cy="${y(t[iMin])}" r="5" fill="#E9B13A" stroke="#1B2140" stroke-width="2"/>
    <text x="${Math.min(Math.max(x(iMin), L0 + 40), W - 60)}" y="${y(t[iMin]) + 20}" text-anchor="middle" style="fill:#1C2033;font-weight:600">${num(t[iMin], 1)} °C · ${hours[iMin].slice(11)}</text>
    ${yl}${ticks}</svg>`;
}

function focusWorst() {                     // open on the night and the day that matter most
  const p = place();
  nightIdx = Math.max(0, p.nights.indexOf(worstNight(p)));
  dayIdx = Math.max(0, p.days.indexOf(worstDay(p)));
}
function renderPlace() {
  $("place").value = place().name;
  renderTabs(); renderFrost(); renderBurn(); renderChart();
  document.querySelectorAll("#places button").forEach((b) => b.classList.toggle("sel", b.dataset.name === place().name));
}
function setPlace(name, scroll) {
  if (!D.places.some((p) => p.name === name)) return;
  placeName = name;
  focusWorst();
  try { localStorage.setItem("pueblo", name); } catch (e) { /* private mode */ }
  renderPlace();
  if (scroll) $("hoy").scrollIntoView({ behavior: "smooth" });
}

/* ---------- lists ---------- */
function tag(text, colorVar) {
  const light = colorVar === "--frost-1" || colorVar === "--burn-1";
  return `<span class="tag ${light ? "light" : ""}" style="background:${css(colorVar)}">${text}</span>`;
}
function fillPicker() {
  const groups = {};
  D.places.forEach((p) => { (groups[p.kind === "montaña" ? "Zonas de montaña" : p.province] ||= []).push(p); });
  $("place").innerHTML = Object.entries(groups).map(([g, ps]) =>
    `<optgroup label="${esc(g)}">${ps.map((p) => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("")}</optgroup>`).join("");
}
function renderPlaces() {
  const score = (p) => worstNight(p).tier * 10 + worstDay(p).level - (p.kind === "montaña" ? 0.5 : 0);
  const list = [...D.places].sort((a, b) => score(b) - score(a));
  $("places").innerHTML = list.map((p) => {
    const n = worstNight(p), d = worstDay(p);
    return `<li><button type="button" data-name="${esc(p.name)}"><span><span class="name">${esc(p.name)}</span><br>
      <span class="meta">${esc(p.province)} · ${num(p.alt)} m${p.kind === "montaña" ? " · montaña" : ""}</span></span>
      <span class="tags">${tag(D.meta.frost_names[n.tier], FROST_COLORS[n.tier])}${d.level !== undefined ? tag("quema: " + D.meta.burn_names[d.level], BURN_COLORS[d.level]) : ""}</span></button></li>`;
  }).join("");
  $("more-places").hidden = list.length <= 8;
  if (markers) markers.remove();
  markers = L.layerGroup(D.places.map((p) => {
    const n = worstNight(p);
    return L.circleMarker([p.lat, p.lon], { radius: 7, weight: 2, color: "#fff", fillOpacity: 1, fillColor: css(FROST_COLORS[n.tier]) })
      .bindPopup(`<b>${esc(p.name)}</b><br>${cap(D.meta.frost_names[n.tier])} · quema: ${D.meta.burn_names[worstDay(p).level] ?? "sin dato"}<br>
        <button class="pop-btn" type="button" data-go="${esc(p.name)}">Ver el aviso</button>`);
  })).addTo(map);
}

map.on("click", (e) => {
  if (!D) return;
  const { rows, cols, lat, lon } = D.meta;
  const r = Math.round((e.latlng.lat - lat[0]) / (lat[1] - lat[0]) * (rows - 1));
  const c = Math.round((e.latlng.lng - lon[0]) / (lon[1] - lon[0]) * (cols - 1));
  if (r < 0 || r >= rows || c < 0 || c >= cols) return;
  const k = r * cols + c;
  let body = `<b>Cuadro de 3 km a ${num(D.dem[k])} m</b><br>`;
  if (layer === "frost") body += `Mínima de la noche: ${num(D.nights[when].tmin[k] / 10, 1)} °C`;
  else if (layer === "burn") body += `Peligro de quema: ${D.meta.burn_names[burnClass(D.days[when].ffwi_max[k])]}`;
  else body += `${hourLabel(D.meta.hours[when])}<br>${num(D.hourly.t[when][k] / 10, 1)} °C · humedad ${D.hourly.rh[when][k]} % · viento ${num(D.hourly.wind[when][k] / 10 * 3.6)} km/h`;
  L.popup().setLatLng(e.latlng).setContent(body).openOn(map);
});

/* ---------- loading ---------- */
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw new Error(url + " " + r.status);
  return r.json();
}

function renderScenarioUi() {
  const m = D.meta, banner = $("replay-banner"), season = $("season");
  banner.hidden = mode === "live";
  if (mode !== "live") banner.innerHTML = `<span>Está viendo un caso pasado: <b>${esc(m.title)}</b>.</span><button class="btn" type="button" data-scenario="live">Volver al pronóstico de hoy</button>`;
  const calm = mode === "live" && !D.places.some((p) => p.kind === "pueblo" && worstNight(p).tier >= 1);
  const chips = scenarios.filter((s) => s.id !== mode).map((s) => `<button class="btn ghost" type="button" data-scenario="${s.id}">${esc(s.title)}</button>`).join("");
  season.hidden = !chips;
  season.innerHTML = `<span>${calm ? "Hoy no se espera helada en ningún pueblo: es temporada de lluvias. " : ""}Vea cómo avisa en un caso pasado:</span>${chips}`;
  $("status").textContent = mode === "live"
    ? `Pronóstico generado el ${m.generated_utc}. Se actualiza cada 6 horas.` : "Mismo modelo, con el pronóstico GFS archivado de esas fechas.";
  $("meta").textContent = `Fuente: ${m.source}`;
}

async function load(id) {
  $("status").textContent = "Cargando el pronóstico…";
  try {
    D = await getJSON(id === "live" ? "data/live.json" : `data/replay-${id}.json`);
  } catch (err) {
    $("status").textContent = "No se pudo cargar el pronóstico. Revise su señal e intente de nuevo.";
    return false;
  }
  mode = id; when = 0;
  if (!D.places.some((p) => p.name === placeName)) placeName = D.places[0].name;
  if (id !== "live" && worstNight(place()).tier < 2) {            // a past case opens on a town where it froze
    const towns = D.places.filter((p) => p.kind === "pueblo");
    placeName = towns.reduce((a, p) => (worstNight(p).tier > worstNight(a).tier ? p : a), place()).name;
  }
  focusWorst();
  fillPicker(); renderScenarioUi(); renderPlaces(); renderPlace(); fillWhen(); draw();
  return true;
}

function loadVerification(v) {
  const names = Object.keys(v.frost);
  const ours = names.find((n) => n.includes("regla")) || names[0];
  const model = names[0];
  const gfs = names.find((n) => n.startsWith("GFS interpolado")) || names.at(-1);
  const short = (n) => (n === ours || n === model ? "Alerta Chacra" : n.replace("GFS interpolado", "Pronóstico global (GFS)").replace("GFS + corrección por altura", "GFS corregido por altura"));
  const rows = [ours, ...names.filter((n) => n !== ours && n !== model)];
  const bars = (val, max, fmt) => `<div class="cmp">${rows.map((n) => `<div class="${n === ours ? "ours" : ""}"><span>${short(n)}</span><span>${fmt(val(n))}</span>
      <span class="track"><span class="fill" style="display:block;width:${Math.max(2, 100 * val(n) / max)}%"></span></span></div>`).join("")}</div>`;
  $("ver-intro").innerHTML = `Lo medimos en días que el modelo nunca vio (${esc(v.period.split(" (")[0])}), contra la referencia a 3 km de la competencia. Los números están aquí, sin adornos.`;
  const rmse = v.rmse_t_night;
  $("ver-stats").innerHTML = `
    <div class="stat"><div class="big">${num(rmse[ours], 2)} °C</div><p>de error típico en la temperatura de noche. El pronóstico global se equivoca ${num(rmse[gfs], 2)} °C.</p>
      ${bars((n) => rmse[n], Math.max(...rows.map((n) => rmse[n])), (x) => num(x, 2) + " °C")}</div>
    <div class="stat"><div class="big">${num(10 * v.frost[ours].pod)} de cada 10</div><p>horas de helada tuvieron aviso. Detección, más alto es mejor.</p>
      ${bars((n) => v.frost[n].pod, 1, (x) => num(100 * x) + " %")}</div>
    <div class="stat"><div class="big">${num(100 * v.frost[ours].far)} %</div><p>de los avisos fueron falsa alarma. Más bajo es mejor: un aviso que falla seguido deja de creerse.</p>
      ${bars((n) => v.frost[n].far, 1, (x) => num(100 * x) + " %")}</div>`;
  const best = (key) => names.reduce((a, n) => (v[key][n].csi > v[key][a].csi ? n : a), names[0]);
  const table = (key, title, last, lastFn) => `<table class="ver"><caption>${title}</caption><tr><th>Pronóstico</th><th>Detección</th><th>Falsas alarmas</th><th>Índice de acierto</th><th>${last}</th></tr>
    ${names.map((n) => `<tr class="${n === best(key) ? "best" : ""}"><td>${esc(n)}</td><td>${num(100 * v[key][n].pod)} %</td><td>${num(100 * v[key][n].far)} %</td><td>${num(v[key][n].csi, 2)}</td><td>${lastFn(n)}</td></tr>`).join("")}</table>`;
  $("ver-tables").innerHTML = table("frost", "Helada (0 °C o menos)", "Error de noche", (n) => num(rmse[n], 2) + " °C")
    + table("burn", "Peligro de quema alto o muy alto", "Nivel exacto", (n) => num(100 * v.burn[n].exact_class) + " %");
}

/* ---------- events ---------- */
document.addEventListener("click", (e) => {
  const t = e.target.closest("button, a");
  if (!t) return;
  if (t.dataset.night !== undefined) { nightIdx = +t.dataset.night; renderTabs(); renderFrost(); }
  else if (t.dataset.day !== undefined) { dayIdx = +t.dataset.day; renderTabs(); renderBurn(); }
  else if (t.dataset.layer) {
    layer = t.dataset.layer; when = 0;
    document.querySelectorAll("#layers .chipbtn").forEach((b) => b.classList.toggle("on", b === t));
    fillWhen(); draw();
  } else if (t.dataset.when !== undefined) { when = +t.dataset.when; fillWhen(); draw(); }
  else if (t.dataset.name) setPlace(t.dataset.name, true);
  else if (t.id === "more-places") { $("places").classList.add("all"); t.hidden = true; }
  else if (t.dataset.go) { map.closePopup(); setPlace(t.dataset.go, true); }
  else if (t.dataset.scenario) load(t.dataset.scenario).then(() => $("hoy").scrollIntoView({ behavior: "smooth" }));
  else if (t.dataset.copy !== undefined) {
    navigator.clipboard?.writeText(t.dataset.copy).then(() => { t.textContent = "Copiado"; setTimeout(() => { t.textContent = "Copiar aviso"; }, 2000); });
  }
});
$("place").addEventListener("change", (e) => setPlace(e.target.value, false));
$("hour").addEventListener("input", (e) => { when = +e.target.value; $("hour-label").textContent = hourLabel(D.meta.hours[when]); draw(); });
$("near").addEventListener("click", () => {
  if (!navigator.geolocation || !D) { $("status").textContent = "Este teléfono no comparte su ubicación. Elija su pueblo en la lista."; return; }
  $("near").textContent = "Buscando…";
  navigator.geolocation.getCurrentPosition((pos) => {
    const d2 = (p) => (p.lat - pos.coords.latitude) ** 2 + ((p.lon - pos.coords.longitude) * Math.cos(p.lat * Math.PI / 180)) ** 2;
    const best = D.places.reduce((a, p) => (d2(p) < d2(a) ? p : a), D.places[0]);
    const km = Math.sqrt(d2(best)) * 111;
    setPlace(best.name, false);
    $("near").textContent = "Cerca de mí";
    if (km > 40) $("status").textContent = `Usted está a unos ${num(km)} km de la zona que cubrimos. Le mostramos ${best.name}, el pueblo más cercano.`;
  }, () => {
    $("near").textContent = "Cerca de mí";
    $("status").textContent = "No pudimos leer su ubicación. Elija su pueblo en la lista.";
  }, { timeout: 8000 });
});

const tabs = [...document.querySelectorAll(".tabbar a")];
const seen = new IntersectionObserver((entries) => {
  entries.forEach((en) => {
    if (en.isIntersecting) tabs.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + en.target.id));
  });
}, { rootMargin: "-45% 0px -50% 0px" });
document.querySelectorAll("main section[id]").forEach((s) => seen.observe(s));

async function init() {
  const params = new URLSearchParams(location.search);
  try { placeName = params.get("pueblo") || localStorage.getItem("pueblo"); } catch (e) { placeName = params.get("pueblo"); }
  try { scenarios = await getJSON("data/scenarios.json"); } catch (err) { scenarios = []; }
  const first = params.get("escenario") || "live";
  if (!(await load(first)) && first === "live" && scenarios[0]) await load(scenarios[0].id);
  try { loadVerification(await getJSON("data/verification.json")); } catch (err) { $("ver-intro").textContent = "La verificación todavía no está disponible."; }
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}
init();

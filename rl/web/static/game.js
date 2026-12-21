"use strict";
/*
 * Overcooked web demo (version 2): everything visual happens here.
 * The server sends the game state once per tick; this file animates between
 * ticks at the display's frame rate (chefs glide, pots steam, scores pop).
 */

const ACTIONS = ["NORTH", "SOUTH", "EAST", "WEST", "STAY", "INTERACT"];
const SEAT_COLORS = ["#3b82f6", "#22c55e"];
const SEAT_NAMES = ["Blue chef", "Green chef"];
const KITCHEN_INFO = {
  cramped_corridor: "Two corridors joined by a narrow gap",
  soup_coordination: "Two halves sharing one pot",
  counter_circuit: "A ring around the middle counter",
};
const SPEED_NAMES = { slow: "Slow", normal: "Normal", fast: "Fast" };

const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch (e) { return fallback; }
  },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private mode */ } },
};
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOut = (t) => 1 - (1 - t) * (1 - t);

// ============================================================================
// Drawing: items
// ============================================================================

function circle(ctx, x, y, r, fill, stroke, lineWidth) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth || 1; ctx.stroke(); }
}

function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawOnion(ctx, x, y, s) {
  const r = s / 2;
  const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.3, r * 0.1, x, y, r);
  g.addColorStop(0, "#fbe6b0"); g.addColorStop(1, "#c7913b");
  ctx.beginPath(); ctx.ellipse(x, y + r * 0.05, r * 0.95, r * 0.88, 0, 0, Math.PI * 2);
  ctx.fillStyle = g; ctx.fill();
  ctx.strokeStyle = "rgba(120, 75, 20, .45)"; ctx.lineWidth = Math.max(1, s * 0.05);
  for (const k of [-0.45, 0, 0.45]) {
    ctx.beginPath(); ctx.ellipse(x + k * r * 0.9, y + r * 0.05, r * 0.25, r * 0.8, 0, -1.2, 1.2); ctx.stroke();
  }
  ctx.strokeStyle = "#6a8f2c"; ctx.lineWidth = Math.max(1.2, s * 0.09); ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(x, y - r * 0.75); ctx.quadraticCurveTo(x + r * 0.1, y - r * 1.15, x + r * 0.35, y - r * 1.2); ctx.stroke();
}

function drawTomato(ctx, x, y, s) {
  const r = s / 2;
  const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.35, r * 0.1, x, y, r);
  g.addColorStop(0, "#ff8a7a"); g.addColorStop(1, "#c4271c");
  circle(ctx, x, y + r * 0.05, r * 0.95, g);
  ctx.fillStyle = "#3f9b3a";
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const rr = i % 2 === 0 ? r * 0.55 : r * 0.2;
    ctx.lineTo(x + Math.cos(a) * rr, y - r * 0.62 + Math.sin(a) * rr * 0.6);
  }
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,.35)";
  ctx.beginPath(); ctx.ellipse(x - r * 0.4, y - r * 0.15, r * 0.18, r * 0.28, -0.5, 0, Math.PI * 2); ctx.fill();
}

function drawDish(ctx, x, y, s) {
  const r = s / 2;
  circle(ctx, x, y + r * 0.08, r, "rgba(0,0,0,.18)");
  circle(ctx, x, y, r, "#f5f7fb", "#b9c1cf", Math.max(1, s * 0.05));
  circle(ctx, x, y, r * 0.66, "#e4e9f1", "rgba(150,160,180,.5)", Math.max(1, s * 0.03));
}

function soupColor(ingredients) {
  const tomatoes = ingredients.filter((i) => i === "tomato").length;
  const t = ingredients.length ? tomatoes / ingredients.length : 0;
  const a = [242, 179, 61], b = [214, 61, 46];
  return `rgb(${a.map((v, i) => Math.round(lerp(v, b[i], t))).join(",")})`;
}

function drawSoupDish(ctx, x, y, s, ingredients) {
  drawDish(ctx, x, y, s);
  const r = s * 0.33;
  circle(ctx, x, y, r, soupColor(ingredients));
  circle(ctx, x - r * 0.3, y - r * 0.3, r * 0.3, "rgba(255,255,255,.35)");
  ingredients.forEach((ing, i) => {
    const a = (i / ingredients.length) * Math.PI * 2 + 0.6;
    circle(ctx, x + Math.cos(a) * r * 0.55, y + Math.sin(a) * r * 0.55, r * 0.17, ing === "tomato" ? "#a8231a" : "#fff1c9");
  });
}

function drawItem(ctx, obj, x, y, s) {
  if (!obj) return;
  if (obj.name === "onion") drawOnion(ctx, x, y, s);
  else if (obj.name === "tomato") drawTomato(ctx, x, y, s);
  else if (obj.name === "dish") drawDish(ctx, x, y, s);
  else if (obj.name === "soup") drawSoupDish(ctx, x, y, s, obj.ingredients || []);
}

// ============================================================================
// Drawing: kitchen tiles (static, drawn once per layout and size)
// ============================================================================

function drawFloor(ctx, x, y, t, parity) {
  ctx.fillStyle = parity ? "#efe3c6" : "#e8d9b6";
  ctx.fillRect(x, y, t, t);
  ctx.strokeStyle = "rgba(120, 90, 40, .10)"; ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, t - 1, t - 1);
}

function drawCounter(ctx, x, y, t) {
  const g = ctx.createLinearGradient(x, y, x, y + t);
  g.addColorStop(0, "#d39a5f"); g.addColorStop(1, "#b97f45");
  ctx.fillStyle = g; ctx.fillRect(x, y, t, t);
  ctx.fillStyle = "#8a5a2b"; ctx.fillRect(x, y + t * 0.88, t, t * 0.12);
  ctx.strokeStyle = "rgba(90, 55, 20, .35)"; ctx.lineWidth = Math.max(1, t * 0.02);
  ctx.strokeRect(x + t * 0.06, y + t * 0.06, t * 0.88, t * 0.76);
  ctx.strokeStyle = "rgba(255,255,255,.12)";
  for (const k of [0.3, 0.55]) { ctx.beginPath(); ctx.moveTo(x + t * 0.1, y + t * k); ctx.lineTo(x + t * 0.9, y + t * k); ctx.stroke(); }
}

function drawCrate(ctx, x, y, t, kind) {
  drawCounter(ctx, x, y, t);
  rrect(ctx, x + t * 0.12, y + t * 0.2, t * 0.76, t * 0.6, t * 0.06);
  ctx.fillStyle = "#7c4d22"; ctx.fill();
  ctx.strokeStyle = "#5a3614"; ctx.lineWidth = Math.max(1, t * 0.025); ctx.stroke();
  const draw = kind === "onion" ? drawOnion : drawTomato;
  [[0.33, 0.42], [0.67, 0.42], [0.5, 0.6], [0.3, 0.66], [0.7, 0.66]].forEach(([u, v]) => draw(ctx, x + t * u, y + t * v, t * 0.3));
}

function drawDishStack(ctx, x, y, t) {
  drawCounter(ctx, x, y, t);
  for (let i = 0; i < 3; i++) drawDish(ctx, x + t * 0.5, y + t * (0.58 - i * 0.08), t * 0.56);
}

function drawPotBase(ctx, x, y, t) {
  drawCounter(ctx, x, y, t);
  const cx = x + t / 2, cy = y + t * 0.47;
  ctx.fillStyle = "#2b2f37";
  rrect(ctx, cx - t * 0.47, cy - t * 0.06, t * 0.16, t * 0.12, t * 0.04); ctx.fill();
  rrect(ctx, cx + t * 0.31, cy - t * 0.06, t * 0.16, t * 0.12, t * 0.04); ctx.fill();
  const g = ctx.createRadialGradient(cx - t * 0.12, cy - t * 0.12, t * 0.05, cx, cy, t * 0.38);
  g.addColorStop(0, "#7d8594"); g.addColorStop(1, "#353a44");
  circle(ctx, cx, cy, t * 0.36, g, "#22262d", Math.max(1, t * 0.03));
  circle(ctx, cx, cy, t * 0.28, "#1c1f25");
}

function drawServe(ctx, x, y, t) {
  const g = ctx.createLinearGradient(x, y, x, y + t);
  g.addColorStop(0, "#aeb9c7"); g.addColorStop(1, "#7f8b9a");
  ctx.fillStyle = g; ctx.fillRect(x, y, t, t);
  ctx.fillStyle = "#5d6878"; ctx.fillRect(x, y + t * 0.88, t, t * 0.12);
  ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = Math.max(1, t * 0.02);
  ctx.strokeRect(x + t * 0.07, y + t * 0.07, t * 0.86, t * 0.74);
  // serving bell
  const cx = x + t / 2, cy = y + t * 0.52;
  ctx.fillStyle = "#e9ecf1"; rrect(ctx, cx - t * 0.3, cy + t * 0.12, t * 0.6, t * 0.07, t * 0.03); ctx.fill();
  const bell = ctx.createLinearGradient(cx - t * 0.25, 0, cx + t * 0.25, 0);
  bell.addColorStop(0, "#f7d26a"); bell.addColorStop(1, "#c99a24");
  ctx.fillStyle = bell;
  ctx.beginPath(); ctx.arc(cx, cy + t * 0.12, t * 0.24, Math.PI, 0); ctx.closePath(); ctx.fill();
  circle(ctx, cx, cy - t * 0.15, t * 0.045, "#c99a24");
}

function drawTerrain(ctx, terrain, t) {
  terrain.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      const px = x * t, py = y * t;
      if (ch === " ") drawFloor(ctx, px, py, t, (x + y) % 2);
      else if (ch === "X") drawCounter(ctx, px, py, t);
      else if (ch === "O") drawCrate(ctx, px, py, t, "onion");
      else if (ch === "T") drawCrate(ctx, px, py, t, "tomato");
      else if (ch === "D") drawDishStack(ctx, px, py, t);
      else if (ch === "P") drawPotBase(ctx, px, py, t);
      else if (ch === "S") drawServe(ctx, px, py, t);
      else drawCounter(ctx, px, py, t);
    });
  });
  // soft shadow where counters meet the floor
  ctx.fillStyle = "rgba(60, 35, 10, .16)";
  terrain.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch !== " " && terrain[y + 1] && terrain[y + 1][x] === " ") ctx.fillRect(x * t, (y + 1) * t, t, t * 0.1);
    });
  });
}

// ============================================================================
// Drawing: dynamic objects
// ============================================================================

function drawPotContents(ctx, cx, cy, t, soup, now, sps) {
  const r = t * 0.28;
  const ings = soup.ingredients || [];
  if (soup.cooking || soup.ready) {
    circle(ctx, cx, cy, r * 0.94, soupColor(ings));
    for (let i = 0; i < 4; i++) {
      const phase = (now / 600 + i * 0.37) % 1;
      const a = i * 1.7 + now / 1500;
      circle(ctx, cx + Math.cos(a) * r * 0.5, cy + Math.sin(a) * r * 0.5, r * 0.12 * (0.4 + phase), `rgba(255,255,255,${0.35 * (1 - phase)})`);
    }
    const ringR = t * 0.43;
    ctx.lineWidth = t * 0.07; ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(0,0,0,.35)";
    ctx.beginPath(); ctx.arc(cx, cy, ringR, 0, Math.PI * 2); ctx.stroke();
    if (soup.ready) {
      const pulse = 0.5 + 0.5 * Math.sin(now / 180);
      ctx.strokeStyle = `rgba(34, 197, 94, ${0.75 + 0.25 * pulse})`;
      ctx.shadowColor = "#22c55e"; ctx.shadowBlur = t * 0.25 * pulse;
      ctx.beginPath(); ctx.arc(cx, cy, ringR, 0, Math.PI * 2); ctx.stroke();
      ctx.shadowBlur = 0;
      circle(ctx, cx + t * 0.33, cy - t * 0.33, t * 0.13, "#22c55e", "#fff", t * 0.025);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = t * 0.035;
      ctx.beginPath(); ctx.moveTo(cx + t * 0.27, cy - t * 0.33); ctx.lineTo(cx + t * 0.32, cy - t * 0.28); ctx.lineTo(cx + t * 0.39, cy - t * 0.39); ctx.stroke();
    } else {
      const frac = clamp((soup.tick + 1) / soup.cook_time, 0, 1);
      ctx.strokeStyle = "#ffb347";
      ctx.beginPath(); ctx.arc(cx, cy, ringR, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2); ctx.stroke();
      const left = Math.max(0, Math.ceil((soup.cook_time - soup.tick) / sps));
      ctx.font = `800 ${Math.round(t * 0.2)}px system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.lineWidth = t * 0.05; ctx.strokeStyle = "rgba(0,0,0,.65)"; ctx.strokeText(`${left}s`, cx, cy);
      ctx.fillStyle = "#fff"; ctx.fillText(`${left}s`, cx, cy);
    }
  } else {
    const slots = [[[0, 0]], [[-0.38, 0], [0.38, 0]], [[-0.38, 0.22], [0.38, 0.22], [0, -0.38]]][ings.length - 1] || [];
    ings.forEach((ing, i) => drawItem(ctx, { name: ing }, cx + slots[i][0] * r, cy + slots[i][1] * r, r * 0.95));
  }
}

function drawChef(ctx, cx, cy, t, dir, color, held, walking, now) {
  const [dx, dy] = dir;
  const bob = walking ? Math.sin(now / 55) * t * 0.025 : 0;
  ctx.fillStyle = "rgba(0,0,0,.22)";
  ctx.beginPath(); ctx.ellipse(cx, cy + t * 0.3, t * 0.3, t * 0.1, 0, 0, Math.PI * 2); ctx.fill();
  cy += bob;
  const facingUp = dy < 0;
  // Facing up, the item is carried up at the side so the body does not hide it.
  const itemX = facingUp ? cx + t * 0.27 : cx + dx * t * 0.36;
  const itemY = facingUp ? cy - t * 0.16 : cy + dy * t * 0.36 + t * 0.04;
  const drawHeld = () => {
    if (facingUp) {
      circle(ctx, itemX - t * 0.02, itemY + t * 0.12, t * 0.065, "#f2c39a", "#c48f66", t * 0.015);
    } else {
      const px = -dy, py = dx;
      for (const side of [-1, 1]) circle(ctx, itemX + px * side * t * 0.15, itemY + py * side * t * 0.15, t * 0.065, "#f2c39a", "#c48f66", t * 0.015);
    }
    if (held) drawItem(ctx, held, itemX, itemY, t * 0.36);
  };
  circle(ctx, cx, cy, t * 0.3, "#fbfbfb", color, t * 0.065);
  ctx.strokeStyle = "rgba(0,0,0,.12)"; ctx.lineWidth = t * 0.02;
  ctx.beginPath(); ctx.moveTo(cx, cy - t * 0.1); ctx.lineTo(cx, cy + t * 0.25); ctx.stroke();
  const hx = cx + dx * t * 0.07, hy = cy + dy * t * 0.07 - t * 0.08;
  circle(ctx, hx, hy, t * 0.18, "#f5c9a0", "#d9a77c", t * 0.015);
  if (dy >= 0) {
    for (const side of [-1, 1]) {
      const ex = hx + (dx === 0 ? side * t * 0.07 : dx * t * 0.1 + side * t * 0.02);
      const ey = hy + (dy > 0 ? t * 0.05 : side * t * 0.0 + t * 0.02);
      if (dx !== 0 && side === -1) continue;
      circle(ctx, ex, ey, t * 0.025, "#2b2b2b");
    }
  }
  // chef hat with the team-colored band
  const hatY = hy - t * 0.1 - (dy < 0 ? 0 : t * 0.02);
  circle(ctx, hx - t * 0.08, hatY - t * 0.06, t * 0.1, "#ffffff", "#d0d4dc", t * 0.012);
  circle(ctx, hx + t * 0.08, hatY - t * 0.06, t * 0.1, "#ffffff", "#d0d4dc", t * 0.012);
  circle(ctx, hx, hatY - t * 0.1, t * 0.11, "#ffffff", "#d0d4dc", t * 0.012);
  rrect(ctx, hx - t * 0.15, hatY - t * 0.02, t * 0.3, t * 0.08, t * 0.03);
  ctx.fillStyle = color; ctx.fill();
  drawHeld();
}

function drawNameTag(ctx, cx, cy, t, color, label) {
  ctx.font = `800 ${Math.round(t * 0.16)}px system-ui, sans-serif`;
  const w = ctx.measureText(label).width + t * 0.16;
  rrect(ctx, cx - w / 2, cy - t * 0.72, w, t * 0.22, t * 0.11);
  ctx.fillStyle = color; ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = t * 0.015; ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(label, cx, cy - t * 0.61);
}

function drawIntent(ctx, cx, cy, t, probs, dir) {
  const moves = [[0, -1], [0, 1], [1, 0], [-1, 0]];
  ctx.save();
  moves.forEach(([dx, dy], i) => {
    const p = probs[i];
    if (p < 0.04) return;
    const ax = cx + dx * t * 0.62, ay = cy + dy * t * 0.62, s = t * (0.1 + 0.16 * Math.sqrt(p));
    ctx.globalAlpha = 0.35 + 0.65 * p;
    ctx.beginPath();
    ctx.moveTo(ax + dx * s, ay + dy * s);
    ctx.lineTo(ax - dx * s * 0.6 - dy * s, ay - dy * s * 0.6 + dx * s);
    ctx.lineTo(ax - dx * s * 0.6 + dy * s, ay - dy * s * 0.6 - dx * s);
    ctx.closePath();
    ctx.fillStyle = "#fff"; ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.lineWidth = t * 0.025;
    ctx.fill(); ctx.stroke();
  });
  if (probs[4] > 0.04) {
    ctx.globalAlpha = 0.25 + 0.6 * probs[4];
    ctx.setLineDash([t * 0.05, t * 0.05]);
    circle(ctx, cx, cy, t * 0.44, null, "#fff", t * 0.03);
    ctx.setLineDash([]);
  }
  if (probs[5] > 0.04) {
    ctx.globalAlpha = 0.35 + 0.65 * probs[5];
    // Between the chef and the tile it faces, so pot timers stay readable.
    const sx = cx + dir[0] * t * 0.62, sy = cy + dir[1] * t * 0.62, s = t * (0.1 + 0.12 * Math.sqrt(probs[5]));
    ctx.fillStyle = "#ffe14d"; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.lineWidth = t * 0.02;
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 === 0 ? s : s * 0.45;
      ctx.lineTo(sx + Math.cos(a) * rr, sy + Math.sin(a) * rr);
    }
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  ctx.restore();
}

function iconURL(draw, size = 64) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d"), size);
  return c.toDataURL();
}

// ============================================================================
// Sound (tiny synthesized cues, no audio files)
// ============================================================================

const sound = {
  enabled: store.get("oc-sound", true),
  ctx: null,
  ensure() {
    if (!this.ctx) { try { this.ctx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { this.enabled = false; } }
    if (this.ctx && this.ctx.state === "suspended") this.ctx.resume();
  },
  tone(freq, duration = 0.12, delay = 0, type = "sine", gain = 0.12) {
    if (!this.enabled || !this.ctx) return;
    const t0 = this.ctx.currentTime + delay;
    const osc = this.ctx.createOscillator(), g = this.ctx.createGain();
    osc.type = type; osc.frequency.value = freq;
    g.gain.setValueAtTime(0, t0);
    g.gain.linearRampToValueAtTime(gain, t0 + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);
    osc.connect(g).connect(this.ctx.destination);
    osc.start(t0); osc.stop(t0 + duration + 0.02);
  },
  beep() { this.tone(660, 0.12, 0, "square", 0.05); },
  go() { this.tone(990, 0.25, 0, "square", 0.06); },
  deliver(points) {
    if (points > 0) [660, 880, 1320].forEach((f, i) => this.tone(f, 0.18, i * 0.07, "triangle", 0.13));
    else this.tone(220, 0.3, 0, "sawtooth", 0.05);
  },
  ready() { this.tone(1046, 0.25, 0, "triangle", 0.08); this.tone(1568, 0.35, 0.09, "triangle", 0.06); },
  end() { [523, 659, 784, 1046].forEach((f, i) => this.tone(f, 0.3, i * 0.12, "triangle", 0.1)); },
};

// ============================================================================
// Game view: state, interpolation, effects, render loop
// ============================================================================

const canvas = $("board");
const ctx = canvas.getContext("2d");
let view = null;       // the game being shown
let effects = [];      // particles, floating text, interaction flashes
let tile = 64;
let staticLayer = null;
let showIntent = store.get("oc-intent", false);

function setupView(msg) {
  const players = msg.state.players.map((p) => ({ from: p.pos.slice(), to: p.pos.slice(), dir: p.dir }));
  view = {
    layout: msg.layout, terrain: msg.terrain, width: msg.terrain[0].length, height: msg.terrain.length,
    orders: msg.orders, seats: msg.seats, length: msg.length, sps: msg.steps_per_second, tickMs: 1000 / msg.steps_per_second,
    state: msg.state, players, stateTime: performance.now(), over: false, paused: true,
  };
  effects = [];
  resize();
}

function resize() {
  if (!view) return;
  const stage = $("stage");
  const availW = stage.clientWidth - 28;
  const availH = Math.max(260, window.innerHeight - 150);
  tile = Math.floor(clamp(Math.min(availW / view.width, availH / view.height), 28, 120));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${view.width * tile}px`;
  canvas.style.height = `${view.height * tile}px`;
  canvas.width = Math.round(view.width * tile * dpr);
  canvas.height = Math.round(view.height * tile * dpr);
  staticLayer = document.createElement("canvas");
  staticLayer.width = canvas.width; staticLayer.height = canvas.height;
  const sctx = staticLayer.getContext("2d");
  sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawTerrain(sctx, view.terrain, tile);
}
window.addEventListener("resize", resize);

function terrainAt(x, y) { return view.terrain[y] ? view.terrain[y][x] : undefined; }

function onState(msg) {
  const now = performance.now();
  const before = view.state;
  // Glide from wherever each chef is drawn right now to its new tile.
  view.players.forEach((p, i) => {
    const pos = interpolated(p, now);
    p.from = pos; p.to = msg.state.players[i].pos.slice(); p.dir = msg.state.players[i].dir;
  });
  view.state = msg.state;
  view.stateTime = now;
  view.tickMs = 1000 / view.sps;
  // Interaction flashes on the tile each chef interacted with.
  msg.actions.forEach((a, i) => {
    if (a !== "INTERACT") return;
    const p = msg.state.players[i];
    effects.push({ kind: "flash", x: p.pos[0] + p.dir[0] + 0.5, y: p.pos[1] + p.dir[1] + 0.5, born: now, life: 300, color: SEAT_COLORS[i] });
  });
  for (const ev of msg.events) {
    if (ev.type !== "delivery") continue;
    const p = msg.state.players[ev.player];
    const x = p.pos[0] + p.dir[0] + 0.5, y = p.pos[1] + p.dir[1] + 0.5;
    const good = ev.points > 0;
    effects.push({ kind: "text", x, y, born: now, life: 1400, text: good ? `+${ev.points}` : "+0  not an order", color: good ? "#ffe066" : "#ff6b6b" });
    if (good) for (let k = 0; k < 26; k++) {
      const a = Math.random() * Math.PI * 2, v = 0.004 + Math.random() * 0.006;
      effects.push({ kind: "confetti", x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 0.006, born: now, life: 900 + Math.random() * 500,
        color: ["#ffd166", "#ef476f", "#06d6a0", "#118ab2", "#ff8a3d"][k % 5], rot: Math.random() * 6 });
    }
    sound.deliver(ev.points);
    bumpStat("score");
    if (good) bumpStat("soups");
  }
  // A pot that just became ready gets a ding and some sparkle.
  const readyBefore = new Set(before.objects.filter((o) => o.ready).map((o) => o.pos.join(",")));
  for (const o of msg.state.objects) {
    if (o.ready && !readyBefore.has(o.pos.join(",")) && terrainAt(o.pos[0], o.pos[1]) === "P") {
      sound.ready();
      for (let k = 0; k < 10; k++) {
        effects.push({ kind: "spark", x: o.pos[0] + 0.5 + (Math.random() - 0.5) * 0.7, y: o.pos[1] + 0.4 + (Math.random() - 0.5) * 0.5,
          born: now + k * 40, life: 600, color: "#bbf7d0" });
      }
    }
  }
  updateHud();
  renderSidePanel();
  resendHeldMove();
}

function interpolated(p, now) {
  if (!view || !view.tickMs) return p.to.slice();
  const k = easeOut(clamp((now - view.stateTime) / (view.tickMs * 0.85), 0, 1));
  return [lerp(p.from[0], p.to[0], k), lerp(p.from[1], p.to[1], k)];
}

function seatLabel(i) {
  if (!view) return "";
  if (view.seats[i] === null) return "YOU";
  return view.seats.includes(null) ? "AI" : `AI ${i + 1}`;
}

function render(now) {
  requestAnimationFrame(render);
  if (!view || !staticLayer) return;
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(staticLayer, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const t = tile;

  // Objects: pot contents in pots, everything else lying on a counter.
  for (const o of view.state.objects) {
    const cx = (o.pos[0] + 0.5) * t;
    if (terrainAt(o.pos[0], o.pos[1]) === "P" && o.name === "soup") {
      drawPotContents(ctx, cx, (o.pos[1] + 0.47) * t, t, o, now, view.sps);
      if (o.cooking && !view.paused && Math.random() < 0.12) {
        effects.push({ kind: "steam", x: o.pos[0] + 0.5 + (Math.random() - 0.5) * 0.3, y: o.pos[1] + 0.3, born: now, life: 1100, drift: (Math.random() - 0.5) * 0.0002 });
      }
    } else {
      drawItem(ctx, o, cx, (o.pos[1] + 0.46) * t, t * 0.5);
    }
  }

  // Chefs, drawn in screen order so the lower one overlaps the upper one.
  const chefs = view.players.map((p, i) => ({ p, i, pos: interpolated(p, now) })).sort((a, b) => a.pos[1] - b.pos[1]);
  for (const { p, i, pos } of chefs) {
    const walking = (pos[0] !== p.to[0] || pos[1] !== p.to[1]);
    drawChef(ctx, (pos[0] + 0.5) * t, (pos[1] + 0.5) * t, t, p.dir, SEAT_COLORS[i], view.state.players[i].held, walking, now);
  }
  if (showIntent && !view.over) {
    view.state.probs.forEach((probs, i) => {
      if (!probs) return;
      const pos = interpolated(view.players[i], now);
      drawIntent(ctx, (pos[0] + 0.5) * t, (pos[1] + 0.5) * t, t, probs, view.players[i].dir);
    });
  }
  drawEffects(now, t);
  // Name tags last, so nothing covers them.
  for (const { i, pos } of chefs) drawNameTag(ctx, (pos[0] + 0.5) * t, (pos[1] + 0.5) * t, t, SEAT_COLORS[i], seatLabel(i));
}

function drawEffects(now, t) {
  effects = effects.filter((e) => now - e.born < e.life);
  for (const e of effects) {
    const age = now - e.born;
    if (age < 0) continue;
    const k = age / e.life;
    ctx.save();
    if (e.kind === "flash") {
      ctx.globalAlpha = 1 - k;
      circle(ctx, e.x * t, e.y * t, t * (0.2 + 0.35 * k), null, e.color, t * 0.06);
    } else if (e.kind === "text") {
      ctx.globalAlpha = k < 0.75 ? 1 : 1 - (k - 0.75) / 0.25;
      ctx.font = `900 ${Math.round(t * (e.text.length > 4 ? 0.26 : 0.42))}px system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const y = (e.y - 0.3 - k * 0.9) * t;
      ctx.lineWidth = t * 0.08; ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.strokeText(e.text, e.x * t, y);
      ctx.fillStyle = e.color; ctx.fillText(e.text, e.x * t, y);
    } else if (e.kind === "confetti") {
      const x = e.x + e.vx * age, y = e.y + e.vy * age + 0.0000035 * age * age;
      ctx.globalAlpha = 1 - k;
      ctx.translate(x * t, y * t); ctx.rotate(e.rot + age / 120);
      ctx.fillStyle = e.color; ctx.fillRect(-t * 0.04, -t * 0.02, t * 0.08, t * 0.04);
    } else if (e.kind === "steam") {
      ctx.globalAlpha = 0.45 * (1 - k);
      circle(ctx, (e.x + e.drift * age) * t, (e.y - k * 0.55) * t, t * (0.05 + 0.08 * k), "#ffffff");
    } else if (e.kind === "spark") {
      ctx.globalAlpha = 1 - k;
      ctx.strokeStyle = e.color; ctx.lineWidth = t * 0.025;
      const s = t * 0.08 * (1 + k);
      ctx.beginPath(); ctx.moveTo(e.x * t - s, e.y * t); ctx.lineTo(e.x * t + s, e.y * t);
      ctx.moveTo(e.x * t, e.y * t - s); ctx.lineTo(e.x * t, e.y * t + s); ctx.stroke();
    }
    ctx.restore();
  }
}
requestAnimationFrame(render);

// ============================================================================
// HUD and side panel
// ============================================================================

function bumpStat(id) {
  const el = $(id);
  el.classList.remove("bump"); void el.offsetWidth; el.classList.add("bump");
}

function updateHud() {
  if (!view) return;
  const s = view.state;
  $("score").textContent = Math.round(s.score);
  $("soups").textContent = s.soups;
  const left = Math.max(0, view.length - s.timestep);
  const secs = Math.ceil(left / view.sps);
  $("timer-fill").style.transform = `scaleX(${left / view.length})`;
  $("timer-text").textContent = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
  $("hud").querySelector(".timer").classList.toggle("low", left / view.length < 0.2);
}

const icons = {};
function itemIcon(obj) {
  const key = obj ? `${obj.name}:${(obj.ingredients || []).join("+")}` : "none";
  if (!(key in icons)) icons[key] = obj ? iconURL((c, s) => drawItem(c, obj, s / 2, s / 2, s * 0.8)) : "";
  return icons[key];
}

function renderSidePanel() {
  if (!view) return;
  $("players").innerHTML = view.seats.map((seat, i) => {
    const held = view.state.players[i].held;
    const who = seat === null ? "You" : seat;
    const role = `${SEAT_NAMES[i].toLowerCase()} · ${held ? "holding " + (held.name === "soup" ? "soup" : held.name) : "empty hands"}`;
    return `<div class="player"><span class="swatch" style="background:${SEAT_COLORS[i]}"></span>
      <div class="who"><b>${who}</b><small>${role}</small></div>${held ? `<img src="${itemIcon(held)}" alt="">` : ""}</div>`;
  }).join("");
}

function renderOrders() {
  $("orders").innerHTML = view.orders.map((o) => `
    <div class="order${o.bonus ? " bonus" : ""}">
      <span class="icons">${o.ingredients.map((i) => `<img src="${itemIcon({ name: i })}" alt="${i}" title="${i}">`).join("")}</span>
      <span class="pts">${o.value}</span><span class="star">${o.bonus ? "⭐" : ""}</span>
    </div>`).join("");
}

// ============================================================================
// Connection
// ============================================================================

let socket = null;
const pending = [];
function connect() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.onopen = () => { while (pending.length) socket.send(pending.shift()); };
  socket.onmessage = (event) => handleMessage(JSON.parse(event.data));
  socket.onclose = () => {
    if (view && !view.over) showError("Connection to the game server was lost. Is it still running? Reload the page to retry.");
    socket = null;
  };
}
function send(message) {
  const text = JSON.stringify(message);
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(text);
  else { pending.push(text); if (!socket) connect(); }
}

function handleMessage(msg) {
  if (msg.type === "init") {
    setupView(msg);
    closeAllModals();
    $("hud").hidden = false;
    renderOrders(); renderSidePanel(); updateHud();
    $("controls").hidden = !view.seats.includes(null);
    startCountdown();
  } else if (msg.type === "state" && view) {
    onState(msg);
  } else if (msg.type === "over" && view) {
    view.over = true;
    $("btn-pause").disabled = true;
    sound.end();
    showGameOver(msg);
  } else if (msg.type === "error") {
    showError(msg.message);
  }
}

// ============================================================================
// Flow: menu -> countdown -> play -> game over
// ============================================================================

let options = null;
const settings = store.get("oc-settings", {});
let countdownTimer = null;

function showError(text) {
  const el = $("error");
  el.textContent = text; el.hidden = false;
  openModal("menu");
}

function startCountdown() {
  clearInterval(countdownTimer);
  const banner = $("countdown");
  const skip = new URLSearchParams(location.search).has("nocountdown");
  let n = skip ? 0 : 3;
  const show = () => {
    banner.hidden = false; banner.textContent = n > 0 ? n : "Cook!";
    banner.classList.remove("pop"); void banner.offsetWidth; banner.classList.add("pop");
    n > 0 ? sound.beep() : sound.go();
  };
  if (!skip) show();
  countdownTimer = setInterval(() => {
    n -= 1;
    if (n >= 0) { show(); return; }
    clearInterval(countdownTimer);
    banner.hidden = true;
    setPaused(false);
  }, skip ? 10 : 750);
}

function setPaused(paused) {
  if (!view || view.over) return;
  view.paused = paused;
  send({ type: "pause", paused });
  $("paused").hidden = !paused;
  $("btn-pause").disabled = false;
  $("btn-pause").textContent = paused ? "▶" : "⏸";
  heldKeys.length = 0; heldPointer = null;
}

function showGameOver(msg) {
  const humanPlays = view.seats.includes(null);
  $("over-title").textContent = humanPlays ? (msg.score > 0 ? "Time's up, nice cooking!" : "Time's up!") : "Match over";
  $("over-score").textContent = Math.round(msg.score);
  $("over-soups").textContent = msg.soups;
  const ref = msg.reference || {};
  const scale = view.length / 400;
  const parts = [];
  if (ref.self !== undefined) parts.push(`about <b>${Math.round(ref.self * scale)}</b> with a copy of itself`);
  if (ref.human_bc !== undefined) parts.push(`about <b>${Math.round(ref.human_bc * scale)}</b> with the human-like model`);
  $("over-reference").innerHTML = parts.length
    ? `For comparison, over ${view.length} steps this AI averaged ${parts.join(" and ")} in the project's evaluation.`
    : "";
  setTimeout(() => openModal("gameover"), 700);
}

function openModal(id) {
  ["menu", "help", "gameover"].forEach((m) => { $(m).hidden = m !== id; });
}
function closeAllModals() { ["menu", "help", "gameover"].forEach((m) => { $(m).hidden = true; }); }
function modalOpen() { return ["menu", "help", "gameover"].some((m) => !$(m).hidden); }

let helpPausedGame = false;
function openHelp() {
  if (view && !view.over && !view.paused) { setPaused(true); helpPausedGame = true; }
  openModal("help");
}
function closeHelp() {
  $("help").hidden = true;
  store.set("oc-seen-help", true);
  if (helpPausedGame) { helpPausedGame = false; setPaused(false); }
  else if (!view || view.over) openModal("menu");
}

// ---------- start screen ----------

function seatChoice() { return document.querySelector("#seat-choice .on").dataset.seat; }

function buildMenu() {
  const kitchens = $("kitchens");
  kitchens.innerHTML = "";
  options.layouts.forEach((layout) => {
    const card = document.createElement("button");
    card.className = "kitchen"; card.dataset.layout = layout.name;
    const preview = document.createElement("canvas");
    const t = 22, w = layout.terrain[0].length, h = layout.terrain.length;
    preview.width = w * t * 2; preview.height = h * t * 2;
    preview.style.width = `${w * t}px`; preview.style.height = `${h * t}px`;
    const pctx = preview.getContext("2d"); pctx.scale(2, 2);
    drawTerrain(pctx, layout.terrain, t);
    const note = layout.partners.length === 1 ? " · human-like partner only" : "";
    card.append(preview);
    card.insertAdjacentHTML("beforeend", `<b>${layout.name.replace(/_/g, " ")}</b><small>${KITCHEN_INFO[layout.name] || ""}${note}</small>`);
    card.onclick = () => selectKitchen(layout.name);
    kitchens.append(card);
  });
  const segmented = (id, values, labels, current, onPick) => {
    const box = $(id); box.innerHTML = "";
    values.forEach((v, i) => {
      const b = document.createElement("button");
      b.textContent = labels[i]; b.dataset.value = v;
      if (String(v) === String(current)) b.classList.add("on");
      b.onclick = () => { box.querySelectorAll("button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); onPick && onPick(v); };
      box.append(b);
    });
  };
  segmented("speed-choice", Object.keys(options.speeds), Object.keys(options.speeds).map((k) => `${SPEED_NAMES[k] || k} (${options.speeds[k]}/s)`),
    settings.speed || "normal", (v) => {
      if (view && !view.over) {
        send({ type: "speed", speed: v });
        view.sps = options.speeds[v];
        view.tickMs = 1000 / view.sps;
      }
    });
  segmented("length-choice", options.lengths, options.lengths.map((n) => `${n} steps`), settings.length || 200);
  document.querySelectorAll("#seat-choice button").forEach((b) => {
    b.classList.toggle("on", b.dataset.seat === String(settings.seat ?? "0"));
    b.onclick = () => {
      document.querySelectorAll("#seat-choice button").forEach((x) => x.classList.remove("on"));
      b.classList.add("on"); updatePartnerFields();
    };
  });
  const first = options.layouts.find((l) => l.name === settings.layout) || options.layouts[0];
  selectKitchen(first.name);
}

function selectKitchen(name) {
  document.querySelectorAll(".kitchen").forEach((k) => k.classList.toggle("on", k.dataset.layout === name));
  const layout = options.layouts.find((l) => l.name === name);
  const fill = (select, preferred) => {
    select.innerHTML = layout.partners.map((p) => `<option>${p}</option>`).join("");
    select.value = layout.partners.includes(preferred) ? preferred : layout.partners[0];
  };
  fill($("partner"), settings.partner);
  fill($("partner2"), settings.partner2 || layout.partners[layout.partners.length - 1]);
  updatePartnerFields();
}

function updatePartnerFields() {
  const watch = seatChoice() === "watch";
  $("partner2-field").hidden = !watch;
  $("partner-label").textContent = watch ? "Green chef AI" : "AI partner";
}

function startGame() {
  sound.ensure();
  $("error").hidden = true;
  const layout = document.querySelector(".kitchen.on").dataset.layout;
  const seat = seatChoice();
  const partner = $("partner").value, partner2 = $("partner2").value;
  const seats = seat === "watch" ? [partner2, partner] : seat === "0" ? [null, partner] : [partner, null];
  const speed = document.querySelector("#speed-choice .on").dataset.value;
  const length = Number(document.querySelector("#length-choice .on").dataset.value);
  Object.assign(settings, { layout, seat, partner, partner2, speed, length });
  store.set("oc-settings", settings);
  send({ type: "start", layout, seats, speed, length });
}

// ============================================================================
// Input
// ============================================================================

const KEYS = {
  ArrowUp: 0, w: 0, W: 0, ArrowDown: 1, s: 1, S: 1, ArrowRight: 2, d: 2, D: 2, ArrowLeft: 3, a: 3, A: 3,
  x: 4, X: 4, " ": 5, e: 5, E: 5,
};
const heldKeys = [];   // movement keys currently held, most recent last: {action, since}
let heldPointer = null; // on-screen button currently held: {action, since}

function canAct() { return view && !view.over && !view.paused && view.seats.includes(null) && !modalOpen(); }

function sendMove(action, held = false) {
  if (canAct()) send({ type: "action", action, held });
}

// A press is one step. Only a key held clearly longer than a tap keeps walking,
// like keyboard auto-repeat: without this delay, a tap that was still down when
// the next tick arrived counted as "held" and moved the chef a second tile.
function holdDelay() {
  return Math.max(260, (view && view.tickMs ? view.tickMs : 200) * 1.3);
}

// While a direction is held long enough, ask for it again on every tick so the chef keeps walking.
function resendHeldMove() {
  if (!canAct()) return;
  const held = heldKeys.length ? heldKeys[heldKeys.length - 1] : heldPointer;
  if (held && held.action < 4 && performance.now() - held.since >= holdDelay()) sendMove(held.action, true);
}

document.addEventListener("keydown", (event) => {
  const tag = (event.target.tagName || "").toLowerCase();
  if (["input", "select", "textarea"].includes(tag)) return;
  const key = event.key;
  if (!$("help").hidden && (key === "Escape" || key === "h" || key === "H" || key === "Enter")) { event.preventDefault(); closeHelp(); return; }
  if (key === "h" || key === "H") { openHelp(); return; }
  if (key === "m" || key === "M") { toggleSound(); return; }
  if (key === "i" || key === "I") { toggleIntent(); return; }
  if (modalOpen()) return;
  if (key === "p" || key === "P" || key === "Escape") { if (view && !view.over) setPaused(!view.paused); return; }
  if (!(key in KEYS)) return;
  event.preventDefault();
  if (event.repeat) return;
  const action = KEYS[key];
  if (action < 4) {
    releaseKey(action);
    heldKeys.push({ action, since: performance.now() });
  }
  sendMove(action);
});
function releaseKey(action) {
  const i = heldKeys.findIndex((k) => k.action === action);
  if (i >= 0) heldKeys.splice(i, 1);
}
document.addEventListener("keyup", (event) => releaseKey(KEYS[event.key]));
window.addEventListener("blur", () => { heldKeys.length = 0; heldPointer = null; });
document.addEventListener("visibilitychange", () => { if (document.hidden && view && !view.over && !view.paused) setPaused(true); });

document.querySelectorAll("#controls button[data-action]").forEach((b) => {
  const action = Number(b.dataset.action);
  b.addEventListener("pointerdown", (e) => {
    e.preventDefault(); b.classList.add("down");
    heldPointer = { action, since: performance.now() };
    sendMove(action);
  });
  const release = () => { b.classList.remove("down"); if (heldPointer && heldPointer.action === action) heldPointer = null; };
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => b.addEventListener(ev, release));
});

function toggleSound() {
  sound.enabled = !sound.enabled; store.set("oc-sound", sound.enabled); sound.ensure();
  $("btn-sound").setAttribute("aria-pressed", String(sound.enabled));
  $("btn-sound").textContent = sound.enabled ? "🔊" : "🔇";
}
function toggleIntent() {
  showIntent = !showIntent; store.set("oc-intent", showIntent);
  $("btn-intent").setAttribute("aria-pressed", String(showIntent));
}

$("btn-sound").onclick = toggleSound;
$("btn-intent").onclick = toggleIntent;
$("btn-pause").onclick = () => { if (view && !view.over) setPaused(!view.paused); };
$("paused").onclick = () => setPaused(false);
$("btn-help").onclick = openHelp;
$("btn-menu").onclick = () => { if (view && !view.over && !view.paused) setPaused(true); openModal("menu"); };
$("menu-help").onclick = () => openModal("help");
$("help-close").onclick = closeHelp;
$("start").onclick = startGame;
$("over-again").onclick = startGame;
$("over-menu").onclick = () => openModal("menu");

// ============================================================================
// Boot
// ============================================================================

function buildHelpSteps() {
  const steps = [
    [(c, s) => { drawCrate(c, 0, 0, s, "onion"); }, "<b>Grab an ingredient</b>: walk up to an onion or tomato crate and press <kbd>Space</kbd>."],
    [(c, s) => { drawPotBase(c, 0, 0, s); drawPotContents(c, s / 2, s * 0.47, s, { ingredients: ["tomato", "onion"] }, 0, 5); }, "<b>Put it in a pot</b>: face the pot and press <kbd>Space</kbd>. A pot holds up to 3 ingredients."],
    [(c, s) => { drawPotBase(c, 0, 0, s); drawPotContents(c, s / 2, s * 0.47, s, { ingredients: ["tomato"], cooking: true, tick: 3, cook_time: 7 }, 0, 5); }, "<b>Start cooking</b>: with <i>empty hands</i>, face the pot and press <kbd>Space</kbd>. The ring fills up."],
    [(c, s) => { drawDishStack(c, 0, 0, s); }, "<b>Grab a dish</b> from the plate stack."],
    [(c, s) => { drawSoupDish(c, s / 2, s / 2, s * 0.8, ["tomato", "tomato"]); }, "<b>Scoop the soup</b> once the pot glows green: face it holding the dish and press <kbd>Space</kbd>."],
    [(c, s) => { drawServe(c, 0, 0, s); }, "<b>Deliver it</b>: carry the soup to the serving bell and press <kbd>Space</kbd>."],
  ];
  $("help-steps").innerHTML = steps.map(([draw, text], i) =>
    `<div class="step"><span class="num">${i + 1}</span><img src="${iconURL(draw, 108)}" alt=""><div>${text}</div></div>`).join("");
}

async function boot() {
  $("btn-sound").textContent = sound.enabled ? "🔊" : "🔇";
  $("btn-sound").setAttribute("aria-pressed", String(sound.enabled));
  $("btn-intent").setAttribute("aria-pressed", String(showIntent));
  buildHelpSteps();
  try {
    options = await (await fetch("/api/options")).json();
  } catch (e) {
    showError("Could not reach the game server.");
    return;
  }
  buildMenu();
  connect();
  // URL options, e.g. ?screen=help, or ?auto=watch&layout=...&a=...&b=... to start immediately.
  const params = new URLSearchParams(location.search);
  if (params.get("auto")) {
    const layout = params.get("layout") || options.layouts[0].name;
    const partners = options.layouts.find((l) => l.name === layout).partners;
    const a = params.get("a") || partners[0], b = params.get("b") || partners[partners.length - 1];
    const seats = params.get("auto") === "watch" ? [a, b] : [null, a];
    if (params.has("intent")) { showIntent = true; }
    send({ type: "start", layout, seats, speed: params.get("speed") || "normal", length: Number(params.get("length") || 200) });
  } else if (params.get("screen") === "help" || (params.get("screen") !== "menu" && !store.get("oc-seen-help", false))) {
    openModal("help");  // first visit: explain the game before the menu
  } else {
    openModal("menu");
  }
}
boot();

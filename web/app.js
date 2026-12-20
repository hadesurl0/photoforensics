/* PhotoForensics — фронтенд (без фреймворков). Все данные с сервера выводятся через esc(). */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (x) => String(x ?? "—").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => Math.round(p * 100);
const COLORS = { red: "#FF3B30", orange: "#FF9500", green: "#34C759" };

const state = { items: [], current: null, health: null, stream: null, layer: "ela", opacity: 70, map: null };

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg;
  document.body.appendChild(t); setTimeout(() => t.remove(), 6000);
}

function caseId() {
  const d = new Date(), p = (n) => String(n).padStart(2, "0");
  return `PF-${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
}
const CASE = { case_id: caseId(), examiner: "", organization: "МУИТ, кафедра кибербезопасности",
  question: "Является ли изображение подлинной фотографией? Подвергалось ли оно монтажу или генерации ИИ?" };

/* ---------------- старт ---------------- */
async function boot() {
  try {
    const h = await (await fetch("/api/health")).json();
    state.health = h;
    const pm = $("#pill-ml"); pm.textContent = h.ml ? "Детектор ИИ готов" : "Детектор ИИ не установлен"; pm.classList.add(h.ml ? "ok" : "off");
    const pc = $("#pill-c2pa"); pc.textContent = h.c2pa ? "Проверка C2PA готова" : "C2PA недоступна"; pc.classList.add(h.c2pa ? "ok" : "off");
    if (!h.ml) $("#opt-ml").checked = false;
  } catch { /* сервер ещё просыпается */ }
  loadSamples(); loadMetrics();
}

async function loadSamples() {
  const list = await (await fetch("/api/samples")).json();
  $("#samples").innerHTML = list.map((s) => `<button class="sample" data-f="${esc(s.file)}">
    <img src="${esc(s.url)}" alt="" loading="lazy"><div><b>${esc(s.title)}</b><span>${esc(s.desc)}</span></div></button>`).join("");
  $$(".sample").forEach((b) => b.onclick = () => enqueue({ sample: b.dataset.f, name: b.dataset.f, thumb: `/api/samples/${b.dataset.f}` }));
}

async function loadMetrics() {
  const m = await (await fetch("/api/metrics")).json();
  const d = m.detector_v3;
  if (!d) return;
  const t = d.headline;
  $("#metrics").innerHTML = [
    ["Accuracy", `${pct(t.accuracy)}%`], ["ROC-AUC", t.roc_auc.toFixed(3)],
    ["Recall (ловим ИИ)", `${pct(t.recall)}%`], ["Precision", `${pct(t.precision)}%`],
  ].map(([k, v]) => `<div class="metric"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`).join("")
    + `<div class="note">${esc(d.headline_note)}</div>`;
}

/* ---------------- ввод ---------------- */
$$(".seg button").forEach((b) => b.onclick = () => {
  $$(".seg button").forEach((x) => x.classList.toggle("on", x === b));
  $$(".pane").forEach((p) => p.classList.toggle("on", p.dataset.pane === b.dataset.tab));
});
const drop = $("#drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => addFiles(ev.dataTransfer.files));
$("#files").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
document.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])]; if (f.length) addFiles(f); });
function addFiles(files) {
  [...files].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|tiff?)$/i.test(f.name))
    .forEach((f) => enqueue({ file: f, name: f.name, thumb: URL.createObjectURL(f) }));
}
$("#url-form").onsubmit = (e) => { e.preventDefault(); const u = $("#url").value.trim(); if (u) enqueue({ url: u, name: u.split("/").pop().slice(0, 40) || "ссылка" }); };

$("#cam-on").onclick = async () => {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    const v = $("#video"); v.srcObject = state.stream; await v.play(); $("#cam-shot").disabled = false;
  } catch { toast("Нет доступа к камере"); }
};
$("#cam-shot").onclick = () => {
  const v = $("#video"), c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((b) => enqueue({ file: new File([b], "camera.jpg", { type: "image/jpeg" }), name: "camera.jpg", thumb: URL.createObjectURL(b) }), "image/jpeg", 0.95);
};
$("#new").onclick = () => { $("#home").hidden = false; $("#result").hidden = true; window.scrollTo({ top: 0, behavior: "smooth" }); };

/* ---------------- очередь ---------------- */
let running = false;
function enqueue(src) {
  const item = { id: crypto.randomUUID(), ...src, status: "wait", data: null };
  state.items.push(item);
  $("#queue-wrap").hidden = false; $("#home").hidden = true;
  renderQueue(); pump();
  if (!state.current) select(item.id);
}
async function pump() {
  if (running) return;
  const item = state.items.find((i) => i.status === "wait");
  if (!item) return;
  running = true; item.status = "run"; renderQueue(); if (state.current === item.id) renderResult();
  const fd = new FormData();
  if (item.file) fd.append("file", item.file); else if (item.url) fd.append("url", item.url); else fd.append("sample", item.sample);
  fd.append("ml", $("#opt-ml").checked); fd.append("pixels", $("#opt-px").checked);
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    item.data = j; item.status = "done"; item.thumb = item.thumb || j.images?.original;
  } catch (e) { item.status = "error"; item.error = e.message; toast(`${item.name}: ${e.message}`); }
  running = false; renderQueue(); if (state.current === item.id) renderResult(); pump();
}
function renderQueue() {
  $("#queue").innerHTML = state.items.map((i) => {
    const st = i.status === "done" ? `<span class="dot ${i.data.verdict_level}"></span>${esc(shortVerdict(i.data))}`
      : i.status === "run" ? `<span class="spin"></span>исследуем…` : i.status === "error" ? `<span class="dot red"></span>ошибка` : `<span class="dot"></span>в очереди`;
    return `<div class="qi ${state.current === i.id ? "on" : ""}" data-id="${i.id}">
      ${i.thumb ? `<img src="${esc(i.thumb)}" alt="">` : `<img alt="">`}<div class="n">${esc(i.name)}</div><div class="st">${st}</div></div>`;
  }).join("");
  $$(".qi").forEach((q) => q.onclick = () => select(q.dataset.id));
}
function shortVerdict(d) {
  const c = new Set(d.findings.map((f) => f.code));
  if (d.verdict_kind) return KIND[d.verdict_kind].short;
  if (["AI_METADATA", "C2PA_AI", "AI_MODEL_HIGH"].some((x) => c.has(x))) return "ИИ-генерация";
  if (["COPY_MOVE", "C2PA_INVALID", "ELA_HOTSPOT"].some((x) => c.has(x))) return "монтаж";
  return d.verdict_level === "green" ? "чисто" : "есть вопросы";
}
function select(id) { state.current = id; renderQueue(); renderResult(); }

/* ---------------- результат ---------------- */
function risk(d) {
  const codes = new Set(d.findings.map((f) => f.code));
  const p = d.ai?.ml_probability;
  let r = 12;
  if (p != null) r = Math.max(r, pct(p));
  if (codes.has("AI_METADATA") || codes.has("C2PA_AI")) r = Math.max(r, 92);
  if (["COPY_MOVE", "C2PA_INVALID", "ELA_HOTSPOT"].some((x) => codes.has(x))) r = Math.max(r, 85);
  const warn = d.findings.some((f) => f.level === "warning");
  if (warn) r = Math.max(r, 45);
  if (codes.has("C2PA_TRUSTED") && !warn && !(p > 0.3)) r = 6;
  return Math.min(r, 99);
}
const KIND = {
  ai: { short: "ИИ-генерация", title: "ИИ-генерация", cls: "ai" },
  tamper: { short: "монтаж", title: "Монтаж", cls: "tamper" },
  edited: { short: "обработка", title: "Обработка", cls: "edited" },
  screenshot: { short: "скриншот", title: "Скриншот", cls: "unclear" },
  unclear: { short: "есть вопросы", title: "Есть вопросы", cls: "unclear" },
  clean: { short: "чисто", title: "Чисто", cls: "clean" },
};
function axes(sc) {
  const row = (name, hint, v, cls) => `<div class="axis ${cls}"><div class="ah"><span>${name}</span><b>${v == null ? "—" : v + "%"}</b></div>
    <div class="abar"><i style="width:${v == null ? 0 : Math.max(2, v)}%"></i></div><div class="ad">${hint}</div></div>`;
  return `<div class="axes">${row("Генерация нейросетью", "PF-Detect + метки ИИ в файле и C2PA", sc.ai, "a-ai")}
    ${row("Монтаж и обработка", "редактор в метаданных, ELA, клонирование, подпись C2PA", sc.edit, "a-edit")}</div>`;
}
function tag(score, n) {
  return `<div class="tagbox" aria-label="Риск ${score} из 100"><div><div class="num">${score}</div><div class="of">риск из 100</div></div><div class="of">Объект № ${n}</div></div>`;
}
function scale(score) {
  return `<div class="scale" aria-hidden="true"><div class="band"><i></i><i></i><i></i></div><div class="ticks"></div>
    <div class="mk" style="left:${score}%"></div><div class="lg"><span>признаков нет</span><span>есть вопросы</span><span>монтаж или ИИ</span></div></div>`;
}
const bar = (p) => `<div class="bar"><div style="width:${Math.max(2, pct(p))}%;background:${p >= 0.7 ? COLORS.red : p >= 0.3 ? COLORS.orange : COLORS.green}"></div></div>`;
const fact = (k, v, cls = "") => `<div class="fact ${cls}"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`;
const fmtDate = (v) => { const m = /^(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d)/.exec(v || ""); return m ? `${m[3]}.${m[2]}.${m[1]} ${m[4]}:${m[5]}` : (v || "—"); };

function renderResult() {
  const item = state.items.find((i) => i.id === state.current);
  if (!item) return;
  $("#result").hidden = false;
  if (item.status !== "done") {
    $("#verdict").className = "verdict orange loading";
    $("#verdict").innerHTML = item.status === "error"
      ? `<div class="body"><div class="lbl">Файл не исследован</div><div class="ttl">${esc(item.error)}</div></div>`
      : `<div class="body"><div class="spin" style="width:36px;height:36px;border-width:4px"></div><div><div class="lbl">Идёт исследование</div>
         <div class="ttl">${esc(item.name)}</div><div class="sub">Считаем хэши, читаем метаданные, проверяем подпись C2PA, пиксели и детектор ИИ. Первый запуск нейросети занимает до минуты.</div></div></div>`;
    $("#signals").innerHTML = ""; $$(".tab").forEach((t) => t.innerHTML = "");
    return;
  }
  const d = item.data, codes = new Set(d.findings.map((f) => f.code)), color = COLORS[d.verdict_level];
  const warns = d.findings.filter((f) => f.level === "warning").length;
  $("#verdict").className = `verdict ${d.verdict_level}`;
  const score = risk(d), num = state.items.indexOf(item) + 1;
  const K = KIND[d.verdict_kind] || KIND.unclear, sc = d.scores || { ai: d.ai?.ml_probability != null ? pct(d.ai.ml_probability) : null, edit: 0 };
  $("#verdict").className = `verdict ${d.verdict_level} k-${K.cls}`;
  $("#verdict").innerHTML = `<div class="kindbox"><div class="kind">${K.title}</div><div class="of">Объект № ${num}</div></div><div class="body"><div class="lbl">Вывод эксперта</div><div class="ttl">${esc(d.verdict)}</div>
    ${axes(sc)}<div class="sub">${esc(d.file.name)}. Тревожных признаков: ${warns} из ${d.findings.length}. SHA-256 <span class="mono">${esc(d.hashes.sha256.slice(0, 16))}…</span></div></div>
    <div class="act"><button class="btn primary" id="go-pdf">Оформить заключение</button></div>`;
  $("#go-pdf").onclick = () => openTab("report");

  const sig = (k, v, dd, cls) => `<div class="sig ${cls}"><div class="k">${k}</div><div class="v">${esc(v)}</div><div class="d">${esc(dd)}</div></div>`;
  const metaBad = ["EDITED", "MODIFIED_AFTER_CAPTURE", "NO_METADATA", "AI_METADATA"].some((x) => codes.has(x));
  const pv = d.provenance || {}, px = d.pixels, p = d.ai?.ml_probability;
  let c2 = !pv.available ? sig("C2PA", "Не проверялось", "нет SDK", "") : !pv.present ? sig("C2PA", "Нет подписи", "Content Credentials нет", "")
    : pv.state === "Trusted" ? sig("C2PA", "Подпись верна", pv.signer, pv.ai_source ? "bad" : "ok")
    : pv.state === "Valid" ? sig("C2PA", "Не доверенная", pv.signer, "warn") : sig("C2PA", "Подделка / изменено", "подпись не сходится", "bad");
  $("#signals").innerHTML = sig("Метаданные", metaBad ? "Подозрительно" : "Чисто", d.summary.device || d.file.format, metaBad ? "warn" : "ok") + c2
    + (px ? sig("Пиксели", px.copymove_found || px.ela_suspicious ? "Следы монтажа" : "Без аномалий",
      px.copymove_found ? "найден клон фрагмента" : `JPEG Q≈${px.jpeg_quality ?? "—"}`, px.copymove_found || px.ela_suspicious ? "bad" : "ok") : sig("Пиксели", "Не проверялось", "выключено", ""))
    + (p == null ? sig("Нейросеть", "Не запускалась", "выключено", "") : sig("Нейросеть", `ИИ: ${pct(p)}%`, d.ai.ml_scale, p >= 0.7 ? "bad" : p >= 0.3 ? "warn" : "ok"));

  renderOverview(d, codes); renderAI(d); renderC2PA(pv); renderPixels(d); renderMap(d); renderMeta(d); renderHash(d); renderReport(d);
}

function renderOverview(d, codes) {
  const s = d.summary, f = d.file;
  const finds = [...d.findings].sort((a, b) => (a.level === "warning" ? 0 : 1) - (b.level === "warning" ? 0 : 1))
    .map((x) => `<div class="find ${x.level}"><span class="dot"></span><div>${esc(x.message)}</div></div>`).join("");
  $("#t-overview").innerHTML = `<div class="two"><div class="exhibit"><span class="corner" aria-hidden="true"></span><img class="photo" src="${d.images.original}" alt="Исследуемое изображение"></div><div>
    <div class="facts">${fact("Устройство", s.device, s.device ? "" : "warn") + fact("Программа", s.software, codes.has("EDITED") ? "bad" : "")
      + fact("Дата съёмки", fmtDate(s.date_taken)) + fact("Изменено", fmtDate(s.date_modified), codes.has("MODIFIED_AFTER_CAPTURE") ? "warn" : "")
      + fact("Формат", `${f.format} · ${f.resolution}`) + fact("Размер", `${Math.round(f.size_bytes / 1024)} КБ`)
      + fact("GPS", s.latitude != null ? `${s.latitude.toFixed(5)}, ${s.longitude.toFixed(5)}` : null, s.latitude != null ? "warn" : "")
      + fact("Источник", d.source || "загрузка")}</div><h3>Признаки</h3>${finds}</div></div>`;
}

function renderAI(d) {
  const ai = d.ai || {}, info = state.health?.detector_info || {};
  if (ai.ml_probability == null) { $("#t-ai").innerHTML = `<p class="muted">Нейросеть не запускалась — включите «Детектор ИИ» на главной и загрузите файл ещё раз.</p>`; return; }
  const models = Object.entries(ai.ml_scores || {}).map(([k, v]) => { const m = info[k] || { name: k };
    return `<div class="model"><div class="r"><span><b>${esc(m.name)}</b> · ${esc(m.venue || "")}</span><span>${pct(v)}%</span></div>${bar(v)}
      <div class="ref">${esc(m.arch || "")}${m.license ? " · лицензия " + esc(m.license) : ""}${m.url ? ` · <a href="${esc(m.url)}" target="_blank" rel="noopener">статья</a>` : ""}</div></div>`; }).join("");
  const canHeat = (state.health?.detectors || []).includes("pfdetect");
  const heat = d.images.ai_heatmap
    ? `<div class="heat"><img src="${d.images.ai_heatmap}" alt="Карта признаков ИИ"></div>
       <p class="muted">Картинка делится на 9 перекрывающихся окон, каждое оценивает детектор. Красным — участки, которые модель считает сгенерированными.</p>`
    : `<img class="photo" src="${d.images.original}" alt="Исследуемое изображение">
       ${canHeat ? `<p style="margin-top:14px"><button class="btn" id="mk-heat">Показать, где модель видит ИИ</button></p>` : ""}`;
  const sig = (ai.signals || []).map((s) => `<div class="find warning"><span class="dot"></span><div>${esc(s)}</div></div>`).join("");
  $("#t-ai").innerHTML = `<div class="two"><div><div class="big">${pct(ai.ml_probability)}%</div>${bar(ai.ml_probability)}
    <p class="muted" style="margin:10px 0 20px">${esc(ai.ml_scale)}. Вывод по словесной шкале ENFSI, а не «да/нет».</p>${models}
    ${ai.ml_error ? `<div class="find warning"><span class="dot"></span><div>${esc(ai.ml_error)}</div></div>` : ""}
    ${sig ? `<h3 style="margin-top:18px">Следы в метаданных</h3>${sig}` : ""}</div><div>${heat}</div></div>`;
  const hb = $("#mk-heat");
  if (hb) hb.onclick = async () => {
    hb.disabled = true; hb.innerHTML = `<span class="spin" style="display:inline-block;vertical-align:-3px;margin-right:8px"></span>Считаем карту…`;
    try {
      const fd = new FormData(); fd.append("key", d.key);
      const r = await fetch("/api/heatmap", { method: "POST", body: fd });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      d.images.ai_heatmap = (await r.json()).image; renderAI(d);
    } catch (e) { toast(`Карта не построилась: ${e.message}`); hb.disabled = false; hb.textContent = "Показать, где модель видит ИИ"; }
  };
}

function renderC2PA(pv) {
  if (!pv.available) { $("#t-c2pa").innerHTML = `<p class="muted">SDK C2PA не установлен (нужен Python 3.10+ и c2pa-python).</p>`; return; }
  if (!pv.present) { $("#t-c2pa").innerHTML = `<h3>Content Credentials не найдены</h3><p class="muted">Подписи нет — так у большинства фото из мессенджеров и соцсетей.
    ChatGPT, Adobe Firefly, Leica, Sony и Google Pixel подписывают свои файлы; если подпись стёрли, это тоже говорит о пересохранении.</p>`; return; }
  const acts = (pv.actions || []).map((a) => `<div class="it"><div class="t">${esc(a.when || "")}</div><b>${esc(a.label)}</b>${a.agent ? " · " + esc(a.agent) : ""}</div>`).join("")
    + (pv.ingredients || []).map((i) => `<div class="it"><div class="t">ингредиент</div>${esc(i)}</div>`).join("");
  $("#t-c2pa").innerHTML = `<div class="two"><div><h3>${esc(pv.verdict)}</h3><div class="facts">
    ${fact("Статус", pv.state, pv.state === "Invalid" ? "bad" : pv.state === "Valid" ? "warn" : "") + fact("Подписант", pv.signer) + fact("Издатель сертификата", pv.issuer)
      + fact("Время подписи", (pv.signed_at || "").slice(0, 19).replace("T", " ")) + fact("Приложение", pv.generator) + fact("Алгоритм", pv.alg)}</div>
    ${pv.ai_source ? `<div class="find warning"><span class="dot"></span><div>Манифест указывает: ${esc(pv.ai_source)}</div></div>` : ""}
    ${(pv.failures || []).map((x) => `<div class="find warning"><span class="dot"></span><div>${esc(x)}</div></div>`).join("")}</div>
    <div><h3>История правок</h3><div class="tl">${acts || '<span class="muted">действий не записано</span>'}</div>
    <p class="muted">Проверка через официальный SDK c2pa-rs: подпись COSE, цепочка сертификатов до C2PA Trust List, хэш-привязка к пикселям.</p></div></div>`;
}

function renderPixels(d) {
  const px = d.pixels;
  if (!px) { $("#t-px").innerHTML = `<p class="muted">Анализ пикселей выключен.</p>`; return; }
  const L = { ela: ["ELA", d.images.ela], noise: ["Шум", d.images.noise], copymove: ["Copy-move", d.images.copymove] };
  const txt = {
    ela: `<h3>Error Level Analysis</h3><p class="muted">Фото пересохраняется в JPEG Q95 и сравнивается с оригиналом. Вставка, сжатая иначе, светится сильнее соседей с такой же текстурой. Края и мелкие детали светятся всегда — это норма.</p>
      <div class="facts">${fact("Локальный выброс", `${px.ela_score} σ`, px.ela_suspicious ? "bad" : "") + fact("Качество JPEG", px.jpeg_quality ?? "—")}</div>`,
    noise: `<h3>Карта локального шума</h3><p class="muted">σ шума в блоках 32×32 по вейвлет-подполосе HH (Lyu, IJCV 2014). Фрагмент с другой камеры или после размытия выделяется пятном другого цвета.</p>`,
    copymove: `<h3>Copy-move</h3><p class="muted">SIFT-точки сопоставляются внутри кадра (тест g2NN), RANSAC ищет одно общее смещение. Красные линии — пары, подтверждённые геометрией (Amerini, IEEE TIFS 2011).</p>
      <div class="facts">${fact("Согласованных пар", `${px.copymove_inliers} из ${px.copymove_matches}`, px.copymove_found ? "bad" : "") + fact("Вывод", px.copymove_found ? "клонирование найдено" : "не найдено", px.copymove_found ? "bad" : "")}</div>`,
  };
  const cur = L[state.layer]?.[1] ? state.layer : "ela";
  $("#t-px").innerHTML = `<div class="seg layers">${Object.entries(L).map(([k, [n, src]]) => `<button class="${k === cur ? "on" : ""}" data-l="${k}" ${src ? "" : "disabled"}>${n}</button>`).join("")}</div>
    <div class="two"><div><div class="exhibit"><span class="corner" aria-hidden="true"></span><div class="viewer"><img src="${d.images.original}" alt="Оригинал">
      <img class="ov" id="ov" src="${L[cur][1] || ""}" alt="Слой анализа" style="opacity:${cur === "copymove" ? 1 : state.opacity / 100}"></div></div>
      ${cur !== "copymove" ? `<label class="muted" style="display:block;margin-top:10px">Прозрачность слоя <input class="range" type="range" min="0" max="100" value="${state.opacity}" id="op"></label>` : ""}</div>
    <div>${txt[cur]}${(px.notes || []).map((n) => `<p class="muted">${esc(n)}</p>`).join("")}</div></div>`;
  $$("#t-px .layers button").forEach((b) => b.onclick = () => { state.layer = b.dataset.l; renderPixels(d); });
  const op = $("#op"); if (op) op.oninput = () => { state.opacity = +op.value; $("#ov").style.opacity = op.value / 100; };
}

function renderMap(d) {
  const s = d.summary;
  if (s.latitude == null) { $("#t-map").innerHTML = `<p class="muted">GPS-координат в файле нет.</p>`; return; }
  $("#t-map").innerHTML = `<div id="map"></div><p class="muted"><a href="https://maps.google.com/?q=${s.latitude},${s.longitude}" target="_blank" rel="noopener">Google Maps</a> ·
    <a href="https://2gis.kz/geo/${s.longitude},${s.latitude}" target="_blank" rel="noopener">2ГИС</a></p>`;
  const draw = () => {
    if (!window.L) return setTimeout(draw, 200);
    const m = L.map("map").setView([s.latitude, s.longitude], 15);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "© OpenStreetMap" }).addTo(m);
    L.marker([s.latitude, s.longitude]).addTo(m);
    state.map = m;
  };
  const tabBtn = $('#tabs button[data-t="map"]');
  tabBtn.onclick = () => { openTab("map"); if (!state.map || !$("#map")._leaflet_id) draw(); else state.map.invalidateSize(); };
  state.map = null;
}

function renderMeta(d) {
  const rows = [];
  for (const [g, o] of [["EXIF", d.exif], ["GPS", d.gps], ["Блоки файла", d.text]]) for (const [k, v] of Object.entries(o || {})) rows.push([g, k, String(v).slice(0, 400)]);
  if (!rows.length) { $("#t-meta").innerHTML = `<p class="muted">Метаданных нет.</p>`; return; }
  $("#t-meta").innerHTML = `<div class="row" style="margin-bottom:10px"><input type="text" id="mq" placeholder="Поиск по тегам: Make, Software, DateTime…"></div>
    <div class="tablewrap"><table><thead><tr><th>Группа</th><th>Тег</th><th>Значение</th></tr></thead><tbody id="mt"></tbody></table></div>`;
  const draw = (q = "") => { $("#mt").innerHTML = rows.filter((r) => (r[1] + r[2]).toLowerCase().includes(q.toLowerCase()))
    .map((r) => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td class="mono">${esc(r[2])}</td></tr>`).join(""); };
  draw(); $("#mq").oninput = (e) => draw(e.target.value);
}

function renderHash(d) {
  $("#t-hash").innerHTML = `<div class="two"><div class="card">${Object.entries(d.hashes).map(([k, v]) => `<div style="margin-bottom:12px"><div class="muted">${k.toUpperCase()}</div><div class="mono">${esc(v)}</div></div>`).join("")}
    <button class="btn" id="cp">Скопировать SHA-256</button></div><div><h3>Цепочка хранения (ISO/IEC 27037)</h3><div class="tl">
    ${(d.custody || []).map((e) => `<div class="it"><div class="t">${esc(e.time)} · ${esc(e.actor)}</div>${esc(e.action)}</div>`).join("")}</div>
    <p class="muted">Файл анализируется только в памяти и не изменяется; хэш повторно сверяется перед выдачей заключения.</p></div></div>`;
  $("#cp").onclick = () => navigator.clipboard.writeText(d.hashes.sha256).then(() => { $("#cp").textContent = "Скопировано ✓"; });
}

function renderReport(d) {
  $("#t-report").innerHTML = `<h3>Карточка дела</h3><div class="form">
    <label>Номер дела<input type="text" data-k="case_id" value="${esc(CASE.case_id)}"></label>
    <label>Эксперт<input type="text" data-k="examiner" value="${CASE.examiner ? esc(CASE.examiner) : ""}" placeholder="Фамилия И.О."></label>
    <label class="full">Организация<input type="text" data-k="organization" value="${esc(CASE.organization)}"></label>
    <label class="full">Вопрос эксперту<textarea data-k="question" rows="2">${esc(CASE.question)}</textarea></label></div>
    <div class="row"><button class="btn primary" data-f="pdf">Скачать PDF-заключение</button><button class="btn" data-f="json">JSON</button><button class="btn" data-f="txt">TXT</button></div>
    <p class="muted">Структура заключения: ISO/IEC 27037 (идентификация, хэши, цепочка хранения), SWGDE (методы и ограничения), ENFSI (словесная шкала вывода).</p>`;
  $$("#t-report [data-k]").forEach((i) => i.oninput = () => { CASE[i.dataset.k] = i.value; });
  $$("#t-report [data-f]").forEach((b) => b.onclick = async () => {
    const fd = new FormData(); fd.append("key", d.key); Object.entries(CASE).forEach(([k, v]) => fd.append(k, v));
    b.disabled = true;
    try {
      const r = await fetch(`/api/report/${b.dataset.f}`, { method: "POST", body: fd });
      if (!r.ok) throw new Error((await r.json()).detail);
      const blob = await r.blob(), a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = `${CASE.case_id || "report"}.${b.dataset.f}`; a.click();
    } catch (e) { toast(e.message); }
    b.disabled = false;
  });
}

function openTab(t) {
  $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === t));
  $$(".tab").forEach((x) => x.classList.toggle("on", x.dataset.t === t));
}
$$("#tabs button").forEach((b) => b.onclick = () => openTab(b.dataset.t));

boot();

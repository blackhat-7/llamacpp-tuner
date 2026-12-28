"use strict"
const isStatic = document.documentElement.hasAttribute("data-static")
const $ = (id) => document.getElementById(id)
const esc = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  )
const countLabel = (n, label) => n + " " + label + (n === 1 ? "" : "s")
const fmt = (n, d = 1) =>
  Number.isFinite(n) ? n.toLocaleString("en-US", { maximumFractionDigits: d }) : "—"
const jobs = {
  coding: "Coding agents",
  chat: "Chat",
  documents: "Long documents",
  writing: "Writing",
}
const preset = {
  "RX 7900 XTX + RTX 4070": [96, ["RX 7900 XTX", 24], ["RTX 4070", 12]],
  "RX 7900 XTX": [64, ["RX 7900 XTX", 24]],
  "RTX 3060": [32, ["RTX 3060", 12]],
  "RTX 4070": [32, ["RTX 4070", 12]],
  "RTX 4090": [64, ["RTX 4090", 24]],
  "RTX 5090": [64, ["RTX 5090", 32]],
  "Apple M4 Pro": [48, ["Apple M4 Pro", 48]],
  "CPU only": [32],
}
const defaults = () => ({
  task: "coding",
  context: 8192,
  reply_tokens: 4096,
  agents: 1,
  min_tps: 0,
  tags: [],
})
let q = defaults(),
  filter = {},
  expanded = new Set(),
  pins = [],
  page = 0,
  full = false,
  screen = "boards",
  hardware = null
let data,
  recipes,
  answer,
  rows,
  active,
  noticeTimer,
  feed = [],
  feedStatus,
  axis = "200k",
  work = "code-cached"
const limit = 12
const tag = (label, k) => `<span class="key ${k}">${label}</span>`
const source = (url, t = "Source ↗") =>
  url === "board-validation.txt" || /^https:\/\//.test(url)
    ? `<a href="${esc(url)}" rel="noreferrer" target="_blank">${esc(t)}</a>`
    : "Source unavailable"
const variant = (r) => [r.quant, r.repo.split("/")[0], r.method, r.engine].join(" · ")
const title = (r) => r.model + " · " + variant(r)
const kl = (id) =>
  data.runs.find((r) => r.recipe_id === id && r.task === "fidelity" && r.id.startsWith("kl-"))
    ?.mean_kl
function remember() {
  if (q.gpus)
    hardware = {
      gpus: q.gpus,
      ram: q.ram,
      ...(q.current ? { current: q.current } : {}),
      ...(q.bandwidth_gbs ? { bandwidth_gbs: q.bandwidth_gbs } : {}),
    }
}
const options = (pairs, sel) =>
  pairs
    .map(([v, t]) => `<option value="${esc(v)}" ${v === sel ? "selected" : ""}>${esc(t)}</option>`)
    .join("")
const choices = (name, values, sel = "", empty = "Any") =>
  `<select name="${name}">${options(
    [
      ["", empty],
      ...Array.from(new Set(values))
        .sort()
        .map((v) => [v, v]),
    ],
    sel,
  )}</select>`
const empty = (h, p) => `<div class="empty"><h3>${esc(h)}</h3><p>${esc(p)}</p></div>`
const metrics = (items) =>
  `<dl>${items.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v ?? "—")}</dd></div>`).join("")}</dl>`
function message(text) {
  $("toast").textContent = text
  clearTimeout(noticeTimer)
  noticeTimer = setTimeout(() => ($("toast").textContent = ""), 3500)
}
function show(title, html) {
  $("dialog-title").textContent = title
  $("detail").innerHTML = html
  if (!$("modal").open) $("modal").showModal()
  $("modal").scrollTop = 0
  $("close").focus({ preventScroll: true })
}
function error(text) {
  $("notice").hidden = !text
  $("notice").textContent = text
}
let worker,
  pending,
  sequence = 0,
  initial
function localRanking(query, signal) {
  const baseline = initial[query.task]
  const standard =
    baseline &&
    Object.keys(query).length === Object.keys(baseline.query).length &&
    Object.entries(query).every(([k, v]) => JSON.stringify(v) === JSON.stringify(baseline.query[k]))
  const stale = Date.now() - Date.parse(data.date) >= 31 * 86400000
  if (standard) return Promise.resolve({ ...baseline, stale })
  return new Promise((resolve, reject) => {
    const id = ++sequence
    const timer = setTimeout(() => {
      if (pending?.id !== id) return
      worker?.terminate()
      worker = null
      pending.reject(Error("Local comparison timed out. Check your connection and retry."))
      pending = null
    }, 30000)
    const first = !worker
    if (first) {
      worker = new Worker("board_worker.js", { type: "module" })
      worker.onerror = () => {
        worker?.terminate()
        worker = null
        pending?.reject(
          Error("Could not load local comparison. Check your connection or use lct board offline."),
        )
        pending = null
      }
      worker.onmessage = ({ data: reply }) => {
        if (reply.id !== pending?.id) return
        if (reply.error) pending.reject(Error(reply.error))
        else
          pending.resolve({
            ...reply.result,
            snapshot: data.snapshot,
            rules: data.rules,
            date: data.date,
            stale,
          })
        pending = null
      }
    }
    signal.addEventListener(
      "abort",
      () => {
        if (pending?.id === id) {
          pending.reject(Error("Cancelled"))
          pending = null
        }
      },
      { once: true },
    )
    pending = {
      id,
      resolve: (result) => {
        clearTimeout(timer)
        resolve(result)
      },
      reject: (error) => {
        clearTimeout(timer)
        reject(error)
      },
    }
    worker.postMessage({ id, query, catalog: first ? JSON.stringify(data) : null })
  })
}
async function request(path, opts = {}) {
  let res = await fetch(isStatic ? path + ".json" : "/v1/" + path, opts)
  if (!res.headers.get("content-type")?.includes("application/json"))
    throw Error("Server unavailable. Reload to retry.")
  let body = await res.json()
  if (!res.ok) throw Error(body.error || "Request failed. Try again.")
  return body
}
function landscape() {
  let lines = ""
  for (let i = 0; i < 45; i++) {
    let u = i / 45,
      path = ""
    for (let x = 0; x <= 700; x += 7) {
      let a = (x - 375 + u * 179) / 99,
        b = (x - 606 + u * 161) / 78
      let y =
        182 +
        93 * u -
        (115 - 23 * u) * Math.exp(-a * a) -
        (37 + 34 * u) * Math.exp(-b * b) +
        13 * Math.sin(x / 49 + 3 * u) +
        4 * Math.cos(x / 24 + 7 * u)
      path += (x ? "L" : "M") + x + " " + y.toFixed(1)
    }
    lines += `<path d="${path} L700 300H0Z" fill="#122e28" stroke="url(#grain)" stroke-width="1.15"/>`
  }
  return `<svg aria-hidden="true" viewBox="0 0 700 245" preserveAspectRatio="none"><defs><linearGradient id="grain"><stop stop-color="#122e28"/><stop offset=".23" stop-color="#447163"/><stop offset=".56" stop-color="#ffa86d"/><stop offset=".85" stop-color="#fb7640"/><stop offset="1" stop-color="#93482c"/></linearGradient></defs>${lines}</svg>`
}
const art = landscape()
function navigate(p) {
  if (!["boards", "guide", "runs", "community", "releases"].includes(p)) return
  if (isStatic && p === "community") p = "boards"
  screen = p
  for (const el of document.querySelectorAll("main>section")) el.hidden = el.id !== p
  for (const el of document.querySelectorAll("nav button"))
    el.setAttribute("aria-current", el.dataset.nav === p ? "page" : "false")
  if (p === "runs") {
    experiment()
    archive()
  }
  if (p === "community") community()
  if (p === "releases") releases()
  window.scrollTo(0, 0)
}
function setup() {
  const specs = hardware ?? { ram: 64, gpus: [] }
  const card = (g) =>
    `<div class="card"><input aria-label="GPU model" name="device" placeholder="GPU model" required maxlength="90" value="${esc(g.name)}" list="names"><input type="number" aria-label="Device memory in GiB" name="vram" min="0.1" max="65536" step="any" required value="${esc(g.vram)}"><button class="box" type="button" data-remove aria-label="Remove device">−</button></div>`
  show(
    "Your hardware",
    `<form id="setup-form">
 <label class="field">Start with a preset${choices("preset", Object.keys(preset), "", "Custom hardware")}</label>
 <div class="line"><h4>Compute devices</h4><span class="note">Memory per device in GiB</span></div>
 <div id="devices"></div><datalist id="names">${[...new Set(Object.values(preset).flatMap((p) => p.slice(1).map((a) => a[0])))].map((n) => `<option>${esc(n)}</option>`).join("")}</datalist>
 <button type="button" id="add" class="box">+ Add GPU</button>
 <p class="note">Leave the device list empty for CPU only. For Apple Silicon, enter one Apple device and the shared memory in both fields.</p>
 <div class="fields"><label>RAM · GiB<input type="number" min="0.1" max="65536" step="any" required name="ram" value="${esc(specs.ram ?? 64)}"></label>
 <label>Measured bandwidth · GB/s (optional)<input type="number" name="bandwidth" min="0.1" step="any" max="100000" value="${esc(specs.bandwidth_gbs)}" placeholder="Single device only"></label></div>
 <label class="field">Compare against your current build${choicesForRecipe()}</label>
 <p class="note">${isStatic ? "Your hardware choices stay in this browser." : "The board sends these choices to this service."} Use <code>lct board --mine</code> for private local detection.</p>
 <div class="controls"><button class="primary">Check my setup →</button><button type="button" class="box" id="cancel">Cancel</button></div></form>`,
  )
  const f = $("setup-form"),
    devices = $("devices")
  devices.innerHTML = specs.gpus.map(card).join("")
  $("cancel").onclick = () => $("modal").close()
  $("add").onclick = () => {
    if (devices.children.length < 64) {
      devices.insertAdjacentHTML("beforeend", card({}))
      devices.lastElementChild.querySelector("input").focus()
    }
  }
  devices.onclick = (e) => {
    if (e.target.hasAttribute("data-remove")) e.target.parentElement.remove()
  }
  f.elements.preset.onchange = (e) => {
    const p = preset[e.target.value]
    if (!p) return
    devices.innerHTML = p
      .slice(1)
      .map(([name, vram]) => card({ name, vram }))
      .join("")
    f.elements.ram.value = p[0]
    f.elements.bandwidth.value = ""
  }
  f.onsubmit = (e) => {
    e.preventDefault()
    let d = new FormData(f)
    let gpus = d
      .getAll("device")
      .map((name, i) => ({ name: name.trim(), vram: +d.getAll("vram")[i] }))
    if (gpus.some((g) => !g.name)) {
      devices.querySelector("input")?.focus()
      return
    }
    hardware = { gpus, ram: +d.get("ram") }
    toAll()
    Object.assign(q, hardware)
    if (d.get("current")) q.current = d.get("current")
    if (d.get("bandwidth") && gpus.length <= 1) q.bandwidth_gbs = +d.get("bandwidth")
    $("modal").close()
    update()
  }
}
function choicesForRecipe() {
  const pairs = data.recipes.map((r) => [r.id, title(r)]).sort((a, b) => a[1].localeCompare(b[1]))
  return `<select name="current">${options([["", "No baseline selected"], ...pairs], q.current || hardware?.current)}</select>`
}
function toAll() {
  for (const k of ["gpus", "ram", "bandwidth_gbs", "current"]) delete q[k]
}
function advanced() {
  const keys = (key) => data.recipes.map((r) => r[key]).filter(Boolean)
  show(
    "Refine results",
    `<form id="advanced-form"><div class="fields">
 <label>Engine${choices("engine", keys("engine"), filter.engine)}</label>
 <label>Method${choices("method", keys("method"), filter.method)}</label>
 <label>Quantization${choices("quant", keys("quant"), filter.quant)}</label>
 <label>Publisher${choices(
   "owner",
   keys("repo").map((n) => n.split("/")[0]),
   filter.owner,
 )}</label>
 <label>Fit${choices("fit", ["fits", "likely", "unknown", "excluded"], filter.fit)}</label>
 <label>Evidence${choices("evidence", ["verified", "estimated", "reported", "submitted", "unverified"], filter.evidence)}</label>
 <label>License${choices("license", keys("license"), filter.license)}</label>
 <label>Maximum queue time · seconds<input type="number" step="any" min="0" max="86400" name="queue" placeholder="No limit" value="${esc(q.max_queue_s)}"></label></div>
 <h4>Required capabilities</h4>
 <div class="inline">${[...new Set(data.recipes.flatMap((r) => r.tags))]
   .sort()
   .map(
     (t) =>
       `<label class="inline"><input type="checkbox" name="tag" value="${esc(t)}" ${q.tags.includes(t) ? "checked" : ""}>${esc(t)}</label>`,
   )
   .join("")}</div>
 <p class="note">Capabilities and queue limits affect the shortlist. Other filters only narrow the table.</p>
 <div class="controls"><button class="primary">Apply filters</button><button id="wipe" type="button" class="box">Clear filters</button></div></form>`,
  )
  $("advanced-form").onsubmit = (e) => {
    e.preventDefault()
    let d = new FormData(e.target)
    filter = {}
    for (const k of ["engine", "method", "quant", "owner", "fit", "evidence", "license"])
      if (d.get(k)) filter[k] = d.get(k)
    q.tags = d.getAll("tag")
    delete q.max_queue_s
    if (d.get("queue") !== "") q.max_queue_s = +d.get("queue")
    $("modal").close()
    update()
  }
  $("wipe").onclick = () => {
    filter = {}
    q.tags = []
    delete q.max_queue_s
    $("modal").close()
    update()
  }
}
function controls() {
  $("all").setAttribute("aria-pressed", !q.gpus)
  $("mine").setAttribute("aria-pressed", !!q.gpus)
  $("hardware").textContent = q.gpus
    ? (q.gpus.map((g) => g.name + " · " + fmt(g.vram, 2) + " GiB").join(" + ") || "CPU") +
      " · " +
      (q.ram ? fmt(q.ram, 2) + " GiB RAM" : "RAM unknown")
    : "Choose hardware"
  $("jobs").innerHTML = Object.entries(jobs)
    .map(([k, t]) => `<button data-task="${k}" aria-pressed="${k === q.task}">${t}</button>`)
    .join("")
  for (const [id, value] of [
    ["context", q.context],
    ["reply", q.reply_tokens],
  ]) {
    const select = $(id)
    if (!Array.from(select.options).some((o) => Number(o.value) === value))
      select.add(new Option(fmt(value), String(value)))
    select.value = value
  }
  $("agents").value = q.agents
  $("rate").value = q.min_tps
  $("rate").disabled = !q.gpus
  $("rate").title = q.gpus ? "Per active stream" : "Choose hardware first"
  const activeFilters = Object.entries(filter).map(([k, v]) => [k, k + " · " + v])
  for (const t of q.tags) activeFilters.push(["tag:" + t, t])
  if (q.max_queue_s != null) activeFilters.push(["queue", "Queue ≤ " + q.max_queue_s + "s"])
  $("filters").innerHTML = activeFilters
    .map(([k, v]) => `<button data-chip="${esc(k)}">${esc(v)} ×</button>`)
    .join("")
  $("advanced").textContent =
    "More filters" + (activeFilters.length ? " (" + activeFilters.length + ")" : "")
}
async function update() {
  active?.abort()
  const controller = new AbortController()
  active = controller
  remember()
  controls()
  error("")
  page = 0
  $("compare").disabled = true
  for (const id of ["decision", "table"]) $(id).inert = true
  expanded.clear()
  for (const id of ["table", "decision"]) $(id).setAttribute("aria-busy", "true")
  const slow = setTimeout(() => {
    $("loading").hidden = false
  }, 220)
  try {
    const response = isStatic
      ? await localRanking(q, controller.signal)
      : await request("recommend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(q),
          signal: controller.signal,
        })
    if (active !== controller) return
    if (response.snapshot !== data.snapshot)
      throw Error("The catalog changed. Reload to use the latest snapshot.")
    answer = response
    rows = new Map(answer.rows.map((r) => [r.id, r]))
    $("version").textContent =
      "Catalog · " +
      data.date +
      "   /   " +
      data.snapshot.slice(0, 8) +
      (answer.stale ? " · Stale snapshot" : "")
    $("method-order").textContent = answer.method
    renderDecision()
    loadStudies()
    table()
    tray()
  } catch (e) {
    if (controller !== active) return
    error(e.message)
    answer = null
    $("decision").innerHTML = ""
    $("studies").hidden = true
    $("table").innerHTML = empty("Could not compare", "Change your filters or reset to retry.")
    $("total").textContent = "No results"
    $("position").textContent = ""
    $("legend").innerHTML = ""
    $("tray").hidden = true
  } finally {
    clearTimeout(slow)
    if (active === controller) $("loading").hidden = true
    if (active === controller)
      for (const id of ["table", "decision"]) {
        $(id).removeAttribute("aria-busy")
        $(id).inert = false
      }
  }
}
function targetStatus(row) {
  if (row.target === "not_requested") return "No target set"
  if (row.target === "met") return "Met"
  if (row.target === "missed") return "Missed"
  if (row.speed_hint === "below") return "At risk"
  return "Unverified"
}
function renderDecision() {
  const a = answer,
    build = recipes.get(a.pick),
    browse = !q.gpus
  const verified = a.rows.filter((r) => r.eligible).length
  const count = a.rows.filter((r) => ["fits", "likely"].includes(r.fit)).length
  const models = new Set(data.recipes.map((r) => r.model)).size
  const over = a.window > Math.max(...data.recipes.map((r) => r.context))
  const label = browse
    ? "Explore the catalog"
    : build
      ? { switch: "Measured upgrade", keep: "Keep your setup", match: "Measured match" }[a.verdict]
      : over
        ? "Window limit"
        : a.shortlist.length
          ? "Trials only"
          : "Requirements"
  const atRisk =
    !a.shortlist.length && a.rows.some((row) => row.fit === "likely" && row.speed_hint === "below")
  const heading = browse
    ? "Find your next model"
    : build?.model ||
      (over
        ? "No room for a reply"
        : a.shortlist.length
          ? "No verified winner"
          : atRisk
            ? "Speed target at risk"
            : "No confirmed match")
  const detail = browse
    ? "Choose a machine to check memory, compare quantizations and see what to test for " +
      jobs[q.task].toLowerCase() +
      "."
    : (build ? variant(build) + ". " : "") + a.reason.replace(/^No verified winner\. /, "")
  const button = build
    ? `<button data-id="${esc(build.id)}">Inspect build ↗</button>`
    : a.suggested_context
      ? `<button data-depth="${a.suggested_context}">Use ${a.suggested_context % 1024 === 0 ? a.suggested_context / 1024 + "K" : fmt(a.suggested_context)} input tokens →</button>`
      : browse
        ? "<button data-setup>Choose hardware →</button>"
        : atRisk
          ? "<button data-speed>Review speed target →</button>"
          : a.shortlist.length > 1
            ? "<button data-trials>Compare trials →</button>"
            : "<button data-setup>Check hardware →</button>"
  const statistic = browse ? models : verified || count
  const caption = browse
    ? "Models / builds"
    : verified
      ? "Verified matches / builds"
      : "Memory candidates / builds"
  const summary = browse
    ? "Board order shows options to test. It cannot establish quality."
    : a.next_test
  const trials = !browse ? a.shortlist.filter((id) => id !== a.pick) : []
  $("decision").innerHTML =
    `<article class="hero">${art}<div><div class="label">${esc(label)} · ${esc(jobs[q.task])}</div><h2>${esc(heading)}</h2><p>${esc(detail)}</p>${button}</div>
    <div class="stat"><div class="number">${statistic}<small> / ${a.rows.length}</small></div><div class="label">${caption}</div></div></article>
    <div class="note"><strong>${fmt(a.window)} tokens per agent</strong> · ${esc(summary)} <button data-nav="guide">How it works</button></div>
    ${q.current ? `<div class="note"><strong>Baseline</strong> · <button data-id="${esc(q.current)}">${esc(title(recipes.get(q.current)))}</button>${a.tuning_candidate ? ` · Same weights <button data-id="${esc(a.tuning_candidate)}">${esc(recipes.get(a.tuning_candidate).engine)}</button>` : ""}</div>` : ""}
    ${trials.length ? `<div class="trials" role="group" aria-label="Builds to test">${trials.map((id) => `<button data-id="${esc(id)}"><strong>${esc(recipes.get(id).model)} ↗</strong><span>${esc(recipes.get(id).quant)} · ${fmt(size(rows.get(id)), 2)} GiB min${hostLabel(rows.get(id)) ? " + " + hostLabel(rows.get(id)) : ""}</span><span>${esc(rows.get(id).trial_reason)}</span>${rows.get(id).quant_test ? `<span>${quantSummary(rows.get(id).quant_test)}</span>` : ""}${rows.get(id).traffic ? `<span class="demand">Traffic at target · ${traffic(rows.get(id))}</span>` : ""}</button>`).join("")}</div>` : ""}`
}
function visibleRows() {
  const words = $("search").value.toLowerCase().trim().split(/\s+/)
  const matches = answer.rows.filter((row) => {
    const r = recipes.get(row.id)
    for (const [k, v] of Object.entries(filter)) {
      const actual =
        k === "owner" ? r.repo.split("/")[0] : k === "evidence" || k === "fit" ? row[k] : r[k]
      if (actual !== v) return false
    }
    return words.every((w) => r.key.includes(w))
  })
  const sort = $("sort").value
  if (sort !== "default")
    matches.sort((a, b) => {
      const r = recipes.get(a.id),
        s = recipes.get(b.id)
      if (sort === "recent") return (s.base_created || "").localeCompare(r.base_created || "")
      if (sort === "model") return r.model.localeCompare(s.model)
      if (sort === "bpw") return r.bpw - s.bpw
      return (size(a) - size(b)) * (sort === "large" ? -1 : 1)
    })
  return matches
}
function extras(r) {
  return Math.max(r.overhead_gib || 0, r.draft_gib || 0) + (r.projector?.bytes || 0) / 2 ** 30
}
function download(r) {
  return fmt(r.size_gib + (r.draft_gib || 0) + (r.projector?.bytes || 0) / 2 ** 30, 2) + " GiB"
}
function weights(row) {
  const r = recipes.get(row.id)
  return (
    r.size_gib -
    (row.placement === "gpu" || row.placement === "offload" ? r.host_weights_gib || 0 : 0)
  )
}
function size(row) {
  return weights(row) + (row.kv_gib || 0) + extras(recipes.get(row.id))
}
function hostLabel(row) {
  const r = recipes.get(row.id)
  if (!r.host_weights_gib || weights(row) === r.size_gib) return ""
  return fmt(r.host_weights_gib, 2) + " GiB mapped"
}
function pin(id) {
  const selected = pins.includes(id)
  return `<button class="pin" data-pin="${esc(id)}" aria-label="Compare ${esc(title(recipes.get(id)))}" aria-pressed="${selected}" title="${selected ? "Remove from comparison" : "Add to comparison"}">${selected ? "✓" : "+"}</button>`
}
function table() {
  if (!answer) return
  const matches = visibleRows()
  const groups = new Map()
  for (const row of matches) {
    const key = full ? row.id : recipes.get(row.id).model
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key).push(row)
  }
  const count = groups.size,
    start = page * limit
  $("total").textContent = full
    ? countLabel(count, "build")
    : countLabel(count, "model") + " · " + countLabel(matches.length, "build")
  $("position").textContent = count
    ? `${start + 1}–${Math.min(start + limit, count)} of ${count} ${full ? "builds" : "models"}`
    : "No results"
  $("prev").disabled = page === 0
  $("next").disabled = start + limit >= count
  $("density").setAttribute("aria-pressed", full)
  if (!count) {
    $("table").innerHTML = empty("No builds match", "Clear a filter or search for a shorter name.")
    $("legend").innerHTML = ""
    return
  }
  const max = Math.max(...matches.map(size))
  const line = (row, members, i) => {
    const r = recipes.get(row.id),
      open = expanded.has(r.model)
    const change =
      members.length > 1 && !i
        ? `<button class="expand" data-expand="${esc(r.model)}" aria-expanded="${open}">${open ? "− Hide alternatives" : "+ " + countLabel(members.length - 1, "alternative")}</button>`
        : ""
    const owner = r.repo.split("/")[0]
    const mem = size(row)
    const width = (n) => ((100 * n) / max).toFixed(3) + "%"
    const breakdown = `${fmt(weights(row), 2)} GiB weights · ${fmt(row.kv_gib, 2)} GiB cache · ${fmt(extras(r), 2)} GiB known extras`
    const status = q.gpus
      ? { fits: "Fits", likely: "Likely", unknown: "Unclear", excluded: "Excluded" }[row.fit]
      : fmt(r.context, 0)
    return `<tr class="${i ? "more" : ""}"><td><button class="name" data-id="${r.id}">${esc(r.model)}</button><span class="minor">${esc(r.quant)} · ${esc(owner)}<span class="mobile-only"> · ${esc(r.method)} · ${esc(r.engine)}</span></span><span class="minor">${esc(r.base_created || "Date unknown")}<span class="compact-tests"> · ${esc(qualityLabel(row))}</span></span>${change}</td>
 <td class="mobile-hide">${esc(r.engine)}<span class="minor">${esc(r.method)}</span></td>
 <td class="barcol" title="${esc(breakdown)}"><div class="track" role="img" aria-label="${esc(breakdown)}"><span class="weights" style="width:${width(weights(row))}"></span><span class="kvbar" style="width:${width(row.kv_gib || 0)}"></span><span class="waitbar" style="width:${width(extras(r))}"></span></div></td>
 <td class="metric" title="${esc(breakdown)}">${fmt(mem, 2)}<small> GiB</small>${hostLabel(row) ? `<span class="minor mapped">+${hostLabel(row)}</span>` : ""}</td>
 <td class="hide"><button class="quality-link" data-id="${r.id}">${esc(qualityLabel(row))}</button>${row.quant_test ? `<span class="minor">${quantSummary(row.quant_test)}</span>` : ""}</td>
 <td><button class="mark ${row.fit}" data-id="${r.id}">${status}</button>${q.gpus && row.target !== "not_requested" && (row.fit !== "excluded" || row.target === "missed") ? `<span class="minor">${targetStatus(row)}</span>` : ""}${!q.gpus && row.fit === "excluded" ? '<span class="minor">Excluded</span>' : ""}</td>
 <td class="hide"><span class="mark">${esc(row.evidence)}</span><span class="minor">${row.quality != null ? fmt(row.quality * 100) + "% solved" : row.run_ids.length ? countLabel(row.run_ids.length, "run") : "No local grade"}</span></td>
 <td><div class="actions">${pin(r.id)}<button class="circle" data-id="${r.id}" aria-label="View ${esc(r.id)}">↗</button></div></td></tr>`
  }
  $("legend").innerHTML =
    `<div>${tag("Weights", "") + tag("KV cache", "cache") + tag("Known extras", "wait")}</div><span>Estimated minimum · excludes unknown buffers · scale to ${fmt(max, 2)} GiB</span>`
  $("table").innerHTML =
    `<table aria-label="Builds for ${esc(jobs[q.task])}"><thead><tr><th>Model / file / Hub date</th><th class="mobile-hide">Engine / method</th><th class="barcol">Memory</th><th class="align-right">Min GiB</th><th class="hide">Task quality</th><th>${q.gpus ? (q.min_tps || q.max_queue_s != null ? "Fit / target" : "Fit") : "Max ctx"}</th><th class="hide">Evidence</th><th class="align-right">Pin</th></tr></thead>
 <tbody>${[...groups.entries()]
   .slice(start, start + limit)
   .map(([name, items]) =>
     (expanded.has(name) ? items : items.slice(0, 1)).map((row, i) => line(row, items, i)).join(""),
   )
   .join("")}</tbody></table>`
}
function tray() {
  $("tray").hidden = !pins.length || !answer
  $("compare").disabled = pins.length < 2
  $("pins").innerHTML = pins
    .map(
      (id) =>
        `<button class="chip" data-pin="${id}" title="Remove ${esc(title(recipes.get(id)))}">${esc(variant(recipes.get(id)) + " · " + recipes.get(id).model)} ×</button>`,
    )
    .join("")
  $("compare").textContent = pins.length === 1 ? "Select one more" : "Compare " + pins.length
}
function togglePin(id) {
  if (pins.includes(id)) pins = pins.filter((k) => k !== id)
  else if (pins.length < 3) pins.push(id)
  else return message("Compare up to three builds. Remove one first.")
  table()
  tray()
}
function allocation(row) {
  return (
    row.per_device
      .map(
        (device) =>
          `${device.name} · ${fmt(device.required_gib, 2)} GiB min${device.headroom_gib != null ? " · " + fmt(device.headroom_gib, 2) + " GiB left at most" : ""}`,
      )
      .join(" / ") || "Placement unknown"
  )
}
function speed(row) {
  if (row.observed_min_tps != null) return fmt(row.observed_min_tps) + " tok/s slowest"
  if (row.tps) return row.tps.map((x) => fmt(x)).join("–") + " tok/s estimated"
  return "No matched speed"
}
function quantSummary(record) {
  return `TB 2.1 ref. · ${fmt(record.score)}% · ${esc(record.effort)}${record.provisional ? " (provisional)" : ""}`
}
function quantLabel(record) {
  if (!record) return "No matching label"
  return `${fmt(record.score)}% · interval ${fmt(record.low)}–${fmt(record.high)}% · ${record.effort} effort${record.provisional ? " (provisional)" : ""}`
}
function quantScope() {
  return `<p class="note">${source(answer.quant_source, "OpenEvals ↗")} · Pi, llama.cpp, 88 graded tasks. Repository and quant label match. Revision, sampling and local speed are unverified. Compare only at matched effort.</p>`
}
function qualityLabel(row) {
  const c = row.model_comparison
  if (row.quality != null && row.eligible) return fmt(row.quality * 100) + "% solved"
  if (!c.peers)
    return c.tests
      ? c.tests === 1
        ? "1 study"
        : c.tests + " studies"
      : row.quant_test
        ? "Quant reference"
        : "No task test"
  return `${c.leads} ahead · ${c.mixed} mixed · ${c.trails} behind`
}
function loadStudies() {
  const tests = answer.model_tests
  $("study-count").textContent =
    `Quality evidence · ${tests.length} studies · ${new Set(tests.flatMap((t) => Object.keys(t.scores))).size} models`
  $("studies").hidden = !tests.length
  const previous = $("study").value
  $("study").innerHTML = options(
    tests.map((t) => [t.benchmark, t.benchmark]),
    previous,
  )
  showStudy()
}
function showStudy() {
  const study = answer?.model_tests[$("study").selectedIndex]
  if (!study) return
  const values = Object.entries(study.scores).sort(
    (a, b) => (a[1] - b[1]) * (study.lower_is_better ? 1 : -1),
  )
  const best = new Map()
  for (const row of answer.rows) {
    const model = recipes.get(row.id).model
    if (!best.has(model)) best.set(model, row)
  }
  $("study-table").innerHTML =
    `<p class="note">${esc(study.scope)} ${source(study.source)} · Model-level results. Local build and speed checks are separate.</p>
 <table><thead><tr><th>Model</th><th>Fit</th><th class="value">Score ${study.lower_is_better ? "↓" : "↑"}</th></tr></thead><tbody>
 ${values
   .map(([name, value]) => {
     const r = best.get(name)
     return `<tr><td><button class="name" data-id="${r.id}">${esc(name)}</button></td><td>${esc(r.fit)}</td><td class="value">${fmt(value, 3)}</td></tr>`
   })
   .join("")}</tbody></table>`
}
function published(models) {
  const tests = answer.model_tests.filter((s) => models.some((m) => Object.hasOwn(s.scores, m)))
  if (!tests.length) return ""
  return `<section class="references"><h4>Published model tests</h4>
 <p class="note">These studies cover different builds of each model. They cannot establish accuracy or speed for the selected files. Compare scores only within the same test.</p>
 ${tests
   .map(
     (
       study,
     ) => `<p><strong>${esc(study.benchmark)} · ${study.lower_is_better ? "lower" : "higher"} is better</strong> · ${source(study.source)}<br>
 ${models
   .filter((m) => Object.hasOwn(study.scores, m))
   .map((m) => esc(m) + " · " + fmt(study.scores[m], 3))
   .join("<br>")}<br>
 <span class="note">${esc(study.scope)}</span></p>`,
   )
   .join("")}</section>`
}
function traffic(row) {
  const t = row.traffic
  if (!t) return "—"
  return fmt(t.gbs, 1) + " GB/s · " + (t.scope === "cache" ? "KV only" : "weights + KV")
}
function trafficDetails(row) {
  const t = row.traffic
  if (!t) return ""
  const limit = t.limit
    ? (t.source ? source(t.source, "Reference peak") + " · " : "User bandwidth · ") +
      fmt(t.limit, 1) +
      " GB/s. "
    : ""
  const basis =
    t.scope === "cache"
      ? "Only full attention cache reads are included. Weights and other costs are extra."
      : "Includes the weight file and occupied cache."
  return `<h4>Traffic at ${fmt(q.min_tps, 3)} tok/s per agent</h4>
 <p>One read per token would use ${fmt(t.gbs, 1)} GB/s across ${countLabel(q.agents, "agent")}. ${basis}</p>
 <p class="note">${limit}Actual cache reuse and kernel behavior vary. This check can flag a risk. It cannot prove a speed.</p>`
}
function compare(ids = pins) {
  if (!answer || $("table").hasAttribute("aria-busy") || ids.length < 2) return
  const columns = ids.map((k) => [recipes.get(k), rows.get(k)])
  const fields = [
    ["Model", (r) => r.model],
    ["Base on Hub", (r) => r.base_created],
    ["Model comparisons", (r, x) => qualityLabel(x)],
    ...(columns.some(([, x]) => x.quant_test)
      ? [["TB 2.1 quant reference", (r, x) => quantLabel(x.quant_test)]]
      : []),
    ["Quant", (r) => r.quant],
    ["Publisher", (r) => r.repo.split("/")[0]],
    ["Method", (r) => r.method],
    ["Engine", (r) => r.engine + " · " + r.backend],
    ["Bits / weight", (r) => fmt(r.bpw, 2)],
    ["Weights", (r) => fmt(r.size_gib, 2) + " GiB"],
    ["KV cache", (r, x) => (x.kv_gib == null ? "Unknown" : fmt(x.kv_gib, 2) + " GiB")],
    ["Memory min", (r, x) => fmt(size(x), 2) + " GiB"],
    ...(columns.some(([, x]) => hostLabel(x))
      ? [["Host mapping", (r, x) => hostLabel(x) || "—"]]
      : []),
    ...(columns.some(([r]) => kl(r.id) != null)
      ? [["Reported mean KL ↓", (r) => fmt(kl(r.id), 6)]]
      : []),
    ["File total", (r) => download(r)],
    ["Fit", (r, x) => x.fit],
    ["Placement", (r, x) => x.placement],
    ["Allocation", (r, x) => allocation(x)],
    ["Task speed", (r, x) => speed(x)],
    ["Target", (r, x) => targetStatus(x)],
    ...(columns.some(([, x]) => traffic(x) !== "—")
      ? [["Traffic at target", (r, x) => traffic(x)]]
      : []),
    ["Trial rationale", (r, x) => x.trial_reason || "—"],
    ["Accuracy", (r, x) => (x.quality != null ? fmt(x.quality * 100) + "%" : "Ungraded")],
    ["Evidence", (r, x) => x.evidence],
    ...Object.entries({
      tasks_per_hour: "Correct / hour",
      queue_s: "Max queue (s)",
      first_s: "First visible (s)",
    })
      .filter(([k]) => columns.some(([, x]) => x[k] != null))
      .map(([k, label]) => [label, (r, x) => fmt(x[k], 2)]),
    ["Reason", (r, x) => x.reasons.join(" ")],
  ]
  show(
    "Compare builds",
    `<p class="note">${jobs[q.task]} · ${fmt(q.context)} input + ${fmt(q.reply_tokens)} reply per agent · ${q.agents} active · ${q.min_tps} tok/s floor</p>
 <div class="scroll"><table class="compare"><tbody>${fields.map(([k, fn]) => `<tr><th scope="row">${k}</th>${columns.map(([r, x]) => `<td>${esc(fn(r, x))}</td>`).join("")}</tr>`).join("")}
 <tr><th>Inspect</th>${ids.map((id) => `<td><button class="subtle" data-id="${id}">Build details ↗</button></td>`).join("")}</tr></tbody></table></div>
 ${columns.some(([, x]) => traffic(x) !== "—") ? '<p class="note">Traffic assumes one read per token. KV-only figures omit weights and other costs. This is a scenario, not measured performance.</p>' : ""}
 ${columns.some(([, x]) => x.quant_test) ? quantScope() : ""}
 ${published([...new Set(columns.map(([r]) => r.model))])}
 ${columns.some(([r]) => kl(r.id) != null) ? '<p class="note">Reported mean KL compares Qwen3.8 27B token probabilities with BF16 at 512 tokens. Lower is closer. No task grade or hash verification.</p>' : ""}`,
  )
}
function depthStudy(r) {
  if (!r.kv_bytes_per_token) return ""
  const points = [...new Set([8192, 32768, 131072, 200000, q.context])]
    .filter((n) => n + q.reply_tokens <= r.context)
    .sort((a, b) => a - b)
  if (points.length < 2) return ""
  const fixed = weights(rows.get(r.id)) + extras(r)
  const kv = (n) => (r.kv_bytes_per_token * (n + q.reply_tokens) * q.agents) / 2 ** 30
  const ceiling = fixed + kv(points.at(-1))
  return `<details><summary>Memory at different depths</summary>
 <p class="note">Memory estimate excluding separate disk mappings · ${countLabel(q.agents, "agent")}. ${fmt(q.reply_tokens)} tokens reserved per reply. Fixed files and known buffers in green. Cache in gold. Actual allocation may be higher.</p>
 <table><thead><tr><th>Input each</th><th>Minimum total</th><th>GiB</th></tr></thead><tbody>${points.map((n) => `<tr><td><button class="subtle" data-depth="${n}">${fmt(n)}${q.context === n ? " ✓" : ""}</button></td><td class="timing barcol"><div class="track"><span class="weights" style="width:${(fixed * 100) / ceiling}%"></span><span class="kvbar" style="width:${(kv(n) * 100) / ceiling}%"></span></div></td><td>${fmt(fixed + kv(n), 2)}</td></tr>`).join("")}</tbody></table>
 <p class="note">Choose a depth to recalculate the board.</p></details>`
}
function showRecipe(id) {
  if (!answer || $("table").hasAttribute("aria-busy")) return
  const r = recipes.get(id),
    row = rows?.get(id)
  if (!r || !row) return
  const runs = data.runs.filter((run) => run.recipe_id === id)
  const alt = data.recipes.filter((x) => x.id !== id && r.model === x.model)
  const b = row.bandwidth_scenario
  const cpuProjector = r.projector
    ? '<p class="note">The minimum includes the CPU projector file. Inspect system RAM separately.</p>'
    : ""
  show(
    r.model,
    `<p>${esc(variant(r))} · ${esc(r.backend)}</p>
 <div class="controls">${pin(id)}<button class="box" data-baseline="${r.id}">${q.current === id ? "Clear baseline" : "Set as baseline"}</button>${source(r.source, "Repository ↗")}</div>
 <p class="note">${r.base_repo ? source("https://huggingface.co/" + r.base_repo, "Base model ↗") + " · Hub repository created " + esc(r.base_created) : ""}</p>
 <h4>${esc(row.fit)} · ${esc(row.evidence)}</h4>
 ${row.trial_reason ? `<p class="compact">${esc(row.trial_reason)}</p>` : ""}
 ${row.model_comparison.ahead_of.length ? `<p class="note">Higher model scores against ${esc(row.model_comparison.ahead_of.join(", "))} in shared tests. See the study settings below.</p>` : ""}
 <ul class="compact">${row.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
 ${metrics([
   ["File total", download(r)],
   ["Placement", row.placement],
   ["Model comparisons", qualityLabel(row)],
   ["Weight files", fmt(r.size_gib, 2) + " GiB"],
   ...(hostLabel(row) ? [["Host mapping", hostLabel(row)]] : []),
   ["Effective bits / weight", fmt(r.bpw, 3)],
   [
     "KV at " + fmt(answer.window) + " × " + q.agents,
     row.kv_gib != null ? fmt(row.kv_gib, 2) + " GiB" : "Unknown",
   ],
   ["Max context", fmt(r.context)],
   ["Cache precision", r.kv],
   ["Minimum total", fmt(size(row), 2) + " GiB"],
   ["Generation", speed(row)],
   ["Performance target", targetStatus(row)],
   ["Verified machines", row.machines],
   ["License", r.license],
   ["Build", r.build || "Unpinned runtime"],
   ...Object.entries({
     tasks_per_hour: "Correct / hour",
     queue_s: "Max queue (s)",
     first_s: "First visible (s)",
   })
     .filter(([k]) => row[k] != null)
     .map(([k, label]) => [label, fmt(row[k], 2)]),
 ])}
 <p class="compact">${esc(allocation(row))}</p>
 <p class="note">${esc(r.notes)}</p>
 ${row.estimate ? `<p>Estimated using ${row.estimate.controls} controls on ${esc(row.estimate.source)}. Median held-out error · ${fmt(row.estimate.median_error * 100)}%. <span class="file">${esc(row.estimate.run_ids.join(", "))}</span></p>` : ""}
 ${row.eligible ? `<p class="file">Matched runs · ${esc(row.run_ids.join(", "))}</p>` : ""}
 ${cpuProjector}${depthStudy(r)}
 ${b?.tok_s != null ? `<h4>Memory traffic scenario</h4><p class="compact">${fmt(b.read_gib, 2)} GiB per token${b.tok_s != null ? " · " + fmt(b.tok_s) + " tok/s at " + fmt(b.gbs) + " GB/s" : ""}${b.min_gbs ? " · " + fmt(b.min_gbs) + " GB/s for your speed floor" : ""}. ${esc(b.note)}</p>` : ""}
 ${trafficDetails(row)}
 ${row.quant_test ? `<h4>Terminal-Bench 2.1 · quant reference</h4><p>${esc(quantLabel(row.quant_test))}</p>${quantScope()}` : ""}
 ${published([r.model])}
 <h4>Exact files</h4>
 <p class="file">${esc(r.repo)} @ ${esc(r.revision)}</p>
 ${r.files.map((file, i) => `<details><summary class="file">${esc(file)}</summary><span class="file">SHA-256 · ${esc(r.sha256?.[i] || "Not available")}</span></details>`).join("")}
 ${["draft", "projector"]
   .filter((k) => r[k])
   .map(
     (k) =>
       `<p class="file">${k} · ${esc(r[k].repo)} @ ${esc(r[k].revision)} / ${esc(r[k].file)} · SHA-256 ${esc(r[k].sha256)}</p>`,
   )
   .join("")}
 <h4>Preview in lct</h4>
 <code>lct board install ${esc(r.id)} --snapshot ${esc(data.snapshot)}${r.engine === "llama.cpp" && row.fit !== "excluded" && answer.window <= r.context ? " --save trial --context " + answer.window + " --agents " + q.agents : ""}</code>
 <p class="note">Use the same bundled catalog. Review the file list when prompted. ${r.engine === "llama.cpp" ? "A saved profile uses the local llama.cpp runtime." : "This downloads files only. Set up " + esc(r.engine) + " separately."}</p>
 <p class="note">Confirm the model license and engine requirements before downloading.</p>
 <h4>Evidence · ${runs.length} records</h4>
 ${runs.length ? runs.map(runDetail).join("") : '<p class="note">No run for this exact build in the catalog.</p>'}
 ${alt.length ? `<h4>Other builds of this model</h4><div class="controls">${alt.map((x) => `<button class="box" data-id="${x.id}">${esc(variant(x))}</button>`).join("")}</div>` : ""}`,
  )
}
function runDetail(r) {
  let recipe = recipes.get(r.recipe_id)
  let label = recipe ? title(recipe) : [r.model, r.engine].filter(Boolean).join(" · ")
  const info = [
    ["Context", fmt(r.context)],
    ["Temperature", r.temperature],
    ["Sampler", r.sampler],
    ["Queue (s)", r.queue_s],
    ["First visible (s)", r.first_s],
    ["Placement", r.placement],
    ["Agents", r.agents],
    ["Cached", r.cached],
    ["Generated", r.generated],
    ["Limit applied", r.capped == null ? "Unknown" : r.capped ? "Yes" : "No"],
    ["Elapsed (s)", r.wall_s],
    ["First token (s)", r.ttft_s],
    ["Generation (tok/s)", r.tps],
    ["Prompt (tok/s)", r.prefill_tps],
    ["Reported mean KL", r.mean_kl],
    ["Checks", r.total ? fmt(r.passed) + " / " + r.total : null],
  ].filter(([, v]) => v != null)
  return `<details><summary>${esc(label)}<span class="minor">${esc([r.evidence, r.task, r.hardware, r.date, r.context != null ? fmt(r.context) + " tokens" : "Depth unknown"].join(" · "))}</span></summary>
 <p>${esc(r.notes)}</p>${metrics(info)}${source(r.source, "Test source ↗")} · <span class="file">${esc(r.id)}</span></details>`
}
function archive() {
  const search = $("run-search").value.toLowerCase()
  const runs = data.runs.filter((r) =>
    JSON.stringify([r, recipes.get(r.recipe_id)?.key])
      .toLowerCase()
      .includes(search),
  )
  $("archive").innerHTML =
    runs.map(runDetail).join("") ||
    empty("No matching measurements", "Try a different model or hardware name.")
}
function experiment() {
  const trials = data.runs
    .filter(
      (r) =>
        r.id.startsWith("muse-") &&
        r.id.endsWith("-" + axis + "-" + work) &&
        r.generated === 512 &&
        r.ttft_s != null &&
        r.wall_s >= r.ttft_s,
    )
    .sort((a, b) => a.wall_s - b.wall_s)
  const fidelity = data.runs
    .filter((r) => r.id.startsWith("kl-") && r.mean_kl != null && recipes.has(r.recipe_id))
    .sort((a, b) => a.mean_kl - b.mean_kl)
  if (!trials.length) {
    $("experiment").hidden = true
    return
  }
  const max = trials.at(-1).wall_s
  $("experiment").innerHTML =
    `<div class="line"><h3>Glimmer · one stream</h3><div class="controls"><select aria-label="Prompt" id="sample">${options(
      [
        ["code-cached", "Code follow-up"],
        ["prose", "New prose prompt"],
      ],
      work,
    )}</select><div class="toggle">${["32k", "200k"].map((x) => `<button data-axis="${x}" aria-pressed="${axis === x}">${x.toUpperCase()}</button>`).join("")}</div></div></div>
 <p class="note">Each engine stopped after 512 reasoning tokens without a visible answer. These are single timing samples. Device counts, cache reuse and precision differ.</p>
 <div class="inline legend">${tag("Time to first token", "wait") + tag("Rest of stream", "")}</div>
 <table><thead><tr><th>Engine</th><th class="barcol timing">Elapsed</th><th class="align-right mobile-hide">First token</th><th class="align-right">Total</th></tr></thead><tbody>
 ${trials
   .map(
     (
       r,
     ) => `<tr><td><button class="name" data-id="${r.recipe_id}">${esc(recipes.get(r.recipe_id).engine)}</button><span class="minor">${esc(r.hardware)}</span></td>
 <td class="barcol timing"><div class="track" role="img" aria-label="First token ${r.ttft_s} s of ${r.wall_s} s"><span class="waitbar" style="width:${(100 * r.ttft_s) / max}%"></span><span class="weights" style="width:${(100 * (r.wall_s - r.ttft_s)) / max}%"></span></div></td><td class="value mobile-hide">${fmt(r.ttft_s, 3)} s</td><td class="metric">${fmt(r.wall_s, 2)} s</td></tr>`,
   )
   .join("")}</tbody></table>
 <p class="note">Actual prompt length · ${fmt(trials[0].context)} tokens. Temperature 1 requested. Inspect an engine for its complete records.</p>
 ${
   fidelity.length
     ? `<details><summary>Qwen3.8 27B · How close are the quants to BF16?</summary><p>Reported mean KL divergence on three text sets. Lower means closer token probabilities. The test used 512 tokens, and does not measure task success. The publisher did not verify file hashes.</p><table><thead><tr><th>File / publisher</th><th class="align-right">GiB</th><th class="align-right">Mean KL</th></tr></thead><tbody>${fidelity
         .map((run) => {
           const r = recipes.get(run.recipe_id)
           return `<tr><td><button class="name" data-id="${r.id}">${esc(r.quant)}</button><span class="minor">${esc(r.repo.split("/")[0] + " · " + r.method)}</span></td><td class="value">${fmt(r.size_gib, 2)}</td><td class="value">${fmt(run.mean_kl, 6)}</td></tr>`
         })
         .join(
           "",
         )}</tbody></table>${source(fidelity[0].source, "Publisher methodology ↗")}</details>`
     : ""
 }`
  $("sample").onchange = (e) => {
    work = e.target.value
    experiment()
  }
}
function related(r) {
  const words = [r.fields.model, r.fields.quant, r.fields.engine].filter(Boolean)
  for (const word of words) {
    if (data.recipes.some((item) => recipes.get(item.id).key.includes(word.toLowerCase())))
      return ` · <button data-related="${esc(word)}" class="subtle">Find ${esc(word)} builds</button>`
  }
  return ""
}
let feedRequest,
  reportOffset = 0
let discovery
function showReleases() {
  const search = $("release-search").value.toLowerCase()
  const groups = new Map()
  for (const r of [...recipes.values()].sort((a, b) =>
    (b.base_created || "").localeCompare(a.base_created || ""),
  )) {
    if (!r.key.includes(search)) continue
    if (!groups.has(r.model)) groups.set(r.model, [])
    groups.get(r.model).push(r)
  }
  $("reviewed").innerHTML = groups.size
    ? `<table><thead><tr><th>Model</th><th>Hub date</th><th>Builds</th></tr></thead><tbody>
 ${[...groups].map(([name, records]) => `<tr><td><button class="name" data-builds="${esc(name)}">${esc(name)}</button></td><td>${esc(records[0].base_created)}</td><td>${records.length}</td></tr>`).join("")}</tbody></table>`
    : empty("No matching models", "Search the catalog by model or publisher.")
  if (!discovery) return
  const items = discovery.items.filter((r) => r.repo.toLowerCase().includes(search))
  $("last-check").textContent = discovery.checked_at
    ? "Hub checked " +
      new Date(discovery.checked_at).toLocaleString() +
      " · " +
      items.length +
      " repositories · " +
      discovery.errors.length +
      " errors. Discovery only. Files and compatibility require review."
    : "No Hub check yet. Run lct board refresh."
  $("incoming-list").innerHTML = items
    .map(
      (
        r,
      ) => `<details><summary>${esc(r.repo)} <span class="minor">${r.kind === "new" ? "Outside catalog" : "Weights changed"} · ${esc(r.updated_at?.slice(0, 10))}</span></summary>${source(r.source, "Inspect Hub revision ↗")}
 ${r.files.map((file, i) => `<p class="file">${esc(file)} · ${fmt(r.sizes[i] / 2 ** 30, 2)} GiB</p>`).join("")}
 ${r.removed.map((file) => `<p class="file">Removed · ${esc(file)}</p>`).join("")}</details>`,
    )
    .join("")
}
async function releases() {
  showReleases()
  if (isStatic) return
  $("incoming").hidden = false
  try {
    discovery = await request("releases", { cache: "no-store" })
    showReleases()
  } catch (e) {
    $("last-check").textContent = "Could not check for updates. " + e.message
  }
}
function showFeed(total) {
  const term = $("post-search").value || $("report-status").value
  const reports = feed
  $("report-pages").hidden = total <= 100
  $("report-prev").disabled = !reportOffset
  $("report-next").disabled = reportOffset + reports.length >= total
  const range = reports.length
    ? reportOffset + 1 + "–" + (reportOffset + reports.length) + " of " + total
    : "0 matches"
  $("poll").textContent = feedStatus?.last_poll
    ? "Last poll · " +
      new Date(feedStatus.last_poll * 1000).toLocaleString() +
      " · " +
      range +
      " · " +
      feedStatus.pending +
      " pending"
    : "Waiting for first poll"
  $("reports").innerHTML =
    reports
      .map(
        (
          r,
        ) => `<article><div class="label">r/${esc(r.subreddit)} · ${esc(r.status)} · ${esc(new Date(r.updated * 1000).toLocaleDateString())}</div><h3>${esc(r.title)}</h3><p>${esc(r.text)}</p>
 <div class="inline">${Object.entries(r.fields)
   .map(([k, v]) => `<span class="chip">${esc(k.replaceAll("_", " "))} · ${esc(v)}</span>`)
   .join("")}</div>
 ${Object.keys(r.hints || {}).length ? `<p class="note">Nearby mentions (unconfirmed) · ${esc(Object.values(r.hints).join(" · "))}</p>` : ""}
 <p class="note">${esc(r.reasons.join(" "))}</p>${source(r.url, "Original thread ↗")}${related(r)}</article>`,
      )
      .join("") ||
    empty(
      term ? "No matches" : "No fresh reports",
      term
        ? "Try a different search."
        : feedStatus?.last_poll
          ? "Reports are checked for edits and expire without a fresh read."
          : "This server has no active feed yet. Verified rankings do not depend on the collector.",
    )
}
async function community() {
  feedRequest?.abort()
  const controller = new AbortController()
  feedRequest = controller
  $("refresh").disabled = true
  try {
    const params = new URLSearchParams({
      offset: reportOffset,
      search: $("post-search").value,
      status: $("report-status").value,
    })
    const result = await request("community?" + params, {
      cache: "no-store",
      signal: controller.signal,
    })
    if (feedRequest !== controller) return
    if (reportOffset > 0 && reportOffset >= result.total) {
      reportOffset = 0
      return community()
    }
    feed = result.items
    feedStatus = result.status
    showFeed(result.total)
  } catch (e) {
    if (feedRequest !== controller) return
    $("report-pages").hidden = true
    feed = []
    feedStatus = null
    $("reports").innerHTML = empty("Unable to load reports", e.message)
    $("poll").textContent = ""
  } finally {
    if (feedRequest === controller) $("refresh").disabled = false
  }
}
function share() {
  const link = new URL(location.pathname, location.origin)
  link.hash = encodeURIComponent(
    JSON.stringify({
      screen,
      q,
      filter,
      full,
      pins,
      runSearch: $("run-search").value,
      search: $("search").value,
      sort: $("sort").value,
      axis,
      work,
    }),
  )
  const fallback = () => {
    show(
      "Share this view",
      '<p class="note">Includes selected hardware and filters.</p><input class="field" id="url" readonly aria-label="Share URL">',
    )
    $("url").value = link.href
    $("url").select()
  }
  if (!navigator.clipboard) return fallback()
  navigator.clipboard.writeText(link.href).then(() => message("View link copied"), fallback)
}
function restore() {
  if (!location.hash || location.hash === "#main") return
  const s = JSON.parse(decodeURIComponent(location.hash.slice(1)))
  if (typeof s.q !== "object" || !s.q || Array.isArray(s.q)) throw Error()
  if (!Number.isSafeInteger(s.q.context) || s.q.context <= 0) throw Error()
  if (s.q.reply_tokens === undefined) s.q.reply_tokens = defaults().reply_tokens
  if (!Number.isSafeInteger(s.q.reply_tokens) || s.q.reply_tokens <= 0) throw Error()
  if (
    !Object.hasOwn(jobs, s.q.task) ||
    !Array.isArray(s.q.tags) ||
    !s.q.tags.every((v) => typeof v === "string")
  )
    throw Error()
  if (s.q.gpus && !Array.isArray(s.q.gpus)) throw Error()
  if (s.q.gpus?.some((v) => !v || typeof v.name !== "string" || !Number.isFinite(v.vram)))
    throw Error()
  if (
    !s.filter ||
    typeof s.filter !== "object" ||
    Array.isArray(s.filter) ||
    !Object.values(s.filter).every((v) => typeof v === "string")
  )
    throw Error()
  if (
    !Number.isInteger(s.q.agents) ||
    s.q.agents < 1 ||
    !Number.isFinite(s.q.min_tps) ||
    s.q.min_tps < 0
  )
    throw Error()
  if (s.q.current && !recipes.has(s.q.current)) throw Error()
  pins = [...new Set(s.pins.filter((id) => recipes.has(id)))].slice(0, 3)
  filter = s.filter
  full = !!s.full
  q = s.q
  remember()
  $("run-search").value = String(s.runSearch || "").slice(0, 128)
  $("search").value = String(s.search || "").slice(0, 128)
  $("sort").value = s.sort
  if (s.axis === "32k") axis = s.axis
  if (s.work === "prose") work = s.work
  if (["boards", "guide", "runs", "community", "releases"].includes(s.screen)) screen = s.screen
}
function reset() {
  q = defaults()
  filter = {}
  expanded.clear()
  pins = []
  full = false
  $("sort").value = "default"
  $("search").value = ""
  history.replaceState(null, "", location.pathname)
  update()
}
function bind() {
  window.addEventListener("hashchange", () => {
    if (!location.hash || location.hash === "#main") return
    try {
      restore()
      $("modal").close()
      navigate(screen)
      update()
    } catch {
      message("This view link is invalid.")
    }
  })
  document.addEventListener("click", (e) => {
    const b = e.target.closest("button")
    if (!b) return
    const d = b.dataset
    if (d.nav) navigate(d.nav)
    if (d.builds) {
      $("search").value = d.builds
      filter = {}
      full = true
      page = 0
      expanded.clear()
      navigate("boards")
      controls()
      table()
      $("total").scrollIntoView()
    }
    if (d.related) {
      $("search").value = d.related
      filter = {}
      navigate("boards")
      update()
    }
    if (d.task) {
      q.task = d.task
      update()
      $("jobs").querySelector("[aria-pressed=true]").focus({ preventScroll: true })
    }
    if (d.id) showRecipe(d.id)
    if (d.pin && !$("table").hasAttribute("aria-busy")) {
      if ($("modal").open) $("modal").close()
      togglePin(d.pin)
    }
    if (Object.hasOwn(d, "speed")) {
      $("rate").focus()
      $("rate").select()
    }
    if (Object.hasOwn(d, "trials")) compare(answer.shortlist)
    if (d.depth) {
      q.context = Number(d.depth)
      $("modal").close()
      navigate("boards")
      update()
    }
    if (d.axis) {
      axis = d.axis
      experiment()
    }
    if (d.expand) {
      if (expanded.has(d.expand)) expanded.delete(d.expand)
      else expanded.add(d.expand)
      table()
      Array.from(document.querySelectorAll("[data-expand]"))
        .find((x) => x.dataset.expand === d.expand)
        ?.focus({ preventScroll: true })
    }
    if (d.chip) {
      if (d.chip.startsWith("tag:")) q.tags = q.tags.filter((t) => t !== d.chip.slice(4))
      else if (d.chip === "queue") delete q.max_queue_s
      else delete filter[d.chip]
      update()
    }
    if (Object.hasOwn(d, "setup")) setup()
    if (d.baseline) {
      if (!q.gpus) {
        setup()
        $("setup-form").elements.current.value = d.baseline
        return
      }
      if (q.current === d.baseline) delete q.current
      else q.current = d.baseline
      $("modal").close()
      navigate("boards")
      update()
    }
  })
  $("close").onclick = () => $("modal").close()
  $("all").onclick = () => {
    toAll()
    update()
  }
  $("mine").onclick = () => {
    if (hardware && !q.gpus) {
      Object.assign(q, hardware)
      update()
    } else setup()
  }
  $("hardware").onclick = setup
  $("advanced").onclick = advanced
  for (const [id, key] of [
    ["context", "context"],
    ["reply", "reply_tokens"],
    ["agents", "agents"],
    ["rate", "min_tps"],
  ])
    $(id).onchange = (e) => {
      if (!e.target.value || !e.target.checkValidity()) {
        e.target.value = q[key]
        return
      }
      q[key] = Number(e.target.value)
      update()
    }
  $("search").oninput = $("sort").onchange = () => {
    page = 0
    expanded.clear()
    table()
  }
  $("prev").onclick = () => turn(-1)
  $("next").onclick = () => turn(1)
  function turn(dir) {
    page += dir
    table()
    $("total").scrollIntoView({ block: "start" })
  }
  $("density").onclick = () => {
    full = !full
    expanded.clear()
    page = 0
    table()
  }
  $("clear").onclick = () => {
    pins = []
    tray()
    table()
  }
  $("compare").onclick = () => compare()
  $("reset").onclick = reset
  $("share").onclick = share
  $("theme").onclick = () => {
    document.documentElement.classList.toggle("dark")
  }
  $("study").onchange = showStudy
  $("release-search").oninput = showReleases
  $("check-release").onclick = releases
  $("run-search").oninput = archive
  let timer
  $("post-search").oninput = $("report-status").onchange = () => {
    reportOffset = 0
    clearTimeout(timer)
    feedRequest?.abort()
    timer = setTimeout(community, 180)
  }
  for (const [button, step] of [
    ["report-prev", -100],
    ["report-next", 100],
  ]) {
    $(button).onclick = () => {
      reportOffset += step
      $("poll").scrollIntoView()
      community()
    }
  }
  $("refresh").onclick = community
  setInterval(() => {
    if (screen === "community" && !document.hidden) community()
  }, 60000)
  document.addEventListener("visibilitychange", () => {
    if (screen === "community" && !document.hidden) community()
  })
  document.addEventListener("keydown", (e) => {
    if (
      e.key === "/" &&
      !$("modal").open &&
      screen === "boards" &&
      !e.ctrlKey &&
      !e.metaKey &&
      e.target.tagName !== "INPUT"
    ) {
      e.preventDefault()
      $("search").focus()
    }
  })
}
async function start() {
  try {
    if (isStatic) {
      $("privacy").textContent =
        "This edition downloads a Python runtime from jsDelivr for custom comparisons. It calculates your setup in this browser."
      ;[data, initial] = await Promise.all([request("catalog"), request("defaults")])
    } else data = await request("catalog", { cache: "no-cache" })
    recipes = new Map(
      data.recipes.map((r) => [
        r.id,
        {
          ...r,
          key: [
            r.id,
            r.repo,
            r.method,
            r.model,
            r.quant,
            r.engine,
            r.backend,
            ...r.tags,
            ...r.files,
            ...(r.sha256 || []),
            r.draft?.file,
            r.projector?.file,
          ]
            .join(" ")
            .toLowerCase(),
        },
      ]),
    )
    if (matchMedia("(prefers-color-scheme: dark)").matches)
      document.documentElement.classList.add("dark")
    try {
      restore()
    } catch {
      message("This link is invalid. Showing the catalog.")
    }
    bind()
    await update()
    navigate(screen)
  } catch (e) {
    error(e.message)
    $("decision").innerHTML = empty(
      "Catalog unavailable",
      "Reload to retry or use lct board offline.",
    )
  }
}
start()

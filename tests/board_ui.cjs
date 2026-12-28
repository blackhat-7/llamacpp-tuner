const assert = require("node:assert/strict"),
  { JSDOM, VirtualConsole } = require("jsdom")
// Load only our local, disposable test server. jsdom evaluates the site scripts.
const port = Number(process.argv[2] || 7878)
const url = "http://127.0.0.1:" + port + "/"
const delay = () => new Promise((resolve) => setTimeout(resolve, 15))
const failures = []
const virtualConsole = new VirtualConsole()
virtualConsole.on("jsdomError", (e) => failures.push(e))
let clipboard = ""
async function check() {
  const dom = await JSDOM.fromURL(url, {
    resources: "usable",
    runScripts: "dangerously",
    virtualConsole,
    beforeParse(w) {
      w.AbortController = AbortController
      w.fetch = (path, opt) => fetch(new URL(path, url), opt)
      w.matchMedia = () => ({ matches: false })
      w.scrollTo = () => {}
      w.Element.prototype.scrollIntoView = () => {}
      w.HTMLDialogElement.prototype.showModal = function () {
        this.open = true
      }
      w.HTMLDialogElement.prototype.close = function () {
        this.open = false
      }
      w.navigator.clipboard = { writeText: async (link) => (clipboard = link) }
    },
  })
  try {
    const w = dom.window,
      d = w.document,
      $ = (x) => d.querySelector(x),
      many = (x) => [...d.querySelectorAll(x)]
    const wait = async (fn) => {
      for (let i = 0; i < 200; i++) {
        if (fn()) return
        await delay()
      }
      throw new Error("timeout " + failures + " " + $("#notice").textContent)
    }
    const click = (x) => {
        assert.ok($(x), x)
        $(x).click()
      },
      change = (x, v, type = "change") => {
        let el = $(x)
        el.value = v
        el.dispatchEvent(new w.Event(type, { bubbles: true }))
      }
    const done = async () => wait(() => $("#table:not([aria-busy=true])") && $("#table tbody"))
    await done()
    assert.equal(many("#table tbody tr").length, 12)
    click("[data-expand]")
    assert.ok(many("tbody tr").length > 12)
    click("[data-expand]")
    click("#next")
    assert.match($("#position").textContent, /13–/)
    click("#prev")
    for (const device of ["RTX 5090", "RX 7900 XTX", "Apple M4 Pro", "CPU only"]) {
      click("#hardware")
      change("[name=preset]", device)
      click("#setup-form .primary")
      await done()
      change("#context", 262144)
      change("#rate", 60)
      await done()
      assert.match($("#decision h2").textContent, /No room/)
      assert.match($("#decision").textContent, /266,240/)
      assert.equal(many(".trials button").length, 0)
      click("#decision [data-depth]")
      await done()
      assert.equal($("#context").value, "258048")
      assert.equal($("#rate").value, "60")
      assert.match($("#decision h2").textContent, /No verified winner/)
      assert.match($("#decision").textContent, /60 tok/)
      assert.match($("#table").textContent, /Unverified/)
      if (device === "RTX 5090") {
        click("[data-trials]")
        assert.match($("#detail").textContent, /Published model tests/)
        assert.match($("#detail").textContent, /SWE-bench/)
        click("#close")
      }
      click(".trials button")
      assert.match($("#detail").textContent, /--context 262144/)
      click("#close")
      change("#reply", 8192)
      await done()
      assert.match($("#decision").textContent, /No room/)
      change("#reply", 4096)
      change("#rate", 1000)
      await done()
      assert.match($("#decision").textContent, /1000 tok/)
      if (device !== "CPU only") {
        assert.match($("#decision h2").textContent, /Speed target at risk/)
        assert.equal(many(".trials button").length, 0)
        assert.match($("#table").textContent, /At risk/)
      }
      change("#rate", 59.5)
      await done()
      assert.match($("#decision").textContent, /59.5 tok/)
      click("#reset")
      await done()
    }
    click("#hardware")
    change("[name=preset]", "RX 7900 XTX + RTX 4070")
    assert.equal(many(".card").length, 2)
    click("#setup-form .primary")
    await done()
    change("#context", 200000)
    change("#agents", 2)
    change("#rate", 60)
    await done()
    assert.ok($("#hardware").textContent.includes("4070"))
    assert.match($("#decision").textContent, /No verified winner/i)
    click("[data-task=documents]")
    await done()
    click("[data-task=coding]")
    await done()
    change("#search", "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf", "input")
    assert.match($("#total").textContent, /2 builds/)
    change("#search", "xylolabs iq3_s", "input")
    click("#density")
    assert.ok(many("tbody tr").length >= 2)
    click("#table .pin")
    click("#table tr:nth-child(2) .pin")
    assert.equal(new Set(many("#pins button").map((b) => b.textContent)).size, 2)
    change("#context", 32768)
    assert.ok($("#compare").disabled)
    await done()
    click("#compare")
    assert.match($("#detail").textContent, /Reported mean KL/)
    assert.match($("#detail").textContent, /32,768/)
    assert.ok($("#modal").open)
    assert.match($("#detail").textContent, /GSQ-RCO/)
    click("#close")
    click("#table .name")
    assert.match($("#detail").textContent, /SHA-256/)
    assert.match($("#detail").textContent, /--snapshot/)
    click("[data-baseline]")
    await done()
    assert.match($("#decision").textContent, /Baseline/)
    click("#all")
    await done()
    click("#mine")
    await done()
    assert.match($("#decision").textContent, /Baseline/)
    click("#advanced")
    change("select[name=method]", "GSQ-RCO")
    click("#advanced-form .primary")
    await done()
    click("[data-chip=method]")
    await done()
    click("#share")
    await delay()
    assert.equal(JSON.parse(decodeURIComponent(clipboard.split("#")[1])).q.agents, 2)
    click("#reset")
    await done()
    click("[data-nav=runs]")
    assert.match($("#experiment").textContent, /6.61 s/)
    click('[data-axis="32k"]')
    assert.match($("#experiment").textContent, /4.17 s/)
    change("#sample", "prose")
    assert.match($("#experiment").textContent, /25.74 s/)
    click("[data-nav=community]")
    await wait(() => !$("#refresh").disabled)
    click("[data-nav=guide]")
    assert.ok($("#method-order").textContent.length > 0)
    click("[data-nav=boards]")
    click("#theme")
    assert.ok(d.documentElement.classList.contains("dark"))
    assert.deepEqual(failures, [])
    console.log(
      "Interactive board, drawer, hardware, compare, pin, share, runs, feed and navigation passed",
    )
  } finally {
    dom.window.close()
  }
}
check().catch((e) => {
  console.error(e, failures)
  process.exitCode = 1
})

// Only the fixed, published ranking source is code. Query and catalog data cross as JSON.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs"

async function init() {
  const [py, source] = await Promise.all([loadPyodide(), fetch("ranking.txt")])
  if (!source.ok) throw Error("Missing ranking package")
  py.runPython(await source.text())
  py.runPython("import json")
  return py
}
const ready = init()
self.onmessage = async ({ data: { id, catalog, query } }) => {
  try {
    const py = await ready
    if (catalog) {
      py.globals.set("payload", catalog)
      py.runPython("catalog = json.loads(payload)")
    }
    py.globals.set("filters", JSON.stringify(query))
    const text = py.runPython(
      "json.dumps(recommend(catalog, json.loads(filters)), allow_nan=False)",
    )
    postMessage({ id, result: JSON.parse(text) })
  } catch {
    postMessage({
      id,
      error: "Could not calculate this setup. Check the filters or use lct board locally.",
    })
  }
}

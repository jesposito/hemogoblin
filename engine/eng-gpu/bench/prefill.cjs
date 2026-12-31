// Per-prompt kernel time for 512 x 2048 SmolLM2 inputs under Nsight Systems.
// Capture only the process under test. Launches use 128 threads per block.
const { DatabaseSync } = require("node:sqlite")
const db = new DatabaseSync(process.argv[2], { readOnly: true })
const rows = db.prepare(`
    SELECT k.start, k.end, k.gridX, k.registersPerThread AS regs,
           k.localMemoryPerThread AS local, s.value AS op
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
    ORDER BY k.start`).all()
db.close()
let samples = 0
let active = false
const ops = new Map()
for (const r of rows) {
    if (r.op === "embedding") {
        active = r.gridX === (512 * 2048 / 128)
        if (active) samples++
    }
    if (!active) continue
    const op = ops.get(r.op) ?? { ms: 0, regs: r.regs, local: r.local }
    op.ms += (r.end - r.start) / 1e6
    ops.set(r.op, op)
}
if (!samples) throw Error("no complete 512-token prompt found")
console.log("samples", samples)
console.log("kernel ms_per_prompt registers local_bytes")
for (const [name, op] of ops) {
    console.log(name, (op.ms / samples).toFixed(2), op.regs, op.local)
}

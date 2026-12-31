// Nsight Systems CUDA SQLite export, 24-layer SmolLM2-1.7B, 128 threads/block.
// Use cuLaunchKernel's correlation ID rather than wall time to join both timelines.
const { DatabaseSync } = require("node:sqlite")
function analyse(path) {
    const db = new DatabaseSync(path, { readOnly: true })
    const records = db.prepare(`
      SELECT n.value AS api, a.start AS hostStart, a.end AS hostEnd,
             s.value AS kernel, k.gridX AS grid, k.start, k.end, m.bytes,
             m.end - m.start AS copyNs
      FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds n ON n.id=a.nameId
      LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=a.correlationId
      LEFT JOIN StringIds s ON s.id=k.shortName
      LEFT JOIN CUPTI_ACTIVITY_KIND_MEMCPY m ON m.correlationId=a.correlationId
      ORDER BY a.start`).all()
    db.close()
    const steps = []
    let step
    for (const op of records) {
        if (op.kernel === "embedding" && !step && op.grid === 16) step = []
        if (!step) continue
        step.push(op)
        if (op.api === "cuMemcpyDtoH_v2") {
            steps.push(step)
            step = null
        }
    }
    const bySize = new Map()
    for (const s of steps) {
        const bytes = s.at(-1).bytes
        if (!bySize.has(bytes)) bySize.set(bytes, [])
        bySize.get(bytes).push(s)
    }
    for (const [bytes, group] of bySize) {
        const totals = new Map()
        const add = (key, ns) => totals.set(key, (totals.get(key) || 0) + ns)
        let launches = 0, tokens = 0
        for (const s of group) {
            const kernels = s.filter(op => op.kernel)
            const last = kernels.at(-1)
            const span = last.end - kernels[0].start
            launches += kernels.length
            tokens += kernels.filter(op => op.kernel === "embedding").length
            let active = 0, base = 0
            for (const [i, op] of kernels.entries()) {
                const t = op.end - op.start
                let key = op.kernel
                if (key === "embedding") base = i
                if (key === "residual") key = (i - base - 1) % 11 === 6 ? "output residual" : "down residual"
                if (key === "project") {
                    if (op.grid === 12288) key = "logits"
                    else if (kernels.length === 411)
                        key = [1, 2, 3, 9].includes((i - 1) % 17) ? "attention projections" : "FFN projections"
                }
                add(key, t)
                active += t
            }
            for (const op of s) add("API " + op.api, op.hostEnd - op.hostStart)
            add("active", active)
            add("GPU DtoH", s.at(-1).copyNs)
            add("last kernel to host return", s.at(-1).hostEnd - last.end)
            add("GPU gaps", span - active)
            add("launch window", last.hostEnd - kernels[0].hostStart)
            add("launch to download", s.at(-1).hostEnd - kernels[0].hostStart)
        }
        if (tokens !== 93 || ![411, 267, 268].includes(launches / tokens))
            throw new Error("Unexpected decode trace. Check model and launch order.")
        console.log(path, bytes, "bytes per download,", group.length, "downloads,", tokens, "tokens,", launches / tokens, "launches per token")
        for (const [key, ns] of totals)
            console.log(key, (ns / (tokens * 1000)).toFixed(2), "us")
    }
}
for (const file of process.argv.slice(2)) analyse(file)

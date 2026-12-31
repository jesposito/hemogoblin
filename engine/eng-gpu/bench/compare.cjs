// Three rounds put each implementation first, second and last once.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const kinds = ['exact', 'fast', 'llama']
const metrics = ['decode', 'prefill']

function readTrial(name, lines, round, fastReplay) {
    const reference = name === 'llama'
    if (!reference) {
        const expected = 'fast ' + (name === 'fast') + ', replay ' + (name === 'exact' || fastReplay) + ','
        const actual = lines.match(/^fast (?:true|false), replay (?:true|false),/gm) ?? []
        assert.deepEqual(actual, [expected], 'round ' + round + ' ' + name + ' expected ' + expected +
            ' observed ' + (actual.join(' / ') || 'no mode report'))
    }
    const runs = Array.from(lines.matchAll(reference ? /^decode .* ids (.+)$/gm : /^greedy \[(.+)\]$/gm),
        match => match[1].trim().split(/,?\s+/).map(Number))
    assert.equal(runs.length, reference ? 3 : 1)
    for (const ids of runs) {
        assert.equal(ids.length, 32)
        assert(ids.every(id => Number.isSafeInteger(id) && id >= 0))
        assert.deepEqual(ids, runs[0], name + ' greedy sequence changed')
    }
    const result = { ids: runs[0] }
    for (const metric of metrics) {
        const rates = [...lines.matchAll(/^(decode|prefill) (?:(\d+) )?([\d.]+) tokens\/s/gm)].filter(m => m[1] === metric)
        assert.equal(rates.length, 3, name + ' missing ' + metric + ' trial')
        rates.forEach((m,i) => {
            assert.equal(m[2], reference ? undefined : String(i))
            assert(Number.isFinite(+m[3]) && +m[3] > 0)
        })
        result[metric] = rates.slice(1).map(m => Number(m[3]))
    }
    return result
}

function analyse(logs) { return analyseModes(logs, true) }

// For a separate, explicitly labelled report on recorded eager trials.
// Never retry a failed replay comparison as an eager comparison.
function analyseEagerFast(logs) { return analyseModes(logs, false) }

function analyseModes(logs, fastReplay) {
    assert.equal(logs.length, 3)
    const scores = {}
    for (const [i,text] of logs.entries()) {
        const parts = text.split(/^(exact|fast|llama), free \d+ MiB$/m)
        assert.equal(parts.length, 7, 'incomplete round')
        for (let j=0; j<3; ++j) {
            const name = parts[2*j+1]
            assert.equal(name, kinds[(j+i)%3], 'unexpected rotation')
            const trial = readTrial(name, parts[2*j+2], i, fastReplay)
            const row = scores[name] ??= { ids: trial.ids, prefill: [], decode: [] }
            assert.deepEqual(row.ids, trial.ids, name + ' greedy sequence changed between rounds')
            for (const m of metrics) row[m].push(...trial[m])
        }
    }
    for (const row of Object.values(scores)) {
        row.differences = row.ids.flatMap((id,i) => id === scores.llama.ids[i] ? [] : [i+1])
        for (const m of metrics) {
            const ordered = [...row[m]].sort((a,b) => a-b)
            row[m+'Median'] = (ordered[2]+ordered[3])/2
        }
    }
    return scores
}

if (require.main === module) {
    const [model,folder] = process.argv.slice(2)
    const scores = analyse([0,1,2].map(i => fs.readFileSync(folder+'/'+i, 'utf8')))
    console.log('model',model)
    for (const name of kinds) {
        const row = scores[name]
        console.log(name, 'greedy', (32-row.differences.length)+'/32', 'positions', JSON.stringify(row.differences))
        for (const m of metrics) {
            const rate = row[m+'Median']
            const delta = 100*(rate/scores.llama[m+'Median']-1)
            console.log(name,m,'median',rate.toFixed(2),'tokens/s',delta.toFixed(1)+'% vs llama.cpp',JSON.stringify(row[m]))
        }
    }
}
module.exports = { analyse, analyseEagerFast }

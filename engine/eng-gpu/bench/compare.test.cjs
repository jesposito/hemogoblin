const assert = require('node:assert/strict')
const { analyse, analyseEagerFast } = require('./compare.cjs')
const names = ['exact','fast','llama']
const ids = Array.from({length:32},(_,i)=>i)
const logs = names.map((_,i) => names.map((_,j) => {
    const name = names[(i+j)%3]
    const ref = name === 'llama'
    let s = name+', free 5000 MiB\n'
    if (!ref) s += 'fast '+(name==='fast')+', replay true, arena 1 bytes\ngreedy ['+ids.join(', ')+']\n'
    for (const metric of ['prefill','decode']) {
        for (const [trial,n] of [9999,10+i,20+i].entries()) {
            s += metric+' '+(ref?'':trial+' ')+n+' tokens/s'
            if (ref && metric==='decode') s += ', ids '+ids.join(' ')
            s += '\n'
        }
    }
    return s
}).join(''))
for (const row of Object.values(analyse(logs))) {
    assert.equal(row.decodeMedian,16)
    assert.equal(row.prefillMedian,16)
    assert.deepEqual(row.differences,[])
}
assert.deepEqual(analyse(logs.map(x=>x.replaceAll('[0, 1','[9, 1'))).exact.differences,[1])
assert.throws(()=>analyse([logs[1],logs[0],logs[2]]))
assert.throws(()=>analyse(logs.map(x=>x.replace('decode 2','missing'))))
assert.throws(()=>analyse(logs.map(x=>x.replace('replay true','replay false'))))
const eager = logs.map(x=>x.replace('fast true, replay true','fast true, replay false'))
assert.throws(()=>analyse(eager), /round 0 fast/)
assert.equal(analyseEagerFast(eager).fast.decodeMedian,16)
assert.throws(()=>analyseEagerFast(logs))
assert.throws(()=>analyseEagerFast([eager[0],logs[1],eager[2]]))
assert.throws(()=>analyseEagerFast(eager.map(x=>x.replace('fast false, replay true','fast false, replay false'))))
assert.throws(()=>analyse(logs.map(x=>x.replace('fast true,','fast true, replay false,\nfast true,'))))

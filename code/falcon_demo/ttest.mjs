import fs from 'fs'; import { makeTokenizer } from './tokenizer.js';
const T = makeTokenizer(JSON.parse(fs.readFileSync('tokenizer.json'))), r = JSON.parse(fs.readFileSync('tok_ref.json'));
let ok = 0; r.P.forEach((p, i) => { const a = T.encode(p); if (JSON.stringify(a) === JSON.stringify(r.ids[i])) ok++; else console.log('MISMATCH', JSON.stringify(p)); });
let dok = 0; r.P.forEach((p, i) => { if (T.decode(r.ids[i], false) === p) dok++; });
console.log('encode match', ok, '/', r.P.length, ' decode roundtrip', dok, '/', r.P.length);

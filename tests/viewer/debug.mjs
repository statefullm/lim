
// Debug helper: reproduce failing fuzz stream N (the N-th stream of
// fuzzReplayPhase, 0-based, where streams 0..targetedStreams().length-1 are
// the targeted ones) and dump where the old and the new viewer first
// diverge: per-frame segment lists, per-frame segment text hashes, the
// first differing frame, and the final states + DOMs.  Usage:
//   node debug.mjs <streamIndex> [outPrefix]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadViewer, REPO_ROOT } from './harness.mjs';
import { makeRng, genFuzzStream, targetedStreams } from './gen.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TARGET = parseInt(process.argv[2] ?? '48', 10);
const OUT = process.argv[3] ?? '/tmp/fail';

// Regenerate exactly stream TARGET (same seed + same call order as
// fuzzReplayPhase: the targeted streams do not consume the RNG).
const rnd = makeRng(0xf00d);
let stream;
for (let i = targetedStreams().length; i <= TARGET; i++)
  stream = genFuzzStream(rnd);
fs.writeFileSync(OUT + '-stream.json', JSON.stringify(stream));
console.log('stream ' + TARGET + ': ' + stream.length + ' frames, ' +
            stream.join('').length + ' bytes');

const oldV = await loadViewer(path.join(HERE, 'ref', 'viewer.old.js'));
oldV.open();
const newV = await loadViewer(path.join(REPO_ROOT, 'viewer.js'));
newV.open();
let mismatch = -1;
for (let f = 0; f < stream.length; f++) {
  const do_ = oldV.segDump(), dn = newV.segDump();
  oldV.feed(stream[f]);
  newV.feed(stream[f]);
  const ao = oldV.segDump(), an = newV.segDump();
  if (ao !== an) {
    console.log('segments diverge after frame ' + f);
    console.log('  before: old [' + do_ + ']  new [' + dn + ']');
    console.log('  after:  old [' + ao + ']  new [' + an + ']');
  }
  const to = oldV.segText(), tn = newV.segText();
  if (to !== tn)
    console.log('TEXT diverges after frame ' + f +
                ': old [' + to + '] new [' + tn + ']');
  if (mismatch < 0 &&
      JSON.stringify(oldV.segState()) !== JSON.stringify(newV.segState()))
    mismatch = f;
}
console.log('first segState mismatch after frame index ' + mismatch);
fs.writeFileSync(OUT + '-old-state.json', JSON.stringify(oldV.segState(), null, 1));
fs.writeFileSync(OUT + '-new-state.json', JSON.stringify(newV.segState(), null, 1));
const od = oldV.dom(), nd = newV.dom();
fs.writeFileSync(OUT + '-old-dom.html', od);
fs.writeFileSync(OUT + '-new-dom.html', nd);
console.log('DOM: old ' + od.length + ' bytes, new ' + nd.length +
            ' bytes' + (od === nd ? ' (identical)' : ' (DIFFER)'));

// The per-segment attribute diff, compactly.
const so = oldV.segState().segments, sn = newV.segState().segments;
for (let i = 0; i < Math.max(so.length, sn.length); i++) {
  const a = so[i]?.attrs ?? {}, b = sn[i]?.attrs ?? {};
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  const diffs = [];
  for (const k of keys)
    if ((a[k] ?? '<absent>') !== (b[k] ?? '<absent>'))
      diffs.push(k + ': ' + (a[k] ?? '<absent>') + ' -> ' + (b[k] ?? '<absent>'));
  if (diffs.length)
    console.log('seg ' + i + ': ' + diffs.join(' | '));
}
// The input bytes so far (frames 0..mismatch), for manual tracing.
fs.writeFileSync(OUT + '-input.txt', stream.slice(0, mismatch + 1).join(''));
console.log('input so far: ' + stream.slice(0, mismatch + 1).join('').length +
            ' bytes -> ' + OUT + '-input.txt');
oldV.close();
newV.close();


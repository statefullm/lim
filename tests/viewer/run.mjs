// Differential + replay runner for tests/viewer.  `npm test` runs this.
//
//   1. Pure builders: for every corpus input (generated fuzz + targeted
//      adversarial cases + payloads from the recorded streams), run the
//      current viewer.js's htmlUnescapeSentinels / maskCodeRegions (as
//      exposed on window by the jsdom harness) and ref/ref.js's (verbatim
//      pre-phase-2 copies) and require byte-identical output.
//   2. DOM replay: replay each recorded stream in corpus/ through the full
//      viewer (jsdom, real libs, stubbed WebSocket, original frame
//      boundaries from the .idx sidecar) with the current viewer.js and, in
//      parallel, through ref/viewer.old.js (the complete pre-change viewer):
//      after EVERY replayed frame the per-segment data-* state must match
//      (the invariant-1 check of phases 3-5), and the final DOM must match
//      the frozen baseline in snapshots/.  When a baseline does not exist
//      yet (the phase 2 first run), the per-frame check proves old == new
//      first and the baseline is written.
//   3. Fuzz replay: ~1k deterministic random chunked streams (random
//      segment types, 1 B - 64 KB pieces from the sentinel-heavy TOKENS
//      alphabet, random frame cuts, optional turn end) replayed through the
//      old and the new viewer: per-frame data-* state and final DOM must be
//      identical (invariant 1 on synthetic traffic).
//
// Usage: node run.mjs [--fuzz N] [--fuzz-replay N]

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { loadViewer, REPO_ROOT } from './harness.mjs';
import * as ref from './ref/ref.js';
import { makeRng, TOKENS, genFuzzStream, targetedStreams } from './gen.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CORPUS = path.join(HERE, 'corpus');
const SNAPSHOTS = path.join(HERE, 'snapshots');

let fuzzCount = 10000;
let fuzzReplayCount = 1000;
const args = process.argv.slice(2);
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--fuzz') fuzzCount = parseInt(args[++i], 10);
  if (args[i] === '--fuzz-replay') fuzzReplayCount = parseInt(args[++i], 10);
}

// ---------------------------------------------------------------- fuzz ---
// Hand-picked adversarial cases (fence continuation edges, held closer
// candidates, prefix switching, unclosed spans, unicode).  In addition to
// the random fuzz, always tested.
const TARGETED = [
  '', ' ', '\n',
  '%', '%lt', '%lt%', '%\\lt%', '%\\%\\lt%', '%gt', '%gt%',
  '&', '&amp', '&amp;', '&amp;amp;', '&amp;amp;amp;',
  '%mth_5%', '%\\mth_123%', '%mth_', '100% sure %lt% 50% off',
  'a ` b ` c', '`', '``', '```', '```\n', '```\nx',
  '```\nx\n``', '```\nx\n`', '```\n``', '```\nx\n```\n',
  '```\nx\n  ```\ny\n    ```\n', '```\nx\n````\n```',
  // Legacy fenceBuf ternary quirk: empty lines arriving while the content is
  // still empty were discarded (leading blanks never reach the <pre>; an
  // all-blank fence has no content / no sentinel).  Must stay byte-identical.
  '```\n\nx\n```', '```\n\n\nx', '```\n\n', '```\n\n```\n',
  '``````\n\n  ```\n', '```\n\n``',
  '````\nx\n```\n', '````\n````\n', '   ```\n', '    ```\n',
  '``a`b``', '``a``b``', 'a `b` c `d` e',
  '$HOME', '$PATH', '$HOME $PATH', '$x$', '$a$b$c$', '$$', '$$x$$',
  '$$\nx$$\n', '$3', 'x$y$z',
  'x %code_0% y `code` z', '%code_123%',
  'héllo — 日本語 %lt% 50% é',
  '1. a\n2. b\n\n3. c\n4. d',
  '```\n' + Array.from({length: 200}, (_, i) => 'line ' + i).join('\n') + '\n',
  '```\n' + Array.from({length: 200}, (_, i) => 'line ' + i).join('\n'),
  '`'.repeat(5000),
  'a ' + '`x` '.repeat(500) + 'b',
  '%lt%'.repeat(1000),
];

function genFuzz(n) {
  const rnd = makeRng(0x5eed);
  const pick = a => a[Math.floor(rnd() * a.length)];
  const inputs = [];
  for (let i = 0; i < n; i++) {
    let s = '';
    const k = 3 + Math.floor(rnd() * 400);
    for (let t = 0; t < k; t++) s += pick(TOKENS);
    if (i % 97 === 0) s = s + s + s; // occasional ~x3 size
    inputs.push(s);
  }
  // A handful of large inputs: the scaling check (the pre-change builders
  // are O(n^2) / O(fence^2) in these).
  const large = 20;
  for (let i = 0; i < large && inputs.length < n; i++) {
    let s = '';
    const want = 10000 + Math.floor(rnd() * 20000);
    while (s.length < want) s += pick(TOKENS);
    inputs.push(s);
  }
  return inputs.slice(0, n);
}

// The \x02 (LLM text) and \x06 (think) payloads of a raw stream: the exact
// strings that flow through the two builders in production.
function segmentPayloads(text) {
  const out = [];
  let start = 0, type = null;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c >= '\x02' && c <= '\x07') {
      if (type === '\x02' || type === '\x06') out.push(text.substring(start, i));
      type = c;
      start = i + 1;
    }
  }
  if (type === '\x02' || type === '\x06') out.push(text.substring(start));
  return out;
}

// ------------------------------------------------------- pure diff core ---
function callSafely(f, input) {
  try { return f(input); } catch (e) { return { __throw: String(e) }; }
}
function isThrow(v) { return v !== null && typeof v === 'object' && '__throw' in v; }

function sameUnescape(a, b) {
  if (isThrow(a) || isThrow(b)) return a.__throw === b.__throw;
  return a === b;
}
function sameMask(a, b) {
  if (isThrow(a) || isThrow(b)) return a.__throw === b.__throw;
  if (a.text !== b.text || a.prefix !== b.prefix) return false;
  if (a.endParity !== b.endParity || a.endMidLine !== b.endMidLine) return false;
  if (a.endHasContent !== b.endHasContent) return false;
  if (a.endFenceRunLen !== b.endFenceRunLen || a.endHeldLine !== b.endHeldLine)
    return false;
  if (a.codeContents.length !== b.codeContents.length) return false;
  for (let i = 0; i < a.codeContents.length; i++)
    if (a.codeContents[i] !== b.codeContents[i]) return false;
  return true;
}

function showInput(s) {
  const t = s.length > 60 ? s.substring(0, 60) + '…' : s;
  return JSON.stringify(t) + ' (' + s.length + ' chars)';
}

// ------------------------------------------------------------- main flow ---
async function purePhase() {
  console.log('pure builders: loading current viewer.js into jsdom…');
  const v = await loadViewer();
  const newU = v.pure.htmlUnescapeSentinels;
  const newM = v.pure.maskCodeRegions;

  const inputs = [...genFuzz(fuzzCount), ...TARGETED];

  // Recorded streams: whole text + each \x02/\x06 payload.
  let recorded = 0;
  if (fs.existsSync(CORPUS)) {
    for (const f of fs.readdirSync(CORPUS).filter(f => f.endsWith('.bin')).sort()) {
      const text = fs.readFileSync(path.join(CORPUS, f), 'utf8');
      inputs.push(text, ...segmentPayloads(text));
      recorded++;
    }
  }

  let nU = 0, nM = 0, bad = 0;
  const failures = [];
  for (const input of inputs) {
    const aU = callSafely(ref.htmlUnescapeSentinels, input);
    const bU = callSafely(newU, input);
    nU++;
    if (!sameUnescape(aU, bU)) {
      bad++;
      if (failures.length < 5)
        failures.push('htmlUnescapeSentinels mismatch on ' + showInput(input) +
                      '\n  ref: ' + JSON.stringify(String(aU).slice(0, 200)) +
                      '\n  new: ' + JSON.stringify(String(bU).slice(0, 200)));
    }
    const aM = callSafely(ref.maskCodeRegions, input);
    const bM = callSafely(newM, input, false);
    nM++;
    if (!sameMask(aM, bM)) {
      bad++;
      if (failures.length < 5)
        failures.push('maskCodeRegions mismatch on ' + showInput(input));
    }
  }
  v.close();

  console.log('  inputs: ' + inputs.length + ' (' + fuzzCount + ' fuzz + ' +
              TARGETED.length + ' targeted' + (recorded ?
              ' + ' + recorded + ' recorded streams' : ' + no recorded streams yet') + ')');
  if (bad > 0) {
    console.error(bad + ' MISMATCHES:');
    for (const f of failures) console.error('  ' + f);
    return false;
  }
  console.log('  htmlUnescapeSentinels: ' + nU + ' byte-identical');
  console.log('  maskCodeRegions: ' + nM + ' byte-identical');
  return true;
}

// The recorded stream's frames, with their original boundaries when the
// recorder left an .idx sidecar (frame lengths, one per line).
function loadFrames(file) {
  const buf = fs.readFileSync(file);
  const idxFile = file + '.idx';
  if (fs.existsSync(idxFile)) {
    const lens = fs.readFileSync(idxFile, 'utf8').trim().split('\n').map(Number);
    const frames = [];
    let off = 0;
    for (const l of lens) { frames.push(buf.subarray(off, off + l)); off += l; }
    if (off !== buf.length)
      throw new Error('idx sidecar disagrees with ' + file + ' (' + off +
                      ' of ' + buf.length + ' bytes)');
    return frames;
  }
  return [buf];
}


// Replay a recorded stream through one viewer, capturing the per-frame
// segment state (segState after every fed frame) -- the per-frame basis of
// invariant 1.  The final state is frames[frames.length - 1].
async function replayFrames(file, viewerJsPath) {
  const v = await loadViewer(viewerJsPath);
  v.open();
  const frames = [];
  for (const frame of loadFrames(file)) {
    v.feed(frame);
    frames.push(v.segState());
  }
  const result = { frames, dom: v.dom() };
  v.close();
  return result;
}

// First frame index whose per-segment data-* state differs (or -1).
function frameStateDiff(cur, old) {
  const nf = Math.min(cur.frames.length, old.frames.length);
  for (let i = 0; i < nf; i++)
    if (JSON.stringify(cur.frames[i]) !== JSON.stringify(old.frames[i]))
      return i;
  return cur.frames.length === old.frames.length ? -1 : nf;
}

async function domPhase() {
  const files = fs.existsSync(CORPUS)
    ? fs.readdirSync(CORPUS).filter(f => f.endsWith('.bin')).sort()
    : [];
  if (files.length === 0) {
    console.log('DOM replay: no recorded corpus yet (tests/viewer/corpus/*.bin) -- skipped');
    return true;
  }
  fs.mkdirSync(SNAPSHOTS, { recursive: true });
  let ok = true;
  for (const f of files) {
    const file = path.join(CORPUS, f);
    const snapPath = path.join(SNAPSHOTS, f.replace(/\.bin$/, '.dom'));

    console.log('DOM replay: ' + f + ' (' + fs.statSync(file).size + ' bytes)…');
    const cur = await replayFrames(file, path.join(REPO_ROOT, 'viewer.js'));
    const old = await replayFrames(file, path.join(HERE, 'ref', 'viewer.old.js'));

    // Invariant 1 (phases 3-5): after every replayed frame the per-segment
    // data-* state must match the pre-change viewer.
    const diff = frameStateDiff(cur, old);
    if (diff >= 0) {
      console.error('  per-frame segState MISMATCH vs old viewer (frame ' + diff +
                    ' of ' + cur.frames.length + ')');
      ok = false;
      continue;
    }
    console.log('  per-frame segState matches old viewer (' +
                cur.frames.length + ' frames)');

    if (!fs.existsSync(snapPath)) {
      // First run for this stream: the per-frame check above already proved
      // old == new (including the final state); freeze the baseline.
      fs.writeFileSync(snapPath, cur.dom);
      console.log('  baseline written (' + cur.dom.length + ' bytes, ' +
                  cur.frames[cur.frames.length - 1].count + ' segments)');
    } else {
      const snap = fs.readFileSync(snapPath, 'utf8');
      if (snap !== cur.dom) {
        console.error('  DOM DIFFERS from baseline (baseline ' + snap.length +
                      ' vs now ' + cur.dom.length + ' bytes)');
        ok = false;
        continue;
      }
      console.log('  matches baseline (' + cur.dom.length + ' bytes, ' +
                  cur.frames[cur.frames.length - 1].count + ' segments)');
    }
  }
  return ok;
}



// ------------------------------------------------------- fuzz replay ---
async function fuzzReplayPhase(n) {
  if (n <= 0) {
    console.log('fuzz replay: disabled (--fuzz-replay 0)');
    return true;
  }
  console.log('fuzz replay: ' + n + ' random chunked streams (old vs new)…');
  const rnd = makeRng(0xf00d);
  const oldV = await loadViewer(path.join(HERE, 'ref', 'viewer.old.js'));
  oldV.open();
  const newV = await loadViewer(path.join(REPO_ROOT, 'viewer.js'));
  newV.open();

  let bad = 0, totalBytes = 0;
  const failures = [];
  const targeted = targetedStreams();
  for (let i = 0; i < n; i++) {
    const frames = i < targeted.length
      ? targeted[i]
      : genFuzzStream(rnd);
    oldV.reset();
    newV.reset();
    let frameDiff = -1;
    for (let f = 0; f < frames.length; f++) {
      oldV.feed(frames[f]);
      newV.feed(frames[f]);
      if (frameDiff < 0 &&
          JSON.stringify(oldV.segState()) !== JSON.stringify(newV.segState()))
        frameDiff = f;
    }
    totalBytes += frames.join('').length;
    const domSame = oldV.dom() === newV.dom();
    if (frameDiff >= 0 || !domSame) {
      bad++;
      if (failures.length < 5)
        failures.push('stream ' + i + ': ' + frames.length + ' frames' +
                      (frameDiff >= 0 ? ', segState mismatch at frame ' +
                       frameDiff : '') + (!domSame ? ', DOM differs' : ''));
    }
    if ((i + 1) % 250 === 0)
      console.log('  ' + (i + 1) + '/' + n + ' streams, ' + bad + ' mismatches');
  }
  oldV.close();
  newV.close();
  if (bad > 0) {
    console.error(bad + ' MISMATCHES (' + totalBytes + ' bytes replayed):');
    for (const f of failures) console.error('  ' + f);
    return false;
  }
  console.log('  ' + n + ' streams (' + totalBytes + ' bytes): per-frame ' +
              'segState + final DOM identical');
  return true;
}

const t0 = Date.now();
let ok = await purePhase();
ok = (await domPhase()) && ok;
ok = (await fuzzReplayPhase(fuzzReplayCount)) && ok;
console.log(ok ? 'PASS (' + ((Date.now() - t0) / 1000).toFixed(1) + 's)'
               : 'FAIL');
process.exit(ok ? 0 : 1);


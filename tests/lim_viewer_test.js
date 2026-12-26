
// Node stub test for viewer.js's audio engine (the client-side pacing
// state machine): fail-open, playback scheduling, pause/resume, flush,
// the reload wipe, and the "D<n>" turn-displayed uplink.
'use strict';
const fs = require('fs');
const vm = require('vm');

function fail(msg) { console.log('FAIL: ' + msg); process.exit(1); }
function ok(msg) { console.log('  ok ' + msg); }

// --- lenient DOM stub -------------------------------------------------
function makeEl(name) {
  const classList = { add() { }, remove() { }, toggle() { return true; }, contains() { return false; } };
  const attrs = {};
  const nonFns = {
    style: {}, classList, dataset: {}, children: [],
    innerHTML: '', textContent: '',
    getAttribute(p) { return p in attrs ? attrs[p] : null; },
    setAttribute(p, v) { attrs[p] = String(v); },
    removeAttribute(p) { delete attrs[p]; },
    hasAttribute(p) { return p in attrs; },
    addEventListener() { }, removeEventListener() { },
    appendChild(c) { return c; }, removeChild(c) { return c; },
    cloneNode() { return makeEl(name + '.clone'); },
    querySelector() { return makeEl(name + '.qs'); },
    querySelectorAll() { return { forEach() { }, length: 0 }; },
    getBoundingClientRect() { return { top: 0, left: 0, width: 100, height: 100 }; },
    scrollTop: 0, scrollHeight: 100, clientHeight: 100,
  };
  return new Proxy(nonFns, {
    get(t, p) {
      if (p in t) return t[p];
      if (p === Symbol.toPrimitive) return () => '';
      return (...a) => makeEl(name + '.' + String(p).slice(0, 12));
    },
    set(t, p, v) { t[p] = v; return true; },
  });
}

// --- fake AudioContext -------------------------------------------------
let clock = 0;
let sources = [];
function makeCtx() {
  const ctx = {
    state: 'suspended',
    destination: {},
    get currentTime() { return clock; },
    resume() { this.state = 'running'; const r = { then: (f) => { f(); return r; }, catch: () => r }; return r; },
    createBuffer(ch, len, rate) {
      return { numberOfChannels: ch, length: len, sampleRate: rate, duration: len / rate,
               getChannelData: () => new Float32Array(len) };
    },
    createBufferSource() {
      const src = { buffer: null, onended: null,
                    connect() { },
                    start(when) { src.__started = when; sources.push(src); },
                    stop() { } };
      return src;
    },
  };
  return ctx;
}

// --- sandbox -----------------------------------------------------------
const docListeners = [];
const docEl = makeEl('document');
const documentStub = new Proxy(docEl, {
  get(t, p) {
    if (p === 'addEventListener') return (ev, fn) => docListeners.push([ev, fn]);
    if (p === 'body') return makeEl('body');
    if (p === 'documentElement') return makeEl('html');
    if (p in t) return t[p];
    return (...a) => makeEl(String(p).slice(0, 12));
  },
});

let wsInstance = null;
let markedCalls = [];
class FakeWS {
  constructor(url) { this.url = url; this.sent = []; this.readyState = 1; wsInstance = this; }
  send(d) { this.sent.push(d); }
  close() { }
}

const windowStub = {
  location: { host: '127.0.0.1:18765', protocol: 'http:', hash: '#token=test' },
  innerHeight: 800, scrollY: 0,
  scrollTo() { },
  AudioContext: makeCtx,
  addEventListener() { },
};

const sandbox = {
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  document: documentStub,
  window: windowStub,
  WebSocket: FakeWS,
  navigator: { clipboard: null },
  marked: { parse: (t) => { markedCalls.push(t); return '<p>' + t + '</p>'; } },
  fetch: () => Promise.reject(new Error('no fetch in test')),
  Date, Math, JSON, Promise, Uint8Array, Int16Array, Float32Array, DataView, ArrayBuffer,
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);

const src = fs.readFileSync('/home/ai/lim/viewer.js', 'utf8');
try {
  vm.runInContext(src, sandbox, { filename: 'viewer.js' });
} catch (e) {
  fail('viewer.js threw at load: ' + e.stack);
}
if (!wsInstance) fail('connect() did not create the WebSocket');
ok('viewer.js loaded, ws connected, binaryType=' + wsInstance.binaryType);
if (wsInstance.binaryType !== 'arraybuffer') fail('binaryType not arraybuffer');

function frame(s) { wsInstance.onmessage({ data: s }); }
function pcmFrame(len) {
  // byte 0x01, uint32-LE 24000, reserved 0, len int16 zeros (a real
  // synthesis has peak samples; the engine does not inspect them)
  const b = new Uint8Array(6 + len * 2);
  b[0] = 1;
  new DataView(b.buffer).setUint32(1, 24000, true);
  return b.buffer;
}
function firePointerdown() {
  const h = docListeners.find(([ev]) => ev === 'pointerdown');
  if (!h) fail('no pointerdown listener registered');
  h[1]();
}
function displays() { return markedCalls.map(t => t.replace(/\s+/g, ' ').trim()); }
function lastDisplays(n) { return displays().slice(-n); }
function uplinks() { return wsInstance.sent.filter(s => typeof s === 'string' && s.startsWith('D')); }
function tick() { return new Promise(r => setTimeout(r, 30)); }
function resetWs() { wsInstance.sent.length = 0; }
function endPlaying() {
  const s = sources[sources.length - 1];
  if (!s || !s.onended) fail('no playing source to end');
  clock += s.buffer.duration + 0.6;  // past end + the gap floor
  s.onended();
}

(async () => {
  // --- 1: gate on but locked (no gesture): fail open.  The whole turn is
  //     displayed (as text), so "reached the page" holds at the turn end
  //     and the uplink fires -- the prompt syncs to the DISPLAY, and a
  //     locked browser never plays audio.
  console.log('1: locked gate fails open (text now, no audio)');
  frame('\x13on');
  await tick();
  if (wsInstance.binaryType !== 'arraybuffer') fail('binary type lost');
  // Server payloads carry the blank-line terminator (the last paragraph of
  // a run is the only one without it; it commits at the turn-end sweep).
  frame('\x14Para A.\n\n');
  await tick();
  if (JSON.stringify(lastDisplays(1)) !== JSON.stringify(['Para A.']))
    fail('locked: para not displayed fail-open: ' + JSON.stringify(lastDisplays(2)));
  if (sources.length !== 0) fail('locked: audio source created');
  if (uplinks().length !== 0) fail('locked: uplink before the turn end: ' + JSON.stringify(uplinks()));
  frame('\x07');
  await tick();
  if (uplinks().join(',') !== 'D1') fail('locked: D1 due at the turn end (display complete): ' + JSON.stringify(uplinks()));
  ok('text displayed, no audio, D1 at the turn end (display complete)');

  firePointerdown();
  await tick();
  // --- 2: unlocked: paced playback, one uplink at the last paragraph
  console.log('2: unlocked gate paces playback, uplink on the last paragraph');
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame(pcmFrame(24000));
  frame('\x14Para B.\n\n');
  await tick();
  if (sources.length !== 1) fail('unlocked: first source not started');
  if (lastDisplays(1)[0] !== 'Para B.') fail('unlocked: para B not shown at its audio start');
  const bStart = sources[0].__started;
  frame(pcmFrame(24000));
  frame('\x14Para C.\n\n');   // queued behind the playing B
  await tick();
  if (sources.length !== 1) fail('para C should still be queued');
  if (lastDisplays(1)[0] !== 'Para B.') fail('para C displayed before para B finished');
  endPlaying();
  await tick();
  if (sources.length !== 2) fail('para C not scheduled after B ended');
  if (sources[1].__started < bStart + sources[0].buffer.duration + 0.4)
    fail('gap floor violated: ' + JSON.stringify([bStart, sources[1].__started]));
  frame('\x07');          // turn 2 (count 2): C is in flight -> latch
  await tick();
  if (uplinks().length !== 0) fail('uplink before C finished: ' + JSON.stringify(uplinks()));
  endPlaying();
  await tick();
  if (uplinks().join(',') !== 'D2') fail('turn 2 uplink wrong: ' + JSON.stringify(uplinks()));
  if (uplinks().length !== 1) fail('duplicate uplink: ' + JSON.stringify(uplinks()));
  ok('paced display+audio (gap floor held), exactly one D2 (C in flight at turn end)');

  // --- 3: pause holds the queue; resume re-speaks from the paragraph
  console.log('3: pause / resume');
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame(pcmFrame(24000));
  frame('\x14Para D.\n\n');
  await tick();
  if (sources.length !== 1) fail('pause test: source not started');
  frame('\x08pause');
  frame('\x13off');           // the server's pause closes the gate too
  await tick();
  frame(pcmFrame(24000));
  frame('\x14Para E.\n\n');   // arrives while paused: must stay held
  frame('\x08resume');        // the server's resume: the command first,
  frame('\x13on');            // the gate state after -- the held queue
                              // must survive until the gate reads on
  await tick();
  if (sources.length !== 2)
    fail('resume: held queue lost (sources ' + sources.length +
         '): released as text while the gate was still off');
  // resume: re-speak D (its display is NOT repeated -- replay flag)
  const afterResume = displays();  if (afterResume.filter(t => t === 'Para D.').length !== 1)
    fail('resume: Para D display count ' + afterResume.filter(t => t === 'Para D.').length + ' (replay re-displayed or lost): ' + JSON.stringify(afterResume));
  if (afterResume.includes('Para E.')) fail('Para E displayed before D re-spoke');
  endPlaying();
  await tick();
  if (!displays().includes('Para E.')) fail('Para E not displayed after resume');
  frame('\x07');          // turn 3 (count 3): E in flight -> latch
  await tick();
  if (uplinks().length !== 0) fail('early uplink: ' + JSON.stringify(uplinks()));
  endPlaying();
  await tick();
  if (uplinks().join(',') !== 'D3') fail('turn 3 uplink wrong: ' + JSON.stringify(uplinks()));
  ok('pause held, resume re-spoke D from the start (no re-display), E followed, one D3');

  // --- 4: off flushes the queue as text (fail open)
  console.log('4: off flush');
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame(pcmFrame(24000));
  frame('\x14Para F.\n\n');
  await tick();
  frame('\x07');          // turn 4 ended, F playing
  await tick();
  if (uplinks().length !== 0) fail('F is in flight: no uplink yet');
  frame(pcmFrame(24000));
  frame('\x14Para G.\n\n');   // new turn content queued behind F
  frame('\x08off');
  await tick();
  const seq = displays();
  const iF = seq.indexOf('Para F.'), iG = seq.indexOf('Para G.');
  if (iF < 0 || iG < 0 || iF > iG) fail('off: F/G display order ' + JSON.stringify(seq));
  // No uplink here: the latched turn 3's wait, if any, is the server's
  // to resolve (the off is its fail-open) -- a client uplink now would be
  // spurious (it could trip the next turn's early-arrival save).
  if (uplinks().length !== 0) fail('off flush sent a spurious uplink: ' + JSON.stringify(uplinks()));
  ok('off: queue released as text in order, no spurious uplink');

  // --- 5: reload wipes the queue
  console.log('5: reload wipe');
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame('\x13on');
  frame(pcmFrame(24000));
  frame('\x14Para H.\n\n');
  await tick();
  if (sources.length !== 1) fail('reload test: H not playing');
  frame('\x01');          // reload marker
  await tick();
  clock += 1.6;           // the flush stopped the in-flight source
  await tick();
  if (uplinks().length !== 0) fail('reload: spurious uplink ' + JSON.stringify(uplinks()));
  ok('reload dropped the queue (no uplink, no replay)');

  // --- 6: gate off (server /audio off): plain text path is untouched,
  //     and a turn end with the queue empty sends the uplink immediately
  //     when the gate is on but the turn had no audio items.
  console.log('6: empty turn, gate on: immediate uplink');
  resetWs(); markedCalls.length = 0;
  frame('\x13on');
  frame('\x07');          // turn 4: no LLM text at all
  await tick();
  if (uplinks().join(',') !== 'D5') fail('empty turn uplink wrong: ' + JSON.stringify(uplinks()));
  ok('immediate D5 for the empty turn (count continues across reloads)');

  // --- 7: the state replay carries the server's SEG_TURN_END count:
  //     a tab that outlived a server restart (or joined late) starts at
  //     zero and its "D<n>" could never match the server's pending wait.
  //     The first state of the connection re-syncs the counter.
  console.log('7: state count resync');
  resetWs(); markedCalls.length = 0;
  frame('\x13 on 9');    // the connect replay is marked: it re-syncs the count
  await tick();
  frame('\x07');          // the 10th turn: empty, gate on
  await tick();
  if (uplinks().join(',') !== 'D10') fail('resync uplink wrong: ' + JSON.stringify(uplinks()));
  ok('uplink counter re-synced from the state replay (D10)');

  // --- 8: a final paragraph without a trailing blank line (real LLM
  //     output ends in a lone \n), whose display lands AFTER the
  //     turn-end sweep: progressiveRender holds the lone trailing \n
  //     back (it could grow into a break), so the paragraph would stay
  //     invisible until the next turn's sweep -- the turn is closed, so
  //     it must commit at display.
  console.log('8: post-sweep final paragraph commits at display');
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame(pcmFrame(24000));
  frame('\x14Para Z last line\n');   // no trailing blank line
  frame('\x07');                     // the sweep runs before the display timer
  await tick();
  if (!displays().includes('Para Z last line'))
    fail('final para not visible at its audio start: ' + JSON.stringify(displays()));
  if (uplinks().join(',') !== 'D11') fail('final para uplink wrong: ' + JSON.stringify(uplinks()));
  ok('committed at display, one D11');

  // --- 9: the mid-turn display sync (LIM_TTS_SYNC): lim holds a tool call
  //     for the speech, so "S" is owed until everything released so far has
  //     reached the page -- not when the request lands, and not before the
  //     last queued paragraph displays.
  console.log('9: tool-call display sync (the S uplink)');
  const sUps = () => wsInstance.sent.filter(s => s === 'S');
  endPlaying();          // scenario 8 left its paragraph in flight
  await tick();
  resetWs(); markedCalls.length = 0; sources.length = 0;
  frame(pcmFrame(24000));
  frame('\x14Para Y first.\n\n');    // playing...
  await tick();
  frame(pcmFrame(24000));
  frame('\x14Para Y second.\n\n');   // ...queued behind it
  await tick();
  frame('\x08sync');                 // lim's tool call waits here
  await tick();
  if (sUps().length !== 0) fail('S sent with a paragraph still queued: ' + JSON.stringify(wsInstance.sent));
  endPlaying();          // para one finishes: para two schedules and displays
  await tick();
  if (sUps().length !== 0) fail('S sent while para two is still in flight: ' + JSON.stringify(wsInstance.sent));
  endPlaying();          // ...and finishes: nothing queued, nothing in flight
  await tick();
  if (sUps().length !== 1) fail('S not owed once the last paragraph displayed: ' + JSON.stringify(wsInstance.sent));
  ok('S owed until the last queued paragraph displays');

  // A request with nothing held back is answered at once.
  resetWs();
  frame('\x08sync');
  await tick();
  if (wsInstance.sent.join(',') !== 'S')
    fail('idle sync not answered at once: ' + JSON.stringify(wsInstance.sent));
  ok('idle sync answered at once');

  console.log('PASS: viewer audio engine');
  process.exit(0);
})().catch(e => fail(e.stack || String(e)));


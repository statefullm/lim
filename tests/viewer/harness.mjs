// jsdom harness: loads the repo's viewer.html + a given viewer.js into a DOM
// with the real libs (marked, KaTeX, auto-render) and a stubbed WebSocket, so
// recorded FIFO streams can be replayed and the resulting DOM inspected.
//
// Usage:
//   import { loadViewer } from './harness.mjs';
//   const v = await loadViewer();                        // repo viewer.js
//   const old = await loadViewer('ref/viewer.old.js');   // relative to here
//   v.open();                                            // deliver the ws open
//   v.feed('\x02hello world\n');
//   console.log(v.dom(), v.segState());
//   v.close();

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { JSDOM, VirtualConsole } from 'jsdom';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(HERE, '..', '..');

// Load viewer.html (inline <style> + real libs from libs/) into jsdom, stub
// window.WebSocket, then eval the given viewer.js so its top-level connect()
// runs against the stub. viewer.js is eval'd (not loaded by the parser) so
// the stub is in place before any of it executes; everything else loads from
// the repo exactly as in a real browser (marked synchronously, KaTeX and
// auto-render deferred).
export async function loadViewer(viewerJsPath = path.join(REPO_ROOT, 'viewer.js'),
                                 timeoutMs = 20000) {
  let html = fs.readFileSync(path.join(REPO_ROOT, 'viewer.html'), 'utf8');
  html = html.replace('<script src="viewer.js"></script>', '');

  // Swallow jsdom "not implemented" noise (window.scrollTo, layout metrics,
  // the favicon fetch); keep real console output visible.
  const vc = new VirtualConsole();
  vc.on('jsdomError', () => {});

  const dom = new JSDOM(html, {
    // file:// URL: relative script/stylesheet srcs resolve against the repo;
    // the #token= fragment is what viewer.js reads for LIM_WS_TOKEN.
    url: 'file://' + path.join(REPO_ROOT, 'viewer.html') + '#token=harness',
    runScripts: 'dangerously',
    resources: 'usable',
    pretendToBeVisual: true,
    virtualConsole: vc,
  });

  const win = dom.window;
  await new Promise((resolve, reject) => {
    const t = setTimeout(
      () => reject(new Error('viewer load timed out (external scripts?)')),
      timeoutMs);
    const done = () => { clearTimeout(t); resolve(); };
    if (win.document.readyState === 'complete') done();
    else win.addEventListener('load', done);
  });

  // The libs must actually have executed: the DOM snapshots only mean
  // something with the same markdown/math pipeline as a real browser.
  if (typeof win.marked !== 'object')
    throw new Error('marked.min.js did not load into jsdom');
  if (typeof win.katex === 'undefined')
    throw new Error('katex.min.js did not load into jsdom');
  if (typeof win.renderMathInElement !== 'function')
    throw new Error('auto-render.min.js did not load into jsdom');

  // Fake WebSocket: viewer.js's connect() news one up; the harness holds the
  // instance and feeds it frames. onopen is delivered via open() below, not
  // from the constructor (the real handlers are attached after `new`).
  class FakeWebSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 0; // CONNECTING
      FakeWebSocket.instance = this;
    }
    close() { this.readyState = 3; }
  }
  win.WebSocket = FakeWebSocket;

  // Test hook (harness-only): reset the viewer's top-level state so several
  // streams can be replayed in one loaded instance.  Top-level let/const of
  // an eval'd script live in that eval's own environment (not on window), so
  // the reset must be declared in the SAME eval to reach them; the function
  // property it leaves on window survives for the harness.
  const SHIM = `
;window.__limReset = function () {
    // Per-segment state (wrapper, renderedLen) lives on the segment
    // objects, so truncating the array drops it; the output DOM holds
    // the wrappers.  The guarded clears restore the initial state of the
    // OLDER reference viewers' parallel index-keyed arrays (no-ops for
    // any viewer that lacks the variable): viewer.old.js's
    // segRenderedContent, the phase5 refs' segRenderedLen / segWrappers /
    // thinkBlocks.  Without them a second replayed stream would start
    // with stale per-index state in the reference viewer.
    segments.length = 0;
    if (typeof segRenderedContent !== 'undefined') segRenderedContent.length = 0;
    if (typeof segRenderedLen !== 'undefined') segRenderedLen.length = 0;
    if (typeof segWrappers !== 'undefined') segWrappers.length = 0;
    if (typeof thinkBlocks !== 'undefined') thinkBlocks.length = 0;
    speedInfo = '';
    userScrolledAway = false;
    outputDiv.innerHTML = '';
};
window.__limDumpSegs = function () {
    // Per-segment { type char, total length } -- debug/differential use;
    // works for both the { content } and the { base, tail } shapes.
    return segments.map(function (s) {
        return s.type + ':' + (s.content !== undefined ?
            s.content.length : s.base.length + s.tail.length);
    }).join(',');
};
window.__limDumpSegText = function () {
    // Per-segment "length:djb2hash" of the full text -- proves whether the
    // actual content strings agree between old and new viewers.
    return segments.map(function (s) {
        var t = (s.content !== undefined) ? s.content : (s.base + s.tail);
        var h = 5381;
        for (var i = 0; i < t.length; i++)
            h = ((h << 5) + h + t.charCodeAt(i)) | 0;
        return t.length + ':' + h;
    }).join(',');
};`;
  win.eval(fs.readFileSync(viewerJsPath, 'utf8') + SHIM);
  const ws = FakeWebSocket.instance;
  if (!ws || typeof ws.onmessage !== 'function')
    throw new Error('viewer.js did not create the stubbed WebSocket');

  return {
    // Deliver the ws open event (viewer.js attaches onopen during connect()).
    open() { if (ws.onopen) ws.onopen(); },

    // Replay raw FIFO bytes as one WebSocket text frame, exactly as
    // limServer.py broadcasts them (UTF-8 decode, one send_str per drain).
    // The corpus files are valid UTF-8, so Node's decoder and the server's
    // errors='ignore' agree on every byte.
    feed(frame) {
      const data = typeof frame === 'string' ? frame
        : Buffer.from(frame).toString('utf8');
      ws.onmessage({ data });
    },

    // The rendered output: outerHTML of #output.
    dom() { return win.document.getElementById('output').outerHTML; },

    // Reset between replayed streams (segments, rendered-length tracking,
    // the output DOM).  Stream-independent lib state (marked, KaTeX) is
    // pure, so nothing else needs resetting.
    reset() { win.__limReset(); },

    // Per-segment "type:totalLen" dump (debug/differential helper).
    segDump() { return win.__limDumpSegs(); },

    // Per-segment "len:hash" of the full text (debug/differential helper).
    segText() { return win.__limDumpSegText(); },

    // Segment count + per-segment data-* attributes (the wrapper divs;
    // speed segments never get wrappers, so this is the full segment state).
    segState() {
      const segs = [];
      for (const d of win.document.querySelectorAll('#output > [data-seg]')) {
        const attrs = {};
        for (const a of d.attributes)
          if (a.name.startsWith('data-')) attrs[a.name] = a.value;
        segs.push({ seg: d.getAttribute('data-seg'), attrs });
      }
      return { count: segs.length, segments: segs };
    },

    // The pure builders, exposed on window by viewer.js's top-level
    // function declarations.
    pure: {
      htmlUnescapeSentinels: win.htmlUnescapeSentinels,
      maskCodeRegions: win.maskCodeRegions,
    },

    win,
    close() { dom.window.close(); },
  };
}


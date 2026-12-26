#!/usr/bin/env python3
"""Offline repro of the limServer /continue-resume audio bug.

Starts a throwaway limServer (port 8766, config /tmp/limharness_cfg),
taps its websocket, feeds the scripted lim byte sequence into its FIFO:

  on -> story A (6 paras, last open) -> [pause at P3/P4 boundary]
  -> turn end -> resume -> resumed text B (queued during the drain)

Pre-fix expectation: 4 paragraphs spoken (P1-P4), then total silence and
a frozen event loop (/status stops responding) -- the 'turn' preemption
misfire spins the drain forever.
Post-fix expectation: all paragraphs spoken (P1-P6, B), turn end
broadcast between P6 and B, server responsive.
"""
import asyncio
import os
import shutil
import signal
import subprocess
import sys
import urllib.request

CFG = '/tmp/limharness_cfg'
PORT = 8766
SERVER = sys.argv[1] if len(sys.argv) > 1 else '/home/ai/lim/limServer.py'
SLOG = '/tmp/limharness_server.log'

P1 = "Alpha one. The story begins here under the lighthouse."
P2 = "Alpha two. A second paragraph arrives with the fog."
P3 = "Alpha three. The third one follows the beam around the tower."
P4 = ("Alpha four. The keeper strikes the bell once, and then again, "
      "and the sound carries far out over the dark and restless water, "
      "rolling along the rocks below the tower in a long and hollow way.")
P5 = ("Alpha five. The gulls wheel above the gallery, calling to one "
      "another in the grey morning light, and the keeper watches them go.")
P6 = "Alpha six mid. The last held paragraph goes on for a while."
B1 = "Beta resumed. The story continues after the reopen of the gate."

def main_sync():
    if os.path.exists(SLOG):
        os.unlink(SLOG)
    shutil.rmtree(CFG, ignore_errors=True)
    os.makedirs(CFG)
    logf = open(SLOG, 'wb')
    env = dict(os.environ, LIM_PORT=str(PORT), LIM_CONFIG_DIR=CFG)
    srv = subprocess.Popen([sys.executable, SERVER], env=env,
                           stdout=logf, stderr=subprocess.STDOUT,
                           start_new_session=True)
    try:
        asyncio.run(run(srv))
    finally:
        if srv.poll() is None:
            os.kill(srv.pid, signal.SIGKILL)
        srv.wait()
        logf.close()

async def run(srv):
    from aiohttp import ClientSession

    token = None
    for _ in range(100):
        try:
            with open(CFG + '/lim.viewer_url') as f:
                token = f.read().split('#token=')[1].strip()
            break
        except (OSError, IndexError):
            await asyncio.sleep(0.2)
    if not token:
        print("FAIL: server did not write the viewer URL")
        return

    state = {'n': 0, 'ev3': asyncio.Event()}
    results = []

    async def tap():
        async with ClientSession() as s:
            async with s.ws_connect(
                    'http://127.0.0.1:%d/ws?token=%s' % (PORT, token),
                    heartbeat=None) as ws:
                async for msg in ws:
                    if msg.type == 2:  # binary PCM frame
                        results.append(('PCM', len(msg.data)))
                        continue
                    d = msg.data
                    tag = None
                    for pref, name in (('\x14', 'PARA'), ('\x08', 'AUDIO'),
                                       ('\x13', 'STATE'), ('\x02', 'LLM'),
                                       ('\x07', 'TURNEND')):
                        if d.startswith(pref):
                            tag = name
                            break
                    if tag is None:
                        results.append(('?', repr(d[:24])))
                        continue
                    if tag == 'PARA':
                        state['n'] += 1
                        results.append(('PARA', state['n'], d[1:][:36]))
                        if state['n'] == 3:
                            state['ev3'].set()
                    elif tag in ('LLM', 'STATE'):
                        results.append((tag, d[1:][:36]))
                    else:
                        results.append((tag, d[1:]))

    tap_task = asyncio.ensure_future(tap())
    await asyncio.sleep(0.5)  # let the ws connect

    fifo = os.open(CFG + '/lim.fifo', os.O_WRONLY | os.O_NONBLOCK)

    def w(b):
        os.write(fifo, b)

    A = ('%s\n\n%s\n\n%s\n\n%s\n\n%s\n\n%s' %
         (P1, P2, P3, P4, P5, P6)).encode()
    w(b'\x08on')
    await asyncio.sleep(5)      # TTS model load
    w(b'\x02' + A)
    try:
        await asyncio.wait_for(state['ev3'].wait(), 60)
    except asyncio.TimeoutError:
        print("FAIL: only %d paragraphs reached the tap before timeout"
              % state['n'])
        print_results(results)
        return
    w(b'\x08pause')             # lands during P3's synthesis -> boundary
    await asyncio.sleep(0.4)
    w(b'\x07')                  # interrupted turn end (held behind rem)
    await asyncio.sleep(0.4)
    w(b'\x08resume')            # the /continue reopen
    await asyncio.sleep(0.5)    # before P4's synthesis finishes
    w(b'\x02' + B1.encode())    # the resumed text, behind in the queue
    await asyncio.sleep(8)      # let it settle (or spin)
    w(b'\x07')                  # the resumed run closes (lim's EOG end)
    await asyncio.sleep(4)      # B is the final paragraph, sent at close

    # Is the event loop still alive?
    alive = False
    try:
        with urllib.request.urlopen(
                'http://127.0.0.1:%d/status' % PORT, timeout=3) as r:
            alive = (r.status == 200)
    except Exception:
        pass

    tap_task.cancel()
    print_results(results)
    print("server event loop responsive: %s" % alive)
    n_para = state['n']
    saw_flush = any(t == 'AUDIO' and 'flush' in p for (_, t, *rest) in results
                    for p in (rest[0] if rest else ''))
    if alive and n_para >= 7 and not saw_flush:
        print("VERDICT: PASS (all %d paragraphs spoken, no misfire)" % n_para)
    elif not alive:
        print("VERDICT: FAIL-SPIN (frozen loop after %d paragraphs)" % n_para)
    else:
        print("VERDICT: FAIL-OTHER (%d paragraphs, flush=%s)"
              % (n_para, saw_flush))

def print_results(results):
    print("--- tap log (%d messages) ---" % len(results))
    for r in results:
        print("  ", r)

if __name__ == '__main__':
    main_sync()


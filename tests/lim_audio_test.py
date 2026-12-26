
#!/usr/bin/env python3
"""Headless integration test for the client-side audio protocol:
server-side synthesis, PCM downlink, SEG_AUDIO_PARA, the pause/off/
flush queue commands, the "D<n>" turn-displayed uplink and the mid-turn
display sync (lim.events)."""
import asyncio
import os
import subprocess
import sys
import tempfile
import time

import aiohttp

CFG = tempfile.mkdtemp(prefix='limtest.')
PORT = 18765
REPO = os.path.dirname(os.path.abspath(sys.argv[0])) if len(sys.argv) > 1 else '/home/ai/lim'


def die(msg):
    print(f'FAIL: {msg}')
    sys.exit(1)


def wait_ready(srv, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if srv.poll() is not None:
            die('server exited early')
        if os.path.exists(os.path.join(CFG, 'lim.server_ready')):
            return
        time.sleep(0.1)
    die('server did not become ready')


async def pump(ws, q):
    """The sole ws receiver for the life of the test: the client's
    autoping answers the server's pings only while receive() is
    running, so the pump must keep receiving even when a scenario is
    idle on the events FIFO (otherwise the server's 10 s ping timeout
    closes the connection and the last-browser-left fail-open writes
    the byte the backstop was supposed to).  Data messages go to the
    queue; control frames are consumed here and dropped."""
    while True:
        m = await ws.receive()
        if m.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
            await q.put(m.data)
        elif m.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            break


async def collect(q, n, timeout, want=None):
    """Collect n messages from the pump queue (or until `want` is found
    among them).  Returns the collected list."""
    got = []
    end = time.time() + timeout
    while time.time() < end:
        try:
            m = await asyncio.wait_for(q.get(), timeout=end - time.time())
        except asyncio.TimeoutError:
            break
        got.append(m)
        if want is not None and any(want(x) for x in got):
            return got
        if len(got) >= n:
            return got
    return got


def is_pcm(m):
    return isinstance(m, (bytes, bytearray)) and len(m) >= 6 and m[0] == 1


def st(kind):
    """A SEG_AUDIO_STATE message matcher: "on <n>" / "off <n>"."""
    p = '\x13' + kind
    return (lambda m: isinstance(m, str)
            and (m == p or m.startswith(p + ' '))
            and (m[len(p):] == '' or m[len(p):].strip().isdigit()))


def check_pcm(m, label):
    if not is_pcm(m):
        die(f'{label}: not a PCM frame: {m!r:.120}')
    sr = int.from_bytes(m[1:5], 'little')
    if sr != 24000 or m[5] != 0:
        die(f'{label}: bad header (rate {sr})')
    body = m[6:]
    if len(body) % 2 or len(body) < 1000:
        die(f'{label}: implausible body {len(body)}')
    peak = 0
    for i in range(0, len(body), 2):
        v = int.from_bytes(body[i:i + 2], 'little', signed=True)
        if abs(v) > peak:
            peak = abs(v)
    if peak < 100:
        die(f'{label}: silence (peak {peak})')
    print(f'  ok {label}: {len(body)//2} samples @ {sr}, peak {peak}')


async def main():
    env = dict(os.environ, LIM_CONFIG_DIR=CFG, LIM_PORT=str(PORT),
               LIM_TTS_MODEL=os.path.expanduser('~/kokoro-v1.0.onnx'),
               LIM_TTS_VOICES=os.path.expanduser('~/voices-v1.0.bin'),
               LIM_DISPLAYED_TIMEOUT='20',  # backstop at seconds, not minutes
               ORT_DISABLE_TELEMETRY='1')
    srv = subprocess.Popen([sys.executable, 'limServer.py'], cwd=REPO, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_ready(srv)
        token = open(os.path.join(CFG, 'lim.viewer_url')).read().strip().split('#token=')[1]
        fifo = os.open(os.path.join(CFG, 'lim.fifo'), os.O_WRONLY)

        def w(payload):
            os.write(fifo, payload if isinstance(payload, bytes) else payload.encode())

        events = os.open(os.path.join(CFG, 'lim.events'),
                         os.O_RDONLY | os.O_NONBLOCK)

        async def read_event(timeout=3):
            # Yields the loop while polling: the pump (which pongs the
            # server's pings) must keep running through the long backstop
            # window below.
            end = time.time() + timeout
            while time.time() < end:
                try:
                    return os.read(events, 1)
                except BlockingIOError:
                    await asyncio.sleep(0.02)
            return b''

        ws_url = f'ws://127.0.0.1:{PORT}/ws?token={token}'
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(ws_url) as ws:
                q = asyncio.Queue()
                pump_task = asyncio.ensure_future(pump(ws, q))
                # What a real page sends on open: it answers display-sync
                # requests (lim's held tool calls, LIM_TTS_SYNC).
                await ws.send_str('Scap')
                # The server reports the capability on /status -- the check lim
                # makes each turn: poll for it rather than racing it.
                async def sync_clients():
                    async with session.get(f'http://127.0.0.1:{PORT}/status') as r:
                        return (await r.json()).get('sync_clients', -1)
                for _ in range(100):
                    if await sync_clients() == 1:
                        break
                    await asyncio.sleep(0.05)
                else:
                    die('display-sync capability not reported on /status after Scap')

                # --- A: audio on, two paragraphs, turn end, notify, uplink
                print('A: audio on + two paragraphs')
                got = await collect(q, 1, 5)
                if got and st('off')(got[0]) and got[0].startswith('\x13off '):
                    print('  ok initial state replay off (with count)')
                w('\x08on')
                got = await collect(q, 1, 60, want=st('on'))
                if not st('on')(got[-1]):
                    die(f'no gate-on state: {got!r}')
                print('  ok gate on (TTS loaded)')

                w('\x02Para one is here.\n\nPara two is here.')
                got = await collect(q, 2, 60,
                                    want=lambda m: isinstance(m, str) and m.startswith('\x14Para one'))
                if len(got) < 2 or not is_pcm(got[0]) or not got[1].startswith('\x14Para one'):
                    die(f'bad para one: {got!r}')
                check_pcm(got[0], 'para one PCM')
                print('  ok para one: PCM + SEG_AUDIO_PARA')

                w('\x07')  # closes the run (turn end): para two goes out
                got = await collect(q, 3, 60, want=lambda m: m == '\x07')
                if len(got) < 3 or not is_pcm(got[0]) or not got[1].startswith('\x14Para two') or got[2] != '\x07':
                    die(f'bad para two/turn end: {got!r}')
                check_pcm(got[0], 'para two PCM')
                print('  ok para two + turn end')

                w('\x09')  # the display wait: no byte until the uplink
                # (3 s << the 20 s backstop: a live backstop cannot fire
                # here, so any byte is an early write.)
                if await read_event(3):
                    die('events byte before the uplink')
                print('  ok prompt deferred (no byte)')
                await ws.send_str('D1')
                if await read_event(5) != b'D':
                    die('no events byte after the uplink')
                print('  ok events byte on D1 uplink')

                # --- C: the early uplink outruns its notify
                print('C: early uplink (before the notify)')
                w('\x07')
                got = await collect(q, 1, 5, want=lambda m: m == '\x07')
                if got[-1] != '\x07':
                    die(f'no turn end: {got!r}')
                await ws.send_str('D2')  # before its notify
                await asyncio.sleep(0.3)  # let it land first
                w('\x09')
                if await read_event(5) != b'D':
                    die('no events byte for the early uplink')
                print('  ok events byte (early uplink saved)')

                # --- B: gate closed: verbatim text, immediate byte
                print('B: /audio off turn (plain text, immediate byte)')
                w('\x08off')
                w('\x02Plain turn text.\n\n\x07\x09')
                got = await collect(q, 4, 10, want=lambda m: m == '\x07')
                seq = [m for m in got]
                joined = ''.join(m for m in seq if isinstance(m, str))
                if '\x08off' not in joined or '\x02Plain turn text.\n\n' not in joined or '\x07' not in joined:
                    die(f'bad off sequence: {seq!r}')
                if any(is_pcm(m) for m in seq):
                    die('PCM sent with the gate closed')
                if await read_event(5) != b'D':
                    die('no immediate events byte with the gate closed')
                print('  ok plain text + immediate byte')

                # --- D: pause and resume
                print('D: pause / resume')
                w('\x08on')
                got = await collect(q, 1, 60, want=st('on'))
                if not st('on')(got[-1]):
                    die(f'no gate on: {got!r}')
                w('\x02Pause para here.\n\n')
                got = await collect(q, 2, 60,
                                    want=lambda m: isinstance(m, str) and m.startswith('\x14Pause'))
                if len(got) < 2 or not is_pcm(got[0]):
                    die(f'bad pause para: {got!r}')
                w('\x08pause')
                got = await collect(q, 2, 10, want=st('off'))
                joined = ''.join(m for m in got if isinstance(m, str))
                if '\x08pause' not in joined or not any(st('off')(m) for m in got):
                    die(f'bad pause broadcast: {got!r}')
                print('  ok pause broadcast')
                w('\x08resume')
                got = await collect(q, 2, 60, want=st('on'))
                joined = ''.join(m for m in got if isinstance(m, str))
                if '\x08resume' not in joined or not any(st('on')(m) for m in got):
                    die(f'bad resume broadcast: {got!r}')
                print('  ok resume broadcast')

                # --- E: off with a hold backlog (queue-flush ordering)
                print('E: off with an unsent hold backlog')
                log = []

                async def collect2(n, timeout, want):
                    nonlocal log
                    before = len(log)
                    end = time.time() + timeout
                    while time.time() < end:
                        try:
                            m = await asyncio.wait_for(q.get(), timeout=max(0.01, end - time.time()))
                        except asyncio.TimeoutError:
                            break
                        log.append(m)
                        if (want is None and len(log) - before >= n) or \
                           (want is not None and any(want(x) for x in log[before:])):
                            return
                    return

                w('\x02Backlog one here.\n\nBacklog two here.\n\nBacklog three here.\n\n')
                await collect2(2, 60, lambda m: isinstance(m, str) and m.startswith('\x14Backlog one'))
                # An off now lands at a paragraph boundary (a race decides
                # how many more paragraphs go out as audio first): assert
                # the invariants, not the boundary's exact position -- no
                # PCM after the off, the verbatim remainder (if any) AFTER
                # the off, the state last, every paragraph exactly once.
                w('\x08off')
                await collect2(1, 60, st('off'))
                if not log or not st('off')(log[-1]):
                    die(f'no state off at the end: {log!r}')
                i_off = log.index('\x08off')
                if any(is_pcm(m) for m in log[i_off + 1:]):
                    die(f'PCM after the off: {[m[:20] for m in log]!r}')
                for para in ('Backlog one here.', 'Backlog two here.', 'Backlog three here.'):
                    n = sum(m.count(para) for m in log if isinstance(m, str))
                    if n != 1:
                        die(f'paragraph {para!r} seen {n} times: {log!r}')
                texts_after = [m for m in log[i_off + 1:] if isinstance(m, str)]
                verbatim = ''.join(m for m in texts_after if m.startswith('\x02'))
                audio_text = ''.join(m for m in log[:i_off] if isinstance(m, str) and m.startswith('\x14'))
                for para in ('Backlog two here.', 'Backlog three here.'):
                    if para in verbatim and para in audio_text:
                        die(f'{para!r} duplicated across audio/verbatim: {log!r}')
                print(f'  ok off: state last, no PCM after; verbatim tail: {verbatim!r}')

                # --- F: a stale pending (the browser never answered) is
                #     resolved by the session-boundary off
                print('F: stale pending resolved by off (crashed predecessor)')
                w('\x08on')
                got = await collect(q, 1, 60, want=st('on'))
                if not st('on')(got[-1]):
                    die(f'no gate on: {got!r}')
                w('\x02Stale para here.\n\n\x07\x09')
                got = await collect(q, 3, 60, want=lambda m: m == '\x07')
                if got[-1] != '\x07':
                    die(f'no turn end: {got!r}')
                # the browser (this test client) never sends D<n>: a dead
                # tab.  The off (a session start / clean exit) resolves it.
                if await read_event(2):
                    die('byte before the off')
                w('\x08off')
                if await read_event(5) != b'D':
                    die('no byte on the session-boundary off')
                print('  ok stale pending resolved by the off')
                await collect(q, 5, 2)  # drain F's off broadcast (echo + state)

                # --- G: the backstop positively -- a connected-but-frozen
                #     tab (no uplink will ever come) is resolved by the
                #     one-shot timer
                print('G: backstop fires with no uplink (frozen tab)')
                w('\x08on')
                got = await collect(q, 1, 60, want=st('on'))
                if not st('on')(got[-1]):
                    die(f'no gate on: {got!r}')
                w('\x02Backstop para here.\n\n\x07\x09')
                got = await collect(q, 3, 60, want=lambda m: m == '\x07')
                if got[-1] != '\x07':
                    die(f'no turn end: {got!r}')
                if await read_event(3):
                    die('byte before the backstop window')
                print('  ok deferred (no byte, no uplink)')
                if await read_event(25) != b'D':
                    die('backstop never fired')
                print('  ok backstop byte after the timeout')

                # --- H: the mid-turn display sync (LIM_TTS_SYNC): lim's tool
                #     call waits on the "S" uplink, and the open paragraph
                #     ahead of the request goes out before it arms.
                print('H: mid-turn display sync (a tool call held for the speech)')
                w('\x02Sync para here.\n\nSync tail here.')  # no trailing break
                got = await collect(q, 2, 60,
                                    want=lambda m: isinstance(m, str) and m.startswith('\x14Sync para'))
                if len(got) < 2 or not is_pcm(got[0]):
                    die(f'bad sync para: {got!r}')
                w('\x08sync')
                got = await collect(q, 4, 60, want=lambda m: m == '\x08sync')
                if got[-1] != '\x08sync':
                    die(f'sync request not last: {got!r}')
                strs = [m for m in got if isinstance(m, str)]
                i_tail = next((i for i, m in enumerate(strs)
                               if m.startswith('\x14Sync tail')), -1)
                i_sync = strs.index('\x08sync')
                if i_tail < 0 or i_tail > i_sync:
                    die(f'open paragraph not released before the sync: {strs!r}')
                print('  ok open paragraph flushed, then the sync request')
                if await read_event(3):
                    die('events byte before the S uplink')
                print('  ok tool call deferred (no byte)')
                await ws.send_str('S')
                if await read_event(5) != b'D':
                    die('no events byte after the S uplink')
                print('  ok events byte on the S uplink')

                # --- I: with the gate closed there is nothing held back by
                #     speech, so the sync resolves at once and no request
                #     goes out to the browser.
                print('I: display sync with the gate closed (fail open)')
                w('\x08off')
                got = await collect(q, 3, 10, want=st('off'))
                if not any(st('off')(m) for m in got):
                    die(f'no gate off: {got!r}')
                w('\x02Quiet para.\n\n\x08sync')
                if await read_event(5) != b'D':
                    die('no immediate byte with the gate closed')
                print('  ok immediate byte, nothing withheld')

                # The capability follows the connection: it drops when the
                # last page that can answer leaves (lim then fails open
                # instead of waiting for a reply no one can send).
                await ws.close()
                for _ in range(100):
                    if await sync_clients() == 0:
                        break
                    await asyncio.sleep(0.05)
                else:
                    die('display-sync capability not dropped on disconnect')
                print('  ok capability follows the connection')

                # --- J/K: the two fail-opens that keep lim's wait from ever
                #     riding the bound: no page that can answer, and the last
                #     one leaving while a sync is armed.
                ws_url2 = f'ws://127.0.0.1:{PORT}/ws?token={token}'
                async with session.ws_connect(ws_url2) as ws2:
                    q2 = asyncio.Queue()
                    pump2 = asyncio.ensure_future(pump(ws2, q2))

                    # J: a page loaded before the handshake existed never
                    # announces, so lim's request must be answered at once and
                    # nothing asked of the page.  The gate is ON here on purpose:
                    # this exercises the capability check, not the closed gate.
                    print('J: no capable page (answered at once, nothing broadcast)')
                    w('\x08on')
                    got = await collect(q2, 5, 60, want=st('on'))
                    if not any(st('on')(m) for m in got):
                        die(f'no gate on: {got!r}')
                    if await sync_clients() != 0:
                        die(f'unexpected capability: {await sync_clients()}')
                    w('\x02Plain para.\n\n\x08sync')
                    got = await collect(q2, 2, 60,
                                        want=lambda m: isinstance(m, str) and m.startswith('\x14Plain'))
                    if any(m == '\x08sync' for m in got):
                        die(f'sync broadcast to a page that cannot answer: {got!r}')
                    if await read_event(20) != b'D':
                        die('no immediate byte with no capable page')
                    print('  ok answered at once, nothing asked of the page')

                    # K: the last capable tab leaves while a sync is armed --
                    # no uplink can come, so the disconnect resolves it.
                    print('K: disconnect while a sync is armed')
                    await ws2.send_str('Scap')
                    for _ in range(100):
                        if await sync_clients() == 1:
                            break
                        await asyncio.sleep(0.05)
                    else:
                        die('capability not counted after Scap')
                    w('\x02Armed para.\n\n\x08sync')
                    got = await collect(q2, 3, 60, want=lambda m: m == '\x08sync')
                    if got[-1] != '\x08sync':
                        die(f'sync not broadcast to a capable page: {got!r}')
                    if await read_event(3):
                        die('byte before the uplink')
                    print('  ok armed (no byte, no uplink)')
                    await ws2.close()
                    for _ in range(100):
                        if await read_event(5) == b'D':
                            break
                        await asyncio.sleep(0.05)
                    else:
                        die('no byte when the last capable tab left')
                    print('  ok armed wait answered on disconnect')
                    pump2.cancel()

                pump_task.cancel()
                try:
                    await pump_task
                except (asyncio.CancelledError, Exception):
                    pass
                print('PASS: all protocol checks')
    finally:
        srv.terminate()
        try:
            out = srv.communicate(timeout=5)[0].decode(errors='replace')
        except subprocess.TimeoutExpired:
            srv.kill()
            out = srv.communicate()[0].decode(errors='replace')
        # -15 is our own SIGTERM (terminate above); any other exit is a bug.
        if srv.returncode not in (0, -15):
            print('--- server output ---')
            print(out[-4000:])
            die(f'server exit {srv.returncode}')
        errs = [l for l in out.splitlines() if '[ERROR]' in l or 'Traceback' in l]
        if errs:
            print('--- server errors ---')
            print('\n'.join(errs))
            die('server logged errors')
        print('server clean')


asyncio.run(main())


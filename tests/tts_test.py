#!/usr/bin/env python3
"""Mocked TTS state-machine tests for the limServer hold/release/speak
architecture: drives the real _fifo_consumer with a fake FIFO queue, a
fake Kokoro, and a fake sounddevice.  Covers: fail-open with audio off,
paragraph-by-paragraph release + speech with pacing (audio on, the
_last_speak_end anchor advancing), /audio off mid-stream and mid-
paragraph (queue backlog released unspoken, in-flight tail stopped),
dead device, not-speakable paragraphs, clean exit (lim sends off; the
state does NOT survive), /audio on mid-turn (displayed-while-off text
not spoken), the prefetch (voice.py's non-blocking play: the next
paragraph's synthesis runs while the current audio plays, one Kokoro
run in flight, MIN_GAP gaps, gap-free oversized paragraphs), and turn
preemption (a new prompt never waits for the previous turn's audio)."""
import asyncio
import sys
import time

sys.path.insert(0, '/home/ai/lim')
import limServer as ls

ls.MIN_GAP = 0.02            # fast pacing
ls.TTS_PLAY_FAIL_LIMIT = 3   # fast dead-device trip


# --- fakes ---------------------------------------------------------------

class FakeKokoro:
    def __init__(self):
        self.calls = []      # (t, text)
    def create(self, text, voice, speed, lang):
        self.calls.append((time.monotonic(), text))
        return [0.1] * 200, 20000   # 0.01 s of "audio"


class SlowKokoro:
    """create() blocks on the executor thread (like the real model) and
    records its start/end window and the max number of concurrent
    create() calls (the at-most-one-ORT-run invariant)."""
    def __init__(self, delay=0.3, dur=1.0, sr=20000):
        self.delay = delay
        self.dur = dur
        self.sr = sr
        self.window = []    # (t0, t1, text)
        self.concurrent = 0
        self.max_concurrent = 0
    def create(self, text, voice, speed, lang):
        t0 = time.monotonic()
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        time.sleep(self.delay)
        self.concurrent -= 1
        self.window.append((t0, time.monotonic(), text))
        return [0.1] * int(self.dur * self.sr), self.sr


class FakeSD:
    def __init__(self):
        self.dead = False
        self.plays = []      # (t_mono, t_wall, duration)
        self.stops = 0
    def play(self, samples, sr, blocking=False):
        if self.dead:
            raise OSError('no device')
        self.plays.append((time.monotonic(), time.time(), len(samples) / sr))
    def stop(self):
        self.stops += 1


kokoro = FakeKokoro()
sd = FakeSD()
ls._tts = kokoro
ls._tts_load_attempted = True   # short-circuit _ensure_tts (keep the fakes)
ls._sd = sd

broadcasts = []                 # (t, seg, payload)
def _record_broadcast(seg, payload=''):
    broadcasts.append((time.monotonic(), seg, payload))
ls._broadcast = _record_broadcast

# Speed up only the long (>= 1 s) sleeps: the dead-device 2 s retries.
_real_sleep = asyncio.sleep
async def _fast_sleep(t):
    await _real_sleep(0.02 if t >= 1 else t)
asyncio.sleep = _fast_sleep


# --- harness -------------------------------------------------------------

def reset():
    kokoro.calls.clear()
    sd.plays.clear()
    sd.stops = 0
    sd.dead = False
    broadcasts.clear()
    ls._tts = kokoro
    ls._tts_load_attempted = True
    ls._hold.clear()
    ls._preempt = False
    ls.TTS_MAX_CHARS = 1000
    ls._audio_on = False
    ls._tts_broken = False
    ls._tts_play_fails = 0
    ls._last_speak_end = 0.0
    ls._pending_type = None


async def wait_until(cond, what, timeout=10.0):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise AssertionError('timeout waiting for: ' + what)
        await _real_sleep(0.005)


def llm_broadcasts():
    return [b[2] for b in broadcasts if b[1] == '\x02']


def broadcast_index(seg, payload=None):
    for i, b in enumerate(broadcasts):
        if b[1] == seg and (payload is None or b[2] == payload):
            return i
    return -1


async def scenario(name, body):
    reset()
    q = asyncio.Queue()
    consumer = asyncio.ensure_future(ls._fifo_consumer(q))
    try:
        await body(q)
    finally:
        consumer.cancel()
        try:
            await consumer
        except BaseException:
            pass
    print(name + ': OK')


# --- scenarios -----------------------------------------------------------

async def s1_off_fail_open(q):
    # Audio off: the held text is released verbatim, unspoken.
    q.put_nowait('\x02' + 'alpha\n\nbeta\n\ngamma')
    await wait_until(lambda: ls._hold == [] and len(llm_broadcasts()) == 1,
                     'fail-open release')
    assert llm_broadcasts() == ['alpha\n\nbeta\n\ngamma'], llm_broadcasts()
    assert kokoro.calls == [] and sd.plays == [], 'nothing may be spoken'


async def s2_on_paced(q):
    # Audio on: released paragraph-by-paragraph, each spoken in order
    # with pacing; the display runs one paragraph ahead of the audio.
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'para one here\n\npara two here\n\npara three here\n\n')
    await wait_until(lambda: len(kokoro.calls) == 3 and len(sd.plays) == 3,
                     'three paragraphs spoken')
    assert [c[1] for c in kokoro.calls] == \
        ['para one here', 'para two here', 'para three here'], kokoro.calls
    # Pacing: each playback starts no earlier than previous end + MIN_GAP.
    for i in range(1, len(sd.plays)):
        prev_end = sd.plays[i - 1][0] + sd.plays[i - 1][2]
        assert sd.plays[i][0] >= prev_end + ls.MIN_GAP - 0.005, sd.plays
    # Pacing anchor: _last_speak_end advanced to the last playback's
    # start + its duration (the next play is held to it + MIN_GAP).
    assert abs(ls._last_speak_end - (sd.plays[-1][1] + sd.plays[-1][2])) < 0.02, \
        ls._last_speak_end
    # Display: paragraphs released in order; para N+1 only once para N's
    # audio has started (one ahead, never racing ahead).
    lb = [b for b in broadcasts if b[1] == '\x02']
    assert [b[2] for b in lb] == \
        ['para one here\n\n', 'para two here\n\n', 'para three here\n\n'], lb
    assert lb[0][0] <= sd.plays[0][0] + 0.005, 'first para must show first'
    for i in range(1, len(lb)):
        assert lb[i][0] >= sd.plays[i - 1][0] - 0.005, 'display raced audio'


async def s3_off_mid_stream(q):
    # /audio off while an open paragraph is held: the rest is released
    # unspoken, no further synthesis.
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'p1\n\np2-open')
    await wait_until(lambda: len(kokoro.calls) == 1
                     and ls._hold == [['\x02', 'p2-open']],
                     'p1 spoken, p2-open held, consumer idle')
    q.put_nowait('\x08off')
    await wait_until(lambda: not ls._audio_on and ls._hold == [],
                     'off processed, hold flushed')
    await _real_sleep(0.05)
    assert len(kokoro.calls) == 1, 'no further synthesis after off'
    assert 'p2-open' in llm_broadcasts(), 'held text released verbatim'
    assert sd.stops >= 1, 'current playback stopped'


async def s4_dead_device(q):
    # Dead device: TTS_PLAY_FAIL_LIMIT failed playbacks -> _tts_broken,
    # the rest released unspoken (text-only); /audio on retries.
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    sd.dead = True
    q.put_nowait('\x02' + 'dead one\n\ndead two\n\n')
    await wait_until(lambda: ls._tts_broken and ls._hold == [],
                     'broken + hold released')
    await _real_sleep(0.05)
    assert [c[1] for c in kokoro.calls] == ['dead one'], kokoro.calls
    assert 'dead two\n\n' in llm_broadcasts(), 'rest released unspoken'
    assert sd.plays == [], 'no successful playback'
    # /audio on retries: broken cleared, device recovered -> speaks again.
    sd.dead = False
    q.put_nowait('\x08on')
    await wait_until(lambda: not ls._tts_broken and ls._tts_play_fails == 0,
                     'broken cleared')
    q.put_nowait('\x02' + 'back alive\n\n')
    await wait_until(lambda: len(kokoro.calls) == 2 and sd.plays,
                     'recovery speaks')
    assert kokoro.calls[1][1] == 'back alive'


async def s5_not_speakable(q):
    # All-code and punctuation-only paragraphs: released, NOT spoken,
    # no crash (the zero-phoneme kokoro_onnx case).
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    code_para = '```python\nprint(1)\n```\n\n'
    punct_para = '... -- ~\n\n'
    q.put_nowait('\x02' + 'speak me\n\n' + code_para + punct_para + 'and me\n\n')
    await wait_until(lambda: len(kokoro.calls) == 2 and len(sd.plays) == 2,
                     'speakable paragraphs spoken')
    assert [c[1] for c in kokoro.calls] == ['speak me', 'and me'], kokoro.calls
    assert llm_broadcasts() == ['speak me\n\n', code_para, punct_para,
                                'and me\n\n'], llm_broadcasts()
    assert len(sd.plays) == 2


async def s6_exit_off(q):
    # Clean exit: lim's atexit signal sends /audio off.  The held text
    # is released unspoken, and the state does NOT survive (audio is
    # per-session: the next chunk stays unspoken until /audio on).
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'ex one\n\nex two-open')
    await wait_until(lambda: len(kokoro.calls) == 1
                     and ls._hold == [['\x02', 'ex two-open']],
                     'ex one spoken, ex two-open held')
    q.put_nowait('\x08off')   # what lim sends at clean exit
    await wait_until(lambda: not ls._audio_on and ls._hold == [],
                     'exit off processed, hold flushed')
    await _real_sleep(0.05)
    assert len(kokoro.calls) == 1, 'exit: nothing new synthesized'
    assert 'ex two-open' in llm_broadcasts(), 'held text released verbatim'
    assert sd.stops >= 1, 'current playback stopped'
    # The state does not survive: the next chunk is released unspoken
    # until /audio on (a new lim session asserts off at startup; the
    # in-session /audio on is the opt-in).
    q.put_nowait('\x02' + 'next session\n\n')
    await wait_until(lambda: ls._hold == []
                     and 'next session\n\n' in llm_broadcasts(),
                     'next chunk released')
    await _real_sleep(0.05)
    assert len(kokoro.calls) == 1, 'next session chunk not spoken'
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on again')
    q.put_nowait('\x02' + 'spoken again\n\n')
    await wait_until(lambda: len(kokoro.calls) == 2, 'opt-in speaks')
    assert kokoro.calls[1][1] == 'spoken again'


# --- prefetch scenarios (slow Kokoro: real synthesis/playback windows) ---

async def s7_prefetch_overlap(q):
    # voice.py's mechanism: the play is non-blocking and the loop moves
    # on, so N+1's synthesis starts while N's playback is still in
    # progress; at most one Kokoro run in flight; the first paragraph
    # pays its own synthesis time; the inter-paragraph pause is MIN_GAP
    # (the synthesis is hidden under the previous playback).
    slow = SlowKokoro()
    ls._tts = slow
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'first para\n\nsecond para\n\nthird para\n\n')
    await wait_until(lambda: len(slow.window) == 3 and len(sd.plays) == 3,
                     'three paragraphs spoken')
    assert [w[2] for w in slow.window] == \
        ['first para', 'second para', 'third para'], slow.window
    # At most one Kokoro run in flight at any time
    assert slow.max_concurrent == 1, slow.window
    # N+1's synthesis starts while N's playback is still going
    for i in range(1, 3):
        play_start = sd.plays[i - 1][0]
        play_end = play_start + sd.plays[i - 1][2]
        assert slow.window[i][0] >= play_start - 0.005, \
            'synthesis before playback started'
        assert slow.window[i][0] < play_end, 'no overlap: the gap reappeared'
    # First paragraph without a prefetch: p2's synthesis starts only
    # after p1's synthesis finished (p1 paid its own synthesis time)
    assert slow.window[1][0] >= slow.window[0][1] - 0.005, slow.window
    # The inter-paragraph pause is MIN_GAP (the synthesis time is NOT in
    # the gap)
    for i in range(1, 3):
        prev_end = sd.plays[i - 1][0] + sd.plays[i - 1][2]
        assert abs(sd.plays[i][0] - (prev_end + ls.MIN_GAP)) < 0.15, sd.plays


async def s8_hold_boundary(q):
    # A non-LLM segment in the hold: the next LLM paragraph's synthesis
    # is still hidden under the previous playback (the tool segment
    # gates the display, not the audio), released in order, gap MIN_GAP.
    slow = SlowKokoro(delay=0.2, dur=0.4)
    ls._tts = slow
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'boundary one\n\n')
    q.put_nowait('\x03' + 'Tool call\n\n')
    q.put_nowait('\x02' + 'boundary two\n\n')
    await wait_until(lambda: len(slow.window) == 2 and len(sd.plays) == 2,
                     'both paragraphs spoken')
    assert [w[2] for w in slow.window] == \
        ['boundary one', 'boundary two'], slow.window
    assert slow.max_concurrent == 1, slow.window
    # Display order: the tool segment lands between the two paragraphs.
    order = [b[1] for b in broadcasts if b[1] in ('\x02', '\x03')]
    assert order == ['\x02', '\x03', '\x02'], order
    # 'boundary two' synthesized while 'boundary one' was still playing
    first_end = sd.plays[0][0] + sd.plays[0][2]
    assert slow.window[1][0] >= sd.plays[0][0] - 0.005, \
        'boundary paragraph synthesized before the previous play started'
    assert slow.window[1][0] < first_end, \
        'no overlap across the non-LLM segment'
    # The pause is MIN_GAP.
    assert abs(sd.plays[1][0] - (first_end + ls.MIN_GAP)) < 0.15, sd.plays


async def s9_oversized_gap_free(q):
    # A paragraph longer than TTS_MAX_CHARS: every piece's synthesis is
    # hidden under the previous playback (the current piece's own play,
    # or the previous paragraph's), so every gap -- inside the
    # paragraph and across its boundaries -- is MIN_GAP.
    slow = SlowKokoro(delay=0.2, dur=0.4)
    ls._tts = slow
    ls.TTS_MAX_CHARS = 12     # force a multi-chunk paragraph
    long_para = ('word ' * 10).strip()
    n = len(ls._chunks(long_para))
    assert n >= 2, 'test needs a multi-chunk paragraph'
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'seed para\n\n' + long_para + '\n\n' + 'tail para\n\n')
    total = 1 + n + 1
    await wait_until(lambda: len(slow.window) == total and len(sd.plays) == total,
                     'all pieces spoken')
    assert [w[2] for w in slow.window] == \
        ['seed para'] + ls._chunks(long_para) + ['tail para'], slow.window
    assert slow.max_concurrent == 1, slow.window
    # Every synthesis (from the long paragraph's first piece on) runs
    # while the previous playback is still going.
    for i in range(1, total):
        prev_end = sd.plays[i - 1][0] + sd.plays[i - 1][2]
        assert slow.window[i][0] >= sd.plays[i - 1][0] - 0.005, \
            'synthesis before the previous play started'
        assert slow.window[i][0] < prev_end, \
            'synthesis not hidden under the previous playback'
    # Every gap -- inside the long paragraph and across its boundaries --
    # is MIN_GAP.
    for i in range(1, total):
        prev_end = sd.plays[i - 1][0] + sd.plays[i - 1][2]
        assert abs(sd.plays[i][0] - (prev_end + ls.MIN_GAP)) < 0.15, sd.plays


async def s10_off_mid_paragraph(q):
    # /audio off while a multi-piece paragraph is mid-speech, with the
    # LLM backlog queued behind it (the LLM outruns the speech): the
    # in-flight paragraph finishes its pieces, the off then applies at
    # the next paragraph boundary -- the rest of the hold AND of the
    # queue is released verbatim, unspoken, in order; the in-flight
    # tail is stopped; no further synthesis.
    slow = SlowKokoro(delay=0.1, dur=0.3)
    ls._tts = slow
    ls.TTS_MAX_CHARS = 12     # force a multi-piece paragraph
    mid = ('word ' * 6).strip()
    n = len(ls._chunks(mid))
    assert n >= 2, 'test needs a multi-piece paragraph'
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'first para\n\n' + mid + '\n\n' + 'third para\n\n')
    await wait_until(lambda: len(slow.window) == 2 and len(sd.plays) == 2,
                     'mid paragraph mid-speech (piece 1 playing)')
    q.put_nowait('\x02' + 'backlog para\n\n')   # LLM backlog (pre-off text)
    q.put_nowait('\x08off')                     # the user's /audio off
    await wait_until(lambda: not ls._audio_on and ls._hold == []
                     and 'backlog para\n\n' in llm_broadcasts(),
                     'off applied at the paragraph boundary')
    await _real_sleep(0.1)
    assert [w[2] for w in slow.window] == ['first para'] + ls._chunks(mid), \
        'no synthesis past the in-flight paragraph'
    assert len(sd.plays) == 1 + n, 'no playback past the in-flight paragraph'
    assert 'third para\n\n' in llm_broadcasts(), 'hold released verbatim'
    assert sd.stops >= 1, 'in-flight tail stopped (best effort)'


async def s11_on_mid_turn(q):
    # /audio on mid-turn: text that displayed while audio was off is NOT
    # spoken (it was released unspoken; it stays that way); new text is
    # spoken.
    q.put_nowait('\x02' + 'silent one\n\nsilent two\n\n')
    await wait_until(lambda: ls._hold == []
                     and 'silent one\n\nsilent two\n\n' in llm_broadcasts(),
                     'off: released verbatim unspoken')
    assert kokoro.calls == [] and sd.plays == []
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'spoken one\n\n')
    await wait_until(lambda: len(kokoro.calls) == 1, 'new text spoken')
    assert [c[1] for c in kokoro.calls] == ['spoken one'], \
        'displayed-while-off text is not spoken'
    assert len(sd.plays) == 1


async def s12_turn_preempt(q):
    # A new turn starts while the previous turn's speech is in flight
    # (LLM text after a SEG_TURN_END in the queue): the old turn's
    # remainder (hold + queue backlog) is released verbatim, unspoken,
    # the in-flight tail is stopped, and the new turn is spoken as soon
    # as it arrives -- a prompt never waits for the old audio.
    slow = SlowKokoro(delay=0.1, dur=0.3)
    ls._tts = slow
    q.put_nowait('\x08on')
    await wait_until(lambda: ls._audio_on, 'audio on')
    q.put_nowait('\x02' + 'p one\n\np two\n\n')
    await wait_until(lambda: len(slow.window) == 2 and len(sd.plays) == 2,
                     'p two mid-speech')
    q.put_nowait('\x02' + 'old tail\n\n')        # old-turn backlog
    q.put_nowait('\x07')                          # old turn ended
    q.put_nowait('\x02' + 'new turn para\n\n')    # the user's new prompt
    await wait_until(lambda: len(slow.window) == 3 and len(sd.plays) == 3
                     and 'new turn para\n\n' in llm_broadcasts(),
                     'new turn spoken')
    await _real_sleep(0.1)
    assert [w[2] for w in slow.window] == \
        ['p one', 'p two', 'new turn para'], 'old tail not spoken'
    assert llm_broadcasts() == ['p one\n\n', 'p two\n\n', 'old tail\n\n',
                                'new turn para\n\n'], llm_broadcasts()
    ti = broadcast_index('\x07')
    oi = broadcast_index('\x02', 'old tail\n\n')
    ni = broadcast_index('\x02', 'new turn para\n\n')
    assert 0 <= oi < ti < ni, 'display order broken'
    assert sd.stops >= 1, 'in-flight tail stopped (best effort)'


async def run():
    await scenario('(1) audio off: fail-open, verbatim, unspoken', s1_off_fail_open)
    await scenario('(2) audio on: paragraph pacing, one ahead, anchor', s2_on_paced)
    await scenario('(3) /audio off mid-stream: rest unspoken', s3_off_mid_stream)
    await scenario('(4) dead device: broken, fail-open, retry', s4_dead_device)
    await scenario('(5) code/punct paragraphs: released, not spoken', s5_not_speakable)
    await scenario('(6) clean exit (off): unspoken, state does not survive', s6_exit_off)
    await scenario('(7) prefetch: next synth during playback, MIN_GAP gaps', s7_prefetch_overlap)
    await scenario('(8) hold boundary: overlap across a non-LLM segment', s8_hold_boundary)
    await scenario('(9) oversized paragraph: every gap MIN_GAP', s9_oversized_gap_free)
    await scenario('(10) /audio off mid-paragraph + backlog: rest unspoken', s10_off_mid_paragraph)
    await scenario('(11) /audio on mid-turn: off-era text not spoken', s11_on_mid_turn)
    await scenario('(12) new prompt preempts the old turn\'s audio', s12_turn_preempt)
    print('ALL TTS STATE-MACHINE TESTS PASSED')


asyncio.run(run())

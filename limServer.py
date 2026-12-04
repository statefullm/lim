#!/usr/bin/env python3
import asyncio
import contextlib
import os
import re
import secrets
import socket
import time
from pathlib import Path
from aiohttp import web

# Kill ONNX Runtime's vendor telemetry before onnxruntime is imported
# (kokoro-onnx's lazy TTS load imports it on the first /audio on; the
# flag must be in the environment by then, and import-time telemetry
# init is what emits the "Failed to persist telemetry device ID"
# warning).  setdefault so an explicit user choice always wins.
os.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')

# The FIFO and inter-process marker files live in LIM_CONFIG_DIR
# (user-owned, under the user's home) so other local users cannot
# pre-create them (issue 8).
LIM_CONFIG_DIR = os.environ.get('LIM_CONFIG_DIR',
                                os.path.join(os.environ.get('HOME', '/tmp'), '.config', 'lim'))
os.makedirs(LIM_CONFIG_DIR, exist_ok=True)

FIFO_PATH = os.path.join(LIM_CONFIG_DIR, "lim.fifo")

# The server -> lim event FIFO: one byte written when a turn's last
# segment has been released to the browser (see _turn_displayed_notify);
# lim blocks on a read of it to defer the >>> prompt (no polling).  Only
# used while audio is on (lim sends the request only then).
EVENTS_PATH = os.path.join(LIM_CONFIG_DIR, "lim.events")

# Configurable port via environment variable (default: 8765)
LIM_PORT = int(os.environ.get('LIM_PORT', '8765'))

# Viewer-facing settings (LIM_INLINE_LATEX and LIM_THINK_EXPAND, the raw lim
# values), written by lim at session start to
# LIM_CONFIG_DIR/lim.viewer_config -- the single source of truth.  The server
# is persistent, so it must NOT read these from its own environment: the
# server's env is fixed at its (first) startup and goes stale when a later lim
# launches with different values (the bug the config file fixes).  lim, fresh
# from the shell every launch, rewrites the file; the server re-reads it on
# every page/JS load, so a browser reload picks up the current values without
# a server restart.  Defaults below apply only when the file is absent (a
# standalone server with no lim session yet).
VIEWER_CONFIG_PATH = os.path.join(LIM_CONFIG_DIR, "lim.viewer_config")

def read_viewer_config():
    cfg = {'LIM_INLINE_LATEX': '1', 'LIM_THINK_EXPAND': '1'}
    try:
        with open(VIEWER_CONFIG_PATH, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, _, val = line.partition('=')
                cfg[key.strip()] = val.strip()
    except OSError:
        pass  # file absent/unreadable -> defaults
    # Normalize each value to a literal '0'/'1': safe to splice into
    # viewer.js (it can never be anything else, so no script can be injected
    # through it).  Shared by serve_viewer (HTML) and serve_viewer_js (JS) so
    # the two always agree.
    return {k: ('0' if v == '0' else '1') for k, v in cfg.items()}

# Random token: delivered in the page URL's fragment (#token=...), which the
# browser never sends to the server, and required for the /ws upgrade.  It is
# written to LIM_CONFIG_DIR/lim.viewer_url (mode 0640, readable only by lim
# and the sharing user); lim reads it to print the URL and the VS Code
# extension reads it to open the page.  The served page and JS stay token-free,
# so other local users cannot obtain it and cannot connect to /ws (issue 8).
WS_TOKEN = secrets.token_hex(16)
VIEWER_URL_PATH = os.path.join(LIM_CONFIG_DIR, "lim.viewer_url")

def allowed_ws_origins():
    """Origins the viewer page itself can have when it connects to /ws:
    the loopback names and this machine's own name, all on LIM_PORT, plus
    the origin of LIM_VIEWER_URL when set (a custom tunnel local port
    changes the page's origin; lim and the server read the same env var).
    viewer.html is served by this server and connects back to the same
    host (window.location.host), so no other origin is legitimate.
    WebSockets are not covered by CORS, so without this check JavaScript
    on any website the user has open could subscribe to the stream
    through an SSH tunnel."""
    hosts = {'localhost', '127.0.0.1'}
    try:
        name = socket.gethostname()
        hosts.add(name)
        hosts.add(name.split('.')[0])
    except OSError:
        pass
    origins = {'http://' + h + ':' + str(LIM_PORT) for h in hosts}
    m = re.match(r'https?://[^/]+', os.environ.get('LIM_VIEWER_URL', ''))
    if m:
        origins.add(m.group(0))
    return origins

# ---------------------------------------------------------------------------
# Wire format: segment prefixes (mirror output.cc)
# ---------------------------------------------------------------------------
# The FIFO carries one or more segments per write: a one-byte prefix
# followed by content.  Small writes (controls, short segments) are atomic
# at the pipe level, but a large LLM-text write can still be split across
# FIFO reads -- the consumer below carries the pending segment type across
# queue items for exactly that reason.  \x01 (reload), \x07 (turn end)
# and \x09 (turn-displayed request) are bare control signals without
# content.  SEG_AUDIO is a command from lim (payload on/off -- the
# in-session /audio toggle, plus the off that lim asserts at session
# start and clean exit; pause/resume -- the interrupted-turn temporary
# mute and its /continue re-open), handled by the consumer.  The server
# -> browser side carries only the display segments plus the speaker-
# icon state (SEG_AUDIO_STATE, shown while the speech gate is open).
SEG_RELOAD     = '\x01'
SEG_LLM_TEXT   = '\x02'
SEG_TOOL_LABEL = '\x03'
SEG_HTML       = '\x04'
SEG_SPEED      = '\x05'
SEG_THINK      = '\x06'
SEG_TURN_END   = '\x07'
SEG_AUDIO      = '\x08'
SEG_NOTIFY     = '\x09'
# The speaker-icon state, server -> browser ONLY (payload "on"/"off"): a
# control byte LLM text effectively never contains (a newline could, so
# \x0a is out).  Never in the lim -> server FIFO, so it is NOT in
# SEG_PREFIXES (the consumer would split LLM text on every newline).
SEG_AUDIO_STATE = '\x13'
SEG_PREFIXES = (SEG_RELOAD, SEG_LLM_TEXT, SEG_TOOL_LABEL, SEG_HTML,
                SEG_SPEED, SEG_THINK, SEG_TURN_END, SEG_AUDIO, SEG_NOTIFY)

# ---------------------------------------------------------------------------
# Spoken audio (server-side TTS): display paced to speech, at the
# paragraph level
# ---------------------------------------------------------------------------
# voice.py at the paragraph level.  voice.py runs an LLM in a blocking
# loop where print(ready) and speak(ready) for each completed sentence
# happen in the same thread, so display and audio advance in lockstep,
# sentence by sentence.  lim is the same machine one level up: the FIFO
# carries the LLM output as SEG_* segments, and this server's consumer
# HOLDS every segment in arrival order (_hold) and RELEASES them in
# order: non-LLM segments verbatim when reached, SEG_LLM_TEXT
# paragraph-by-paragraph -- split at the blank line, voice.py's sentence
# unit raised to the paragraph (the unit the viewer's progressive
# renderer commits).  Each released paragraph is then spoken directly
# from the held text: clean_for_speech (the server mirror of the
# viewer's textForSpeech, plus voice.py's REPLACE_MAP), then voice.py's
# speak() with lim's voice (af_bella, speed 1.2, en-us): word-boundary
# pieces of at most TTS_MAX_CHARS, each piece synthesized while the
# previous audio still plays (the non-blocking play frees the loop --
# voice.py's prefetch), held to max(now, previous end + MIN_GAP),
# played non-blocking, a dead device retried every 2 s.  The display
# therefore runs on the same paragraph as the audio -- each paragraph
# reaches the browser just before its own audio starts (not during the
# previous one), so the story can no longer be fully written out while
# the voice is on the first sentences.
#
# Fail open (hard constraint): the pacing gate
# (_audio_on and _tts is not None and not _tts_broken) is re-checked at
# every LLM segment; while it is closed the whole hold is released
# immediately, verbatim, unspoken -- on /audio off, and after
# TTS_PLAY_FAIL_LIMIT consecutive failed playbacks (a dead device drops
# the server to text-only; /audio on retries).  A dead audio device must
# never wedge the display.  A punctuation-only or all-code paragraph
# cleans to nothing and is simply released without speech (a zero-phoneme
# piece crashes kokoro_onnx); one bad piece's synthesis failure is
# skipped, not fatal.  The only text that can sit in the hold is an open
# paragraph of a still-streaming run: once the run closes (a later
# segment -- turn end, a tool call -- follows) its remainder is the final
# paragraph, released and spoken like any other (voice.py's end-of-turn
# flush).
#
# A control write can sit in the FIFO queue behind the LLM backlog (the
# LLM outruns the speech), so the release loop scans the queue at every
# paragraph boundary (_pending_signal) and applies the first pending
# control at the boundary, not after the whole backlog: 'off' (lim's
# clean exit sends the same off) closes the gate and releases the rest
# verbatim, unspoken; 'turn' (an LLM-text prefix after a SEG_TURN_END --
# the user typed a new prompt) or 'reload' (a SEG_RELOAD -- /load
# rebuild) preempts the speech: the old turn's remainder, in the hold
# and in the queue, is released verbatim, unspoken, and the new turn is
# spoken as soon as it arrives, so a prompt never waits for the previous
# turn's audio and the conversation stays in sync.  The in-flight
# playback tail is stopped (best effort); at most one paragraph's tail
# is ever cut (the in-flight paragraph's pieces finish, the next
# boundary applies the control).
#
# Audio is per-session: lim asserts off at session start (a fresh
# process silences a server left on by a crashed predecessor) and on
# clean exit, and /audio on is the in-session opt-in.  A server restart
# (reboot, /reset) starts fresh with audio off.  The Kokoro model
# (kokoro_onnx + sounddevice) loads lazily on the first /audio on (a
# couple of seconds; the TTS dependencies are not required at all when
# audio is never used).
# The browser is a pure display: it sends nothing (the old render-chunk
# uplink is gone) and does no TTS of its own; the only audio-related
# downlink is the speaker-icon state (SEG_AUDIO_STATE, shown while the
# speech gate is open), and the lim -> server SEG_AUDIO command is
# consumed by the FIFO consumer (no console status lines: the icon in
# the browser's status bar carries the state).
#
# The prefetch is voice.py's own mechanism, at the paragraph level:
# the play is non-blocking and the speak loop moves on right away, so
# the next paragraph's pieces are synthesized while the current audio
# is still playing.  The pacing line (delay = _last_speak_end +
# MIN_GAP - now, voice.py's) is a floor: the inter-paragraph pause is
# MIN_GAP whenever the next piece's synthesis finishes before the
# previous playback ends + MIN_GAP, else the synthesis excess --
# MIN_GAP enforces the natural pause only when needed.  The consumer
# is the single task that speaks, so at most one Kokoro run is in
# flight at any moment.  The display is unaffected (on the same
# paragraph as the audio); an off (or a turn/reload preemption)
# releases the held remainder unspoken.
TTS_MODEL_PATH = os.environ.get('LIM_TTS_MODEL',
                                os.path.join(os.environ.get('HOME', '/tmp'), 'kokoro-v1.0.onnx'))
TTS_VOICES_PATH = os.environ.get('LIM_TTS_VOICES',
                                 os.path.join(os.environ.get('HOME', '/tmp'), 'voices-v1.0.bin'))
TTS_VOICE = os.environ.get('LIM_VOICE', 'af_bella')  # fallback; refreshed per /audio on
TTS_SPEED = 1.2       # voice.py: kokoro.create(..., speed=1.2, lang="en-us")
TTS_LANG = 'en-us'    # voice.py


def _tts_voice():
    """The voice the current lim session selected.  The server is
    persistent and its own env is stale, so lim writes LIM_VOICE into
    lim.viewer_config at startup (the same channel as LIM_INLINE_LATEX);
    read here verbatim -- NOT via read_viewer_config, whose 0/1
    normalization is the JS-splice contract for boolean flags, not a
    voice name.  Falls back to the server's env, then the default."""
    try:
        with open(VIEWER_CONFIG_PATH, 'r') as f:
            for line in f:
                if line.startswith('LIM_VOICE='):
                    v = line.partition('=')[2].strip()
                    if v:
                        return v
    except OSError:
        pass
    return os.environ.get('LIM_VOICE', 'af_bella')
# The release/speech unit is the paragraph (the blank-line unit the
# viewer's progressive renderer commits): typical paragraphs are a
# single Kokoro synthesis, so MIN_GAP lands at paragraph breaks (where
# the reader's eye also pauses).  A paragraph is cut into word-boundary
# pieces of at most TTS_MAX_CHARS only when oversized -- the
# paragraph-level analog of voice.py's 200-char sentence pieces: it
# bounds one synthesis's latency and the dead-device failure-retry
# window for monster paragraphs.
TTS_MAX_CHARS = int(os.environ.get('LIM_TTS_MAX_CHARS', '1000'))
MIN_GAP = 0.5         # voice.py: minimum seconds between playback chunks
TTS_PLAY_FAIL_LIMIT = 10  # consecutive failed playbacks before dropping to text-only

# voice.py's pronunciation map, applied to the held paragraph text
# (clean_for_speech).
REPLACE_MAP = {
    "...": "; ",
    " - ": ", ",
    "~": ", ",
    "*": ", ",
    "Hmm": "Well",
    "Hmmm": "Well",
    "hmm": "Well",
    "hmmm": "Well",
    "Mmm": "Yum",
    "Mmmm": "Yum",
}


@contextlib.contextmanager
def _silenced_stderr():
    """Temporarily redirect fd 2 to /dev/null.
    PortAudio/ALSA print C-level error messages straight to stderr whenever
    playback fails on a dead device; redirecting the fd is the only way to
    keep that noise out of the terminal."""
    saved_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull)


# The think-tag literals, assembled from pieces so this file never embeds
# the raw tag sequences (edit tooling treats them as reserved tokens and
# strips them from file content).
_THINK_OPEN = '<' + 'think' + '>'
_THINK_CLOSE = '<' + '/' + 'think' + '>'
_THINK_RE = re.compile(re.escape(_THINK_OPEN) + '.*?' + re.escape(_THINK_CLOSE), re.DOTALL)


def clean_for_speech(text: str) -> str:
    """Make held LLM text speakable: the Python mirror of the viewer's
    textForSpeech (viewer.js -- keep the two in step) applied to the raw
    sentinel-bearing stream text, plus voice.py's pronunciation map.
    In order: drop think blocks (defensive -- lim routes think content
    to the SEG_THINK stream); strip fenced code, keep inline-code
    content; drop the math $ delimiters and keep the content (so $N$
    and $$...$$ are spoken as written); strip the stream's escape
    sentinels; reduce links to their label; unescape &amp;; strip the
    markdown markers; apply REPLACE_MAP; collapse whitespace.  Returns
    '' when the text is all code/sentinels (not speakable)."""
    text = _THINK_RE.sub('', text)
    text = re.sub(r'```[\s\S]*?(?:```|$)', ' ', text)            # fenced code
    text = re.sub(r'`([^`\n]*)`', r'\1', text)                   # inline code: keep content
    text = re.sub(r'\$\$([\s\S]*?)(?:\$\$|$)', r'\1', text)      # display math: drop the $ delimiters, keep the content
    text = re.sub(r'\$([^$\n]+)\$', r'\1', text)                 # inline math: drop the $ delimiters, keep the content
    text = re.sub(r'%\\?(?:lt|gt|mth_\d+|codeB?_\d+)%', ' ', text)  # stream sentinels
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)         # links -> label
    text = text.replace('&amp;', '&')
    text = re.sub(r'[*_#>|~]+', ' ', text)                       # emphasis, headers, lists
    for old, new in REPLACE_MAP.items():
        text = text.replace(old, new)
    return re.sub(r'\s+', ' ', text).strip()


# --- TTS engine state ---
# The consumer is the single event-loop task that reads the FIFO, holds
# the segments, and releases + speaks them, so everything here is
# serialized by the loop; voice.py's audio_lock exists only to serialize
# speak() calls, which are already serial here.
_tts = None             # Kokoro instance (lazy-loaded on first /audio on)
_tts_load_attempted = False
_audio_on = False       # /audio on received and the TTS model loaded
_paused = False         # temporary mute (lim's interrupted turn): the
                        # unspoken hold is KEPT, to be spoken on a
                        # 'resume' (/continue) before the new text
_prefetched_para = None  # the next paragraph, synthesized (prefetched)
                         # while the previous audio plays (released to the
                         # browser at its first playback); if its audio is
                         # still playing at a pause it is stopped and pushed
                         # back to the front of the hold (marked released) so
                         # the resume re-speaks it
_last_speak_end = 0.0   # when the current playback ends (voice.py)
_sd = None              # sounddevice module (lazy-loaded with the model)
_tts_broken = False     # device failed repeatedly: text-only until /audio on
_tts_play_fails = 0     # consecutive failed playbacks (reset on a success)

# The hold: every parsed segment, in arrival order, until released
# (see the TTS design note above).  LLM-text runs are merged on append,
# so a run is one item no matter how many FIFO chunks it arrived in.
# An item is [seg_type, payload, released]: released marks text that is
# already in the browser (the pause-held prefetched paragraph, pushed
# back on pause) -- it is never re-broadcast.
_hold = []               # ordered [seg_type, payload, released] triples
# Set while the release loop drains the remainder of a preempted turn
# verbatim, unspoken (a new turn -- LLM text after a SEG_TURN_END -- or a
# reload arrived while the speech was in flight); cleared on the
# SEG_TURN_END / SEG_RELOAD pair that opens the new turn.
_preempt = False

# Consumer state: the segment type carried across queue items, since a FIFO
# read can split a prefix+content write (see _split_segments).
_pending_type = None


def _chunks(text):
    """Word-boundary pieces of at most TTS_MAX_CHARS -- voice.py's
    max_chars chunking raised to the paragraph level (a typical
    paragraph is a single piece; the cut bounds one synthesis's latency
    for monster paragraphs)."""
    pieces = []
    start = 0
    while start < len(text):
        end = start + TTS_MAX_CHARS
        if end >= len(text):
            pieces.append(text[start:])
            break
        pos = text.rfind(' ', start, end)
        if pos == -1:
            pos = end
        pieces.append(text[start:pos])
        start = pos + 1
    return pieces


async def _pace():
    """Hold until max(now, previous playback end + MIN_GAP) --
    voice.py's last_speak_end + min_gap pacing."""
    delay = _last_speak_end + MIN_GAP - time.time()
    if delay > 0:
        await asyncio.sleep(delay)


def _broadcast(seg_type, payload=''):
    """Send one segment (prefix + payload) to all connected browsers,
    keeping the wire format the viewer expects.  Called from the consumer
    (event-loop thread); the send is scheduled, not awaited (mirrors the
    reader's old ensure_future pattern)."""
    if not clients:
        return
    data = seg_type + payload
    for client in list(clients):
        try:
            asyncio.ensure_future(client.send_str(data))
        except Exception as e:
            print(f"[WARNING] Send failed for a client: {e}")


def _broadcast_audio_state():
    """The browser's speaker icon (status bar): shown only while the
    speech gate is open (paused and off both hide it).  Replayed to
    late-connecting browsers via _last_audio_state."""
    global _last_audio_state
    _last_audio_state = 'on' if _audio_on else 'off'
    _broadcast(SEG_AUDIO_STATE, _last_audio_state)


async def _ensure_tts(loop):
    """Lazily load sounddevice + Kokoro on the first /audio on (model load
    takes a couple of seconds; not paid at server startup, and the TTS
    dependencies are not required at all when audio is never used).
    Returns True when speaking is possible."""
    global _tts, _tts_load_attempted, _sd
    if _tts_load_attempted:
        return _tts is not None
    _tts_load_attempted = True

    def _load():
        global _sd
        import sounddevice as sd
        _sd = sd
        from kokoro_onnx import Kokoro
        return Kokoro(TTS_MODEL_PATH, TTS_VOICES_PATH)

    try:
        _tts = await loop.run_in_executor(None, _load)
        return True
    except Exception as e:
        print(f"[TTS] Could not load the TTS model: {e}")
        _tts = None
        return False


async def _play_piece(samples, sr):
    """Start one piece's non-blocking playback (voice.py's dead-device
    retry loop, bounded): while the device is gone the same piece is
    retried every 2 s; after TTS_PLAY_FAIL_LIMIT consecutive failed
    playbacks _tts_broken is set and the server drops to text-only
    (/audio on retries).  A successful play sets _last_speak_end, the
    pacing anchor (voice.py's last_speak_end)."""
    global _last_speak_end, _tts_broken, _tts_play_fails
    while True:
        if not _audio_on:
            return          # /audio off: cancel pending playback
        try:
            # stderr is redirected while the device may be dead,
            # so PortAudio/ALSA cannot spam the terminal.
            with _silenced_stderr():
                _sd.play(samples, sr, blocking=False)
            _last_speak_end = time.time() + len(samples) / sr
            _tts_play_fails = 0
            return
        except Exception:
            # Device unavailable (e.g. Bluetooth out of range): wait
            # 2 s and retry this same piece, up to TTS_PLAY_FAIL_LIMIT
            # times, then give up on audio rather than wedging the
            # display (the fail-open gate releases the held rest).
            _tts_play_fails += 1
            if _tts_play_fails >= TTS_PLAY_FAIL_LIMIT:
                _tts_broken = True
                print(f"[TTS] Audio device unavailable after "
                      f"{TTS_PLAY_FAIL_LIMIT} failed playbacks; "
                      f"continuing without audio (/audio on retries).")
                return
            await asyncio.sleep(2)


async def _speak_paragraph(para, loop, released=False):
    """Speak one released paragraph (voice.py's speak(), at the
    paragraph level): clean it, cut it into word-boundary pieces of at
    most TTS_MAX_CHARS (voice.py's max_chars, raised to the paragraph
    level -- a typical paragraph is a single piece, the cut bounds one
    synthesis's latency for monster paragraphs), and speak the pieces
    in order, each: synthesized (while the previous audio still plays
    -- the non-blocking play freed the loop; that is the prefetch, so
    the first piece pays no synthesis time in the inter-paragraph
    pause, the first paragraph excepted), held to
    max(now, previous end + MIN_GAP) (voice.py's delay line -- a floor,
    MIN_GAP only when needed), played non-blocking.  The paragraph is
    released to the browser just before its first playback starts (the
    display runs on the same paragraph as the audio, not one ahead); a
    paragraph that ends up unspoken (not speakable, failed synthesis,
    or the gate closed before playback) is released immediately instead
    (fail open: never withhold text that will not be spoken).  The gate
    is re-checked per piece, so /audio off (or a broken device) stops
    the rest in flight (the pacing gate's fail-open releases the held
    remainder).  Not speakable (empty after cleaning) and
    non-alphanumeric pieces (zero phonemes crash kokoro_onnx) are
    skipped: no speech, no wedge.  One bad piece's synthesis failure is
    skipped, not fatal (voice.py's speak() runs unguarded and dies --
    lim keeps going).  `released` marks the pause-held prefetched
    paragraph on its resume re-speak: it is already in the browser, so
    it is never broadcast again."""
    global _prefetched_para
    text = clean_for_speech(para)
    if not text:
        if not released:
            _broadcast(SEG_LLM_TEXT, para)   # not speakable: release it now
        return
    played = False
    for piece in _chunks(text):
        if not (_audio_on and not _tts_broken):
            break           # gate closed: the post-loop line releases it
        # Non-alphanumeric pieces (a lone ellipsis or dash) phonemize to
        # nothing and crash kokoro_onnx's empty concatenate -- skip them.
        if not any(c.isalnum() for c in piece):
            continue
        try:
            samples, sr = await loop.run_in_executor(
                None, _tts.create, piece, TTS_VOICE, TTS_SPEED, TTS_LANG)
        except Exception as e:
            # One bad piece must not kill the rest of the paragraph.
            print(f"[TTS] Synthesis failed, piece skipped: {e}")
            continue
        if samples is None or len(samples) == 0:
            continue        # nothing to play for this piece
        await _pace()
        if not played:
            # The display runs on the same paragraph as the audio: the
            # text reaches the browser just before its first playback
            # starts (the audio pacing itself is untouched).  A
            # pause-held paragraph (released) is already in the browser.
            if not released:
                _broadcast(SEG_LLM_TEXT, para)
            played = True
            _prefetched_para = para
        await _play_piece(samples, sr)
    if not played and not released:
        _broadcast(SEG_LLM_TEXT, para)   # unspoken: release it, fail open


def _hold_append(seg_type, payload):
    """Append a parsed segment to the hold, merging a SEG_LLM_TEXT
    continuation into the open run (a FIFO read can split one run across
    queue items; _split_segments re-issues the continuation as LLM text
    via the pending type).  A released (pause-held) item never merges:
    new text is a new run after it."""
    if (seg_type == SEG_LLM_TEXT and _hold
            and _hold[-1][0] == SEG_LLM_TEXT and not _hold[-1][2]):
        _hold[-1][1] += payload
    else:
        _hold.append([seg_type, payload, False])


def _flush_hold():
    """Fail-open release: broadcast everything held, verbatim, in order,
    unspoken, and empty the hold (released items are already in the
    browser and are skipped).  Used on /audio off and lim exit."""
    for seg_type, payload, released in _hold:
        if not released:
            _broadcast(seg_type, payload)
    _hold.clear()


def _pending_signal(queue):
    """The first pending control in the FIFO queue that should take
    effect at the next paragraph boundary, in queue order: 'off' (a
    /audio off write -- lim's clean exit sends the same), 'pause' (a
    temporary mute -- lim's interrupted-turn write), 'reload' (a
    SEG_RELOAD write -- the /load rebuild), or 'turn' (an LLM-text
    prefix after a SEG_TURN_END -- the user typed a new prompt).  The
    LLM outruns the speech, so a control sits in the queue behind
    generated text; applying it at the boundary (instead of after the
    whole backlog) is what keeps the conversation in sync.  Items are
    drained and re-queued in order (no await in between, so nothing can
    interleave on the single-threaded loop).  A spurious control byte in
    LLM text would have to form a literal off/reload/turn-end+text
    sequence to trip this -- the same trust the segment protocol itself
    rests on."""
    seen_end = False
    for _ in range(queue.qsize()):
        item = queue.get_nowait()
        i_off = item.find('\x08off')
        i_pause = item.find('\x08pause')
        i_reload = item.find('\x01')
        i_turn = -1
        i_end = item.rfind('\x07')
        if i_end >= 0:
            seen_end = True
            tail = item[i_end + 1:]
            if '\x02' in tail:
                i_turn = i_end + 1 + tail.index('\x02')
        elif seen_end and '\x02' in item:
            i_turn = item.index('\x02')
        best, best_sig = -1, None
        for name, pos in (('off', i_off), ('pause', i_pause),
                          ('reload', i_reload), ('turn', i_turn)):
            if pos >= 0 and (best_sig is None or pos < best):
                best, best_sig = pos, name
        if best_sig is not None:
            queue.put_nowait(item)
            return best_sig
        queue.put_nowait(item)
    return None


async def _release(queue):
    """Drain the hold in order (the display): non-LLM segments verbatim
    when reached; a SEG_LLM_TEXT run paragraph-by-paragraph -- each
    paragraph is spoken from the held text and released to the browser
    just before its first playback starts, so the display runs on the
    same paragraph as the audio (the voice.py lockstep, at the
    paragraph level).  The gate
    (_audio on, model loaded, device not broken) is re-checked at every
    LLM segment: while it is closed the whole run is released verbatim,
    unspoken (fail open -- a dead device or /audio off must never wedge
    the display).  At every paragraph boundary the FIFO queue is scanned
    for a pending control (_pending_signal): an off or a pause applies
    at the boundary instead of after the whole LLM backlog (the pause
    stops the prefetched paragraph -- the next one, synthesized over
    the current audio -- and keeps it held for a later resume); a new
    turn or a
    reload preempts the speech (the old turn's remainder is released
    verbatim, unspoken -- _preempt -- and the new turn is spoken as
    soon as it arrives).  An LLM run with no blank line holds an open
    paragraph: while the run is still streaming (nothing held behind it)
    the release waits for more text; once the run is closed (a later
    segment -- turn end, a tool call -- follows) its remainder is the
    final paragraph, released and spoken like any other (voice.py's
    end-of-turn flush)."""
    global _preempt
    loop = asyncio.get_running_loop()
    while _hold:
        if _paused and _hold[0][0] == SEG_LLM_TEXT:
            return          # paused: keep the unspoken remainder
        seg_type, payload, released = _hold[0]
        if seg_type != SEG_LLM_TEXT:
            _broadcast(seg_type, payload)
            _hold.pop(0)
            continue
        if not (_audio_on and _tts is not None and not _tts_broken):
            # Gate closed: release the whole run, verbatim, unspoken.
            # A released (pause-held) paragraph is already in the
            # browser.
            if not released:
                _broadcast(seg_type, payload)
            _hold.pop(0)
            continue
        if _preempt:
            # Preempted turn: the remainder is released verbatim,
            # unspoken; the new turn (after the turn end / reload) is
            # spoken as usual.  A released (pause-held) paragraph is
            # already in the browser.
            if not released:
                _broadcast(seg_type, payload)
            _hold.pop(0)
            continue
        sig = _pending_signal(queue)
        if sig == 'off':
            _audio_off()
            return
        if sig == 'pause':
            _apply_pause()
            return
        if sig in ('turn', 'reload'):
            # A new turn (or a /load rebuild) is queued: stop this
            # turn's speech (the in-flight tail included, best effort)
            # and release the remainder verbatim, unspoken.
            _preempt = True
            if _sd is not None:
                with contextlib.suppress(Exception), _silenced_stderr():
                    _sd.stop()
            continue
        br = payload.find('\n\n')
        if br < 0 and len(_hold) == 1:
            return          # open paragraph, run still streaming: wait
        para = payload if br < 0 else payload[:br + 2]
        rest = payload[br + 2:] if br >= 0 else ''
        if rest:
            _hold[0][1] = rest
        else:
            _hold.pop(0)
        # _speak_paragraph releases para to the browser itself: just
        # before its first playback starts (speakable), or immediately
        # (unspoken -- fail open); a released (pause-held) paragraph is
        # re-spoken without re-broadcasting.
        await _speak_paragraph(para, loop, released)


def _apply_pause():
    """The temporary mute (lim's interrupted audio turn): close the
    gate and KEEP the unspoken remainder held -- a later 'resume' (a
    /continue) reopens the gate and speaks it before the new text, so
    the speech picks up where it stopped.  The prefetched paragraph
    (the next one -- synthesized over the previous paragraph's audio,
    its first playback just started when the pause lands) is stopped
    and pushed back to the front of the hold, marked released: it is
    out of the hold but already in the browser, so the resume re-speaks
    it from the start without re-broadcasting it.  A paragraph whose
    audio has already ended is fully heard and is not held.
    Idempotent."""
    global _audio_on, _paused, _prefetched_para
    if not _audio_on or _paused:
        return
    _paused = True
    _audio_on = False
    if _prefetched_para is not None and time.time() < _last_speak_end:
        if _sd is not None:
            with contextlib.suppress(Exception), _silenced_stderr():
                _sd.stop()
        _hold.insert(0, [SEG_LLM_TEXT, _prefetched_para, True])
    _prefetched_para = None
    _broadcast_audio_state()  # gate closed: the icon hides


def _audio_off():
    """The single /audio off path (fail-open): close the gate, release
    everything held verbatim, unspoken (a paused remainder included),
    and stop the current playback (best effort).  Idempotent: a
    repeated off (e.g. the queued command item after a paragraph-
    boundary pre-apply) is a no-op."""
    global _audio_on, _paused
    if not _audio_on and not _paused:
        return
    _paused = False
    _audio_on = False
    _flush_hold()
    if _sd is not None:
        with contextlib.suppress(Exception), _silenced_stderr():
            _sd.stop()
    _broadcast_audio_state()  # gate closed: the icon hides


async def _on_audio_toggle(payload):
    """SEG_AUDIO handler: the audio-state commands from lim (/audio
    on|off, plus the interrupted-turn pause and the /continue resume).
    Audio is
    per-session: lim asserts off at session start and on clean exit
    (which sends this same off), and /audio on is the in-session
    opt-in; a server restart (reboot, /reset) starts fresh with audio
    off.  'pause' is lim's temporary mute on an interrupted turn: the
    unspoken remainder stays held.  'resume' (a /continue) reopens the
    gate without releasing it, so that remainder is spoken before the
    new text; an explicit 'on' or 'off' instead re-syncs (the paused
    remainder is released unspoken, like any other held text)."""
    global _audio_on, _tts_broken, _tts_play_fails, TTS_VOICE, _paused
    loop = asyncio.get_running_loop()
    if payload == 'on':
        # (Re)enable: clear any broken state so a recovered device speaks
        # again without an off/on cycle (if it is still dead it will just
        # trip the fail limit and drop back to text-only again).
        _tts_broken = False
        _tts_play_fails = 0
        if _paused:
            # Explicit toggle: re-sync to the fresh turn -- the paused
            # remainder is released unspoken (the display catches up),
            # not re-spoken.
            _paused = False
            _audio_on = False
            _flush_hold()
        if not _audio_on:
            # The current session's voice: a new lim may have picked a
            # different one, and the model may still be loaded from an
            # earlier session.
            TTS_VOICE = _tts_voice()
            if await _ensure_tts(loop):
                _audio_on = True
                _broadcast_audio_state()  # the icon appears
            else:
                _broadcast(SEG_HTML,
                           '<div style="margin:12px 0;padding:10px 15px;'
                           'background-color:#3a1e1e;border-left:4px solid #f48771;'
                           'border-radius:6px;color:#f48771;">'
                           'Audio unavailable: the TTS model or its Python '
                           'dependencies (kokoro-onnx, sounddevice) could not '
                           'be loaded by limServer. '
                           'Check the server output for details.</div>')
    elif payload == 'resume':
        # A /continue after an interrupted turn: reopen the gate and
        # KEEP the held remainder -- the next _release speaks it before
        # the new text, so the speech picks up where it stopped.
        # No-op when the gate is already open (a /continue on a normal
        # turn has nothing to resume).
        if _audio_on and not _paused:
            return
        _tts_broken = False
        _tts_play_fails = 0
        TTS_VOICE = _tts_voice()
        if await _ensure_tts(loop):
            _paused = False
            _audio_on = True
            _broadcast_audio_state()  # the icon appears
    elif payload == 'pause':
        _apply_pause()
    elif payload == 'off':
        _audio_off()


def _split_segments(text, pending):
    """Split one FIFO chunk into (type, payload) pairs.  `pending` is the
    segment type carried over from the previous chunk: a FIFO read can
    split a prefix+content write, so an untagged head belongs to it (the
    same fallback the viewer applies at a message start).  Bare control
    signals (reload, turn end) emit an empty payload and end the pending
    type; SEG_AUDIO keeps it (the toggle's three-byte payload write is
    atomic, so a real toggle always parses in one chunk; a spurious
    \x08 inside LLM text yields a non-on/off payload the consumer
    ignores).  Returns (pairs, new_pending)."""
    pairs = []
    i, n = 0, len(text)
    last_idx = 0
    while i < n:
        ch = text[i]
        if ch in SEG_PREFIXES:
            if i > last_idx and pending is not None:
                pairs.append((pending, text[last_idx:i]))
            if ch == SEG_TURN_END or ch == SEG_RELOAD or ch == SEG_NOTIFY:
                pairs.append((ch, ''))
                pending = None
            else:
                pending = ch
            last_idx = i + 1
        i += 1
    if last_idx < n and pending is not None:
        pairs.append((pending, text[last_idx:n]))
    return pairs, pending


# The server -> lim event FIFO fd (lim.events, O_WRONLY): one byte per
# turn-displayed reply (see _turn_displayed_notify).
_events_fd = None


def _turn_displayed_notify():
    """SEG_NOTIFY (from lim) dequeued: the request rides the main FIFO
    behind the turn's last segment, and this consumer processes items in
    order, so by now the whole turn has been released to the browser.
    Write one byte on the event FIFO to wake lim's blocking read (which
    defers the >>> prompt until the browser has the whole turn)."""
    if _events_fd is None:
        return
    try:
        os.write(_events_fd, b'D')
    except OSError:
        pass  # lim is gone (no read end): nothing to notify


async def _fifo_consumer(queue):
    """Single consumer of the FIFO stream: parses the SEG_* segments in
    order.  The SEG_AUDIO command is handled here (off fails open, see
    the TTS note); a SEG_NOTIFY writes the turn-displayed event (the
    whole turn is released by the time it is dequeued); every other
    segment is appended to the hold, and the release then drains it in
    order -- non-LLM segments verbatim, LLM text paragraph-by-paragraph
    with each paragraph spoken and released to the browser just before
    its first playback starts, so the display runs on the same
    paragraph as the audio.  A SEG_TURN_END or SEG_RELOAD ends a
    preempted turn (the old turn's remainder was released verbatim,
    unspoken; the new turn is spoken as usual).  A failure in one item
    must not kill the loop: if the consumer dies the FIFO stops draining
    and lim's pipe_write back-pressures generation."""
    global _pending_type, _preempt
    while True:
        text = await queue.get()
        if not text:
            continue
        try:
            pairs, _pending_type = _split_segments(text, _pending_type)
            for seg_type, payload in pairs:
                if seg_type == SEG_AUDIO:
                    if payload in ('on', 'off', 'pause', 'resume'):
                        await _on_audio_toggle(payload)
                    # else: a spurious \x08 inside LLM text (see the
                    # segment protocol) -- ignore it, keep the state.
                elif seg_type == SEG_NOTIFY:
                    _turn_displayed_notify()
                elif seg_type in (SEG_TURN_END, SEG_RELOAD):
                    _preempt = False     # the new turn (or rebuild) begins
                    _hold_append(seg_type, payload)
                    await _release(queue)
                else:
                    _hold_append(seg_type, payload)
                    await _release(queue)
        except Exception as e:
            print(f"[ERROR] FIFO consumer: {e}")


# Keep track of connected browsers
clients = set()

# Buffer the last SEG_SPEED payload for late-connecting browsers.
_last_speed = [""]
# The last speaker-icon state, replayed to late-connecting browsers (the
# server is persistent; a reload mid-session must restore the icon).
_last_audio_state = "off"

# Marker file for browser connection signaling.

BROWSER_READY_PATH = os.path.join(LIM_CONFIG_DIR, "lim.browser_ready")

def _update_browser_ready():
    """Write/remove the browser-ready marker file."""
    try:
        if clients:
            with open(BROWSER_READY_PATH, 'w') as f:
                f.write(str(len(clients)))
        else:
            os.unlink(BROWSER_READY_PATH)
    except FileNotFoundError:
        pass  # File already gone
    except Exception:
        pass  # Best effort; don't crash the server

async def broadcast_llm_stream(queue):
    """Reads from the FIFO and hands the text to the consumer queue.

    Uses loop.add_reader() (epoll on Linux) so we wake up only when
    data is actually available -- no polling, no wasted cycles.  This
    callback stays fast on purpose: it only drains the pipe and
    enqueues, so lim's generation is never back-pressured (the consumer
    holds and releases the stream; its speech pacing absorbs any
    backlog).
    """
    if not os.path.exists(FIFO_PATH):
        os.mkfifo(FIFO_PATH, 0o660)

    # Open non-blocking; add_reader will notify us when readable.
    # O_RDWR: the server itself always holds a write end, so the FIFO can never
    # reach EOF when lim exits -- an at-EOF FIFO is permanently readable and
    # would spin the reader.  Between lim sessions the fd is simply not
    # readable; the next lim's first write wakes it with real data.
    fd = os.open(FIFO_PATH, os.O_RDWR | os.O_NONBLOCK)
    # Best effort (EPERM once aishare has re-owned the node to the sharing
    # user): fix nodes created with a looser mode.  0660 = owner + group,
    # no others.
    try:
        os.fchmod(fd, 0o660)
    except PermissionError:
        pass
    loop = asyncio.get_running_loop()

    def _on_fifo_readable():
        """Called by the event loop whenever the FIFO has data."""
        # Drain everything currently buffered in the pipe; collect the
        # chunks in a list and join once (bytes += per chunk would copy
        # the whole buffer each read, O(total^2/chunk) per wakeup).  The
        # drain ends on EAGAIN, which is the NORMAL stop condition and can
        # follow successful reads -- so the exception handler must not
        # discard the chunks already collected.
        chunks = []
        try:
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except BlockingIOError:
            pass  # No more data right now

        buf = b"".join(chunks)

        if buf:
            text = buf.decode('utf-8', errors='ignore')
            # Always buffer the latest SEG_SPEED (\x05) payload so reconnecting
            # browsers receive the current context position.
            i = text.rfind('\x05')
            if i >= 0:
                e = len(text)
                for s in SEG_PREFIXES:
                    p = text.find(s, i + 1)
                    if 0 <= p < e:
                        e = p
                _last_speed[0] = text[i:e]
            queue.put_nowait(text)

        # Re-arm -- data wakes the reader again as long as any writer (lim, or
        # the server's own O_RDWR fd) holds the FIFO.
        loop.add_reader(fd, _on_fifo_readable)

    loop.add_reader(fd, _on_fifo_readable)

    # Block forever; the server lives as long as the FIFO is open.
    await asyncio.Event().wait()

async def websocket_handler(request):
    """Handles WebSocket connections for LLM streaming.

    Two layers of authentication:
    1. Origin check: a present Origin must be the viewer's own; a website
       the user has open presents a foreign one and is rejected (the browser
       sets Origin automatically, so a page cannot bypass this).  A missing
       Origin is accepted: it only happens off a normal web page (embedded
       browsers, raw clients), and the token below is the barrier there.
    2. Token check: the ?token= query parameter must match the server's
       random token.  The token reaches the browser only in the page URL's
       fragment (#token=...), which the browser never sends to the server,
       and in lim.viewer_url (mode 0640) for lim to print and the VS Code
       extension to open -- so other local users cannot obtain it and
       cannot connect (issue 8).
    """
    origin = request.headers.get('Origin')
    if origin is not None and origin not in allowed_ws_origins():
        print(f"[WARNING] Rejected WebSocket connection from disallowed origin: {origin}")
        return web.Response(status=403, text="Origin not allowed")

    # Require the token: only the viewer page (served with ?token=) knows it.
    token = request.query.get('token', '')
    if not token or token != WS_TOKEN:
        print(f"[WARNING] Rejected WebSocket connection with missing/invalid token from {request.remote}")
        return web.Response(status=403, text="Invalid or missing token")

    ws = web.WebSocketResponse(heartbeat=10)  # Enable ping/pong every 10 seconds to prevent timeout
    await ws.prepare(request)
    clients.add(ws)
    _update_browser_ready()

    # Replay last speed message so late-connecting browsers see context info.
    if _last_speed[0]:
        try:
            await ws.send_str(_last_speed[0])
        except Exception:
            pass

    # Replay the speaker-icon state (the server is persistent; a reload
    # mid-session must restore the icon).
    try:
        await ws.send_str(SEG_AUDIO_STATE + _last_audio_state)
    except Exception:
        pass

    try:
        # The browser is a pure display: it sends nothing (the old
        # render-chunk uplink is gone).  The loop blocks until the
        # connection closes, which drives the finally below.
        async for _ in ws:
            pass
    except Exception as e:
        print(f"[ERROR] WebSocket handler exception: {e}")
        raise
    finally:
        clients.discard(ws)
        _update_browser_ready()

    return ws

async def status_handler(request):
    """HTTP endpoint to check if browser is connected (for main.cc to query)."""
    connected = len(clients) > 0
    return web.json_response({"connected": connected, "clients": len(clients)})

async def serve_viewer(request):
    """Serve viewer.html from the script directory.

    The LIM_INLINE_LATEX flag now lives in viewer.js (see serve_viewer_js),
    but the auto-render <script> line still has to be removed here when LaTeX
    is disabled so it doesn't mangle $HOME etc.  The flag is read from
    lim.viewer_config (one source of truth, written by lim) so it tracks the
    current lim, not this server's stale startup env.
    """
    script_path = Path(__file__).resolve()
    viewer_html_path = script_path.parent / 'viewer.html'

    if not viewer_html_path.exists():
        return web.Response(status=404, text="viewer.html not found")

    with open(viewer_html_path, 'r') as f:
        content = f.read()

    # When LaTeX is disabled, remove auto-render so it doesn't mangle $HOME etc.
    if read_viewer_config()['LIM_INLINE_LATEX'] == '0':
        content = content.replace(
            '    <script defer src="libs/auto-render.min.js"></script>\n',
            '',
        )

    return web.Response(
        text=content,
        content_type='text/html',
        headers={'Cache-Control': 'no-store'},
    )

async def serve_viewer_js(request):
    """Serve viewer.js, injecting the viewer settings.

    The app script was moved out of viewer.html so the page's script-src can
    be 'self' (no 'unsafe-inline').  The LIM_INLINE_LATEX_ENABLED and
    LIM_THINK_EXPAND defaults in the file are overridden here from
    lim.viewer_config (the one source of truth, written by lim) -- read per
    request so a browser reload tracks the current lim, not this server's
    stale startup env.  The /ws token is deliberately not injected here: it
    rides in the page URL's fragment, so the served JS stays token-free
    (issue 8).
    """
    script_path = Path(__file__).resolve()
    viewer_js_path = script_path.parent / 'viewer.js'

    if not viewer_js_path.exists():
        return web.Response(status=404, text="viewer.js not found")

    with open(viewer_js_path, 'r') as f:
        content = f.read()

    # Override the defaults with the current values from lim.viewer_config.
    cfg = read_viewer_config()
    content = content.replace(
        "var LIM_INLINE_LATEX_ENABLED = 1;",
        "var LIM_INLINE_LATEX_ENABLED = " + cfg['LIM_INLINE_LATEX'] + ";",
    )
    content = content.replace(
        "var LIM_THINK_EXPAND = 1;",
        "var LIM_THINK_EXPAND = " + cfg['LIM_THINK_EXPAND'] + ";",
    )

    return web.Response(
        text=content,
        content_type='application/javascript',
        headers={'Cache-Control': 'no-store'},
    )

async def serve_icon(request):
    """Serve the favicon from the config dir.  Both /favicon.png (referenced
    by viewer.html's <link> tag) and /favicon.ico (the browser's default
    probe) return the same file; browsers accept a PNG at the .ico path."""
    icon_path = Path(__file__).resolve().parent / 'favicon.png'
    if not icon_path.exists():
        return web.Response(status=404, text="favicon.png not found")
    return web.FileResponse(str(icon_path), headers={'Cache-Control': 'no-store'})

async def main():
    # Single aiohttp server handling both HTTP and WebSocket
    app = web.Application()
    script_path = Path(__file__).resolve()
    app.router.add_get('/viewer.html', serve_viewer)
    app.router.add_get('/viewer.js', serve_viewer_js)
    app.router.add_get('/favicon.png', serve_icon)
    app.router.add_get('/favicon.ico', serve_icon)
    app.router.add_static('/libs/', str(script_path.parent / 'libs'))
    app.router.add_get('/status', status_handler)
    app.router.add_get('/ws', websocket_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    # Loopback only: the stream carries everything the viewer shows (file
    # contents, shell output, secrets in them).  Remote access goes through
    # an explicit SSH tunnel (ssh -L <port>:localhost:<port> ...), which
    # arrives here as a localhost connection; LAN hosts cannot reach it.
    site = web.TCPSite(runner, '127.0.0.1', LIM_PORT)
    await site.start()

    try:
        # The tokenized viewer URL, written before the ready marker so a
        # reader that waits for the marker (lim) always sees the finished
        # file.  Mode 0640 via chmod (umask-independent): owner + group read,
        # no others -- lim (the ai user) and the sharing user can read it,
        # other local users cannot (issue 8).
        base = os.environ.get('LIM_VIEWER_URL', '')
        if not base:
            base = 'http://localhost:%d/viewer.html' % LIM_PORT
        url_tmp = VIEWER_URL_PATH + '.tmp'
        # Create the temp file at 0640 from the start so it is never
        # world-readable, even for the instant before the chmod below
        # (umask here is 0002, so O_CREAT already yields 0640; the explicit
        # chmod keeps the final mode umask-independent either way).
        fd = os.open(url_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
        with os.fdopen(fd, 'w') as f:
            f.write(base + '#token=' + WS_TOKEN + '\n')
        os.chmod(url_tmp, 0o640)
        os.replace(url_tmp, VIEWER_URL_PATH)
        with open(os.path.join(LIM_CONFIG_DIR, "lim.server_ready"), 'w') as f:
            f.write(str(LIM_PORT))
        with open(os.path.join(LIM_CONFIG_DIR, "lim.server.pid"), 'w') as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    # The event FIFO (lim.events, server -> lim): the turn-displayed
    # reply (see _turn_displayed_notify).  O_RDWR (as with lim.fifo):
    # the server always holds a write end, so the open succeeds at
    # startup even with no reader yet (on Linux an O_WRONLY open of a
    # readerless FIFO fails with ENXIO), and lim's read end only sees
    # EOF when the server dies (fail open to the prompt).  A write with
    # no reader (lim gone) raises EPIPE, which the notify swallows.
    # The fchmod is best effort and kept OUT of the open's try: aishare
    # re-owns the node to the sharing user, and an EPERM there must not
    # discard a working fd (a dead _events_fd swallows every reply and
    # lim's turn-end wait hangs until Ctrl+C).
    global _events_fd
    try:
        if not os.path.exists(EVENTS_PATH):
            os.mkfifo(EVENTS_PATH, 0o660)
        _events_fd = os.open(EVENTS_PATH, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        _events_fd = None
    else:
        try:
            os.fchmod(_events_fd, 0o660)
        except OSError:
            pass

    # The FIFO -> consumer handoff (see _fifo_consumer), started before the
    # reader so nothing can be enqueued before a consumer exists.
    queue = asyncio.Queue()
    asyncio.ensure_future(_fifo_consumer(queue))

    # Run the pipe reader concurrently
    await broadcast_llm_stream(queue)

if __name__ == "__main__":
    asyncio.run(main())

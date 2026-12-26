#ifndef OUTPUT_H
#define OUTPUT_H

#include <string>
#include <cstdarg>
#include <sstream>
#include <iostream>
#include <fstream>

// --- Segment Constants ---
// Segment prefix characters for viewer.html segment-based rendering.
extern const char SEG_LLM_TEXT;  // LLM-generated text (rendered through marked)
extern const char SEG_HTML;      // Any other raw HTML (tool results, user input, dividers)
extern const char SEG_SPEED;     // Speed/context diagnostic for status bar
extern const char SEG_THINK;     // Think/reasoning block content (scrollable box with KaTeX)
extern const char SEG_TURN_END;  // Generation complete signal for viewer
extern const char SEG_AUDIO;     // Audio output toggle (payload "on"/"off")
extern const char SEG_TURN_NOTIFY;  // Server: notify me when this turn is fully displayed

// --- Browser Command Constants ---
// Browser-originated requests (lim.cmds, server -> lim): one byte per
// request, the state spelled out absolutely rather than as a flip, so a
// repeat click or a second tab cannot disagree with the first.
extern const char SEG_AUDIO_CMD_ON;   // the viewer asked for audio on
extern const char SEG_AUDIO_CMD_OFF;  // the viewer asked for audio off

// --- FIFO / Pipe Management ---
extern int pipe_fd;
extern int events_fd;  // server -> lim event FIFO (lim.events), read-only
extern int cmds_fd;    // browser -> lim command FIFO (lim.cmds), O_RDWR
extern const char* FIFO_PATH;

// --- Output Mode Control ---
extern bool g_browser_warning_suppressed;

int get_output_mode();
bool should_output_to_stdout();
bool should_output_to_browser();
bool should_output_think_blocks();

// --- Initialization ---
void init_output_stream();
// (Re)open the event FIFO read end (ENXIO while the server is down);
// returns the fd, or -1.  wait_prompt_ready retries it per wait.
int ensure_events_fd();
// (Re)open the command FIFO, held O_RDWR so a read reports only a request
// byte or EAGAIN whatever the server's lifecycle (see the definition).
// Leftover bytes are dropped at open, so a request left by a previous
// session can never fire in this one.
int ensure_cmds_fd();
// Non-blocking drain of the command FIFO.  Returns "on"/"off" for the most
// recent pending audio request (the last one wins), or "" when none is
// pending.  Never blocks: a request that arrives while lim is busy simply
// waits in the FIFO for the next drain.
std::string poll_audio_request();

// --- Pipe Writing ---
void pipe_write(const char* data, size_t len);

// --- Streaming Functions ---
void stream(const std::string& raw_token);
void stream_html(const std::string& html);
void stream_speed(const std::string& speed_text);
void stream_think(const std::string& text);
void stream_audio(const std::string& state);  // state: "on"/"off"/"pause"/"resume"/"flush"

// Defer the return to the user prompt until the server has caught up:
// send the display-caught-up request (SEG_TURN_NOTIFY), which rides the
// main FIFO behind the item that triggers it (the turn's last segment),
// and block (one poll, no timeout -- woken only by the server's write on
// lim.events, by the SIGINT/SIGTERM interrupt pipe, or by EOF) until the
// server confirms.  By the time the server dequeues the request, that
// item has already been processed -- the whole turn released to the
// browser -- so the prompt lands after it, never on its line.  Called at
// the end of a completed audio turn (with audio off the server releases
// every paragraph immediately, so the wait would be pure latency).
// Ctrl+C/SIGTERM cancel the wait; a dead server fails open to the prompt.
// A stale reply left by a cancelled wait is dropped before the request is
// written, so it can never satisfy this wait.  No-op with browser output
// off.  Returns true when the wait ended on an interrupt (the caller
// decides what, if anything, that cancels -- e.g. the audio tail of a
// completed spoken turn).
bool wait_prompt_ready();
// The mid-turn twin of wait_prompt_ready (LIM_TTS_SYNC): the same handshake
// at a sync point instead of a turn end, so a tool call waits for the
// spoken preamble to reach the page before its output starts.  The request
// is an audio control ("sync"), which the server queues behind whatever it
// still holds -- the open paragraph goes out first -- and answers once the
// browser has displayed everything released so far.  Same wake set, bound,
// and return contract (true when a Ctrl+C ended the wait; the caller decides
// what that cancels -- as at the prompt it does not cancel the turn).  No-op
// with browser output off.
bool wait_display_synced();
// The in-flight twin of wait_prompt_ready: the request (SEG_TURN_NOTIFY)
// is already on the wire -- a wait cancelled by Ctrl+C left it in flight
// behind the held remainder -- so no new one is written (a second one
// would re-arm the server's turn pairing after it has resolved and leave
// a stale backstop reply that could wake a later wait early).  The
// stale-byte drain drops the pause's own resolution byte (after a muted
// turn that is the only byte that can be here -- a genuine display reply
// cannot be in flight while the gate was closed), so it cannot end the
// wait: the poll then waits for the server's re-armed reply, written
// when the re-spoken remainder's last paragraph reaches the browser
// (the server's backstop bounds it).  Same wake set and return contract
// otherwise.
bool wait_prompt_inflight();

// --- Console Output Helpers ---
// Track whether stdout ended with a newline, so callers can ensure clean line breaks.
extern bool g_stdout_ended_with_newline;

template<typename... Args>
void format_and_print(Args&&... args) {
  std::ostringstream oss;
  ((oss << std::forward<Args>(args)), ...);
  std::cout << oss.str();
}

#define message(...) format_and_print(__VA_ARGS__)

template<typename... Args>
void console(Args&&... args) {
  if (should_output_to_stdout())
    ((std::cout << std::forward<Args>(args)), ...);
}

// Special function for think block output - outputs to stdout when enabled (modes 1 and 3).
template<typename... Args>
void console_think(Args&&... args) {
  if (should_output_to_stdout()) {
    std::cout << "\033[0m";  // Reset colors - thinking should NOT be blue
    ((std::cout << std::forward<Args>(args)), ...);
  }
}

static inline void consoleFlush() {
  if (should_output_to_stdout()) std::cout.flush();
}

static inline void consoleThinkFlush() {
  if (should_output_think_blocks()) std::cout.flush();
}

// Ensure stdout cursor is at the start of a new line.
// No-op if stdout already ended with '\n'; prints exactly one '\n' otherwise.
static inline void consoleEnsureNewline() {
  if (should_output_to_stdout() && !g_stdout_ended_with_newline) {
    std::cout << "\n";
    g_stdout_ended_with_newline = true;
    std::cout.flush();
  }
}

// Update the newline-tracking flag after a direct cout write.
static inline void consoleMarkNewline(bool ended_with_nl) {
  g_stdout_ended_with_newline = ended_with_nl;
}

// Strip terminal control characters (security issue 9). Model text and tool
// output can carry C0 control bytes (from fetched web/file/exec content);
// written to the terminal as-is, injected text could emit ANSI/OSC escape
// sequences -- change the window title, add OSC 8 hyperlinks, hide text, or
// set the clipboard on terminals that allow OSC 52. Keep '\n' and '\t'; drop
// every other C0 byte (ESC in particular) and DEL. Bytes >= 0x80 are left
// untouched so UTF-8 multibyte sequences survive (a C0 byte never occurs
// inside one, so this is UTF-8 safe).
inline std::string terminal_safe(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (unsigned char c : in) {
    if (c < 0x20) {
      if (c == '\n' || c == '\t') out.push_back(static_cast<char>(c));
      // else: drop the other C0 controls, including ESC
    } else if (c != 0x7f) {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}
// FIFO stream sanitizer: the wire protocol reuses \x01-\x09 as segment
// prefixes, so model or user text carrying one of those bytes (a tab in
// particular) would split the stream on the server side -- dropping the
// tail after the byte and, for \x09, firing a phantom turn-displayed
// request.  Applied to text CONTENT only (the segment prefixes are
// written by the stream functions themselves, after this runs, and the
// % / \ sentinel escapes are printable, so neither is ever touched):
// \x01-\x09 become spaces, everything else passes through.
inline std::string fifo_safe(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (unsigned char c : in) {
    if (c >= 0x01 && c <= 0x09) out.push_back(' ');
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

// Log escaping: a session log is read to diagnose what the model and its tools
// actually saw, so a control byte has to stay visible rather than vanish --
// terminal_safe drops it, and a log that silently lost one cannot explain why a
// turn went wrong.  Every C0 byte except '\n' and '\t', plus DEL, becomes \xHH
// (lowercase, as od and xxd print them): the byte stays identifiable, its position
// is preserved, and the escape is trivially reversible for a reader comparing a log
// against raw bytes.  As with terminal_safe, bytes >= 0x80 pass through so UTF-8
// survives (a C0 byte never occurs inside a UTF-8 sequence).  Escaping also leaves
// the log inert to read: an embedded ESC shows as \x1b instead of driving whoever
// opens the file in a terminal.
inline std::string log_safe(const std::string& in) {
  static const char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(in.size());
  for (unsigned char c : in) {
    if (c == '\n' || c == '\t') {
      out.push_back(static_cast<char>(c));
    } else if (c < 0x20 || c == 0x7f) {
      out += "\\x";
      out.push_back(hex[c >> 4]);
      out.push_back(hex[c & 0x0f]);
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

// Session log stream (log/<N>, declared as chat_log in main.cc). A log is a
// transcript read for diagnostics, but what it records -- model text, tool results,
// exec output, the \x1e newline encoding of .lim_history -- can carry C0 controls
// that make `file` classify the log as binary and leave a reader seeing nothing.
// Filtering lives here, in the one place every write passes through, using log_safe
// so the byte stays visible as an escape; no call site has to remember it and a new
// writer is covered automatically. Only chat_log is affected: what the model sees
// and what the browser shows go out by other paths, untouched.
class ChatLog {
public:
  void open(const std::string& path, std::ios::openmode mode = std::ios::app) {
    file_.open(path, mode);
  }
  void close() { file_.close(); }
  bool is_open() const { return file_.is_open(); }
  void flush() { if (file_.is_open()) file_.flush(); }

  template<typename T>
  ChatLog& operator<<(const T& value) {
    if (!file_.is_open()) return *this;
    std::ostringstream oss;
    oss << value;
    file_ << log_safe(oss.str());
    return *this;
  }

private:
  std::ofstream file_;
};

// --- Diagnostic Output ---
void diag(const std::string& msg, const char* color);

#endif // OUTPUT_H

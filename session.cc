#include "session.h"
#include "tokens.h"
#include "mtp.h"
#include "output.h"
#include "server.h"
#include "model.h"
#include "signals.h"
#include "parsers.h"
#include "filesystem.h"
#include "network.h"
#include "tools.h"
#include "token_generator.h"
#include "tool_executor.h"
#include "session_utils.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>

// From main.cc
extern std::string g_model_path;
#include <cstdlib>
#include <chrono>
#include <signal.h>
#include <pthread.h>
#include <cctype>
#include <set>
#include <functional>
#include <iomanip>
#include <unistd.h>
#include <ctime>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <cstring>
#include <cerrno>
#include <limits.h>

// --- Readline Headers ---
#include <readline/readline.h>
#include <readline/history.h>

// Internal readline variable: suppress _rl_callback_newline() after accept.
extern "C" { extern void (*rl_linefunc)(char *); }

// --- Custom readline function: insert literal newline (Ctrl+J) ---
static int rl_insert_newline(int /*count*/, int /*key*/) {
  rl_insert_text("\n");
  return 0;
}

using namespace std;
using namespace Tokens;

// Forward declarations for functions defined in main.cc
extern void diag(const string& msg, const char* color);
extern bool is_debug;
extern ChatLog chat_log;
extern ofstream token_log;
extern int chatbot_mode;
extern std::ofstream tps_log;
extern void write_tps_header();
// HOME is declared as extern std::string HOME in network.h

// --- Command table: single source of truth for dispatch, alias blocking, and help ---
enum class Cmd : int { NONE, QUIT, CLEAR, RESET, REINCARNATE, REMIND, CONTINUE, SAVE, RESTORE, DELETE, HELP, UNDO, CD, AUDIO, INPUT };

enum class ArgType { NONE, PATH, ONOFF };

// Outcome of a /load restore (ChatSession::perform_restore): Ok = restored
// (fast or slow), Cancelled = the user bailed at the Restore> checkpoint
// prompt, Failed = the restore could not be performed (bad path/state/file)
// or the slow re-decode failed (the context was reset to a fresh session).
enum class RestoreStatus { Ok, Cancelled, Failed };

// --- Canary: pre-turn MTP-mirror validation of V1 fast restores ---
// After a cache hit that loaded a mirror (MTP active), a short SILENT decode
// (CANARY_MAX_TOKENS tokens, capped, rolled back) probes the restored main
// context before the >>> prompt.  The mirror KV is an independent,
// already-loaded reference -- same payload as the main KV, but pure
// attention (no R/S state), so it is unaffected by whatever the main R/S
// plane did on load.  The MTP origin-match ratio (mirror proposals vs the
// target's samples) is therefore a corrupt/valid verdict on the main
// context: a corrupted restore goes degenerate and stops matching.
// Judged rounds are 2..N (round 1 is the mirror heal point: on_mirror_loaded
// does not reconstruct the hidden-state bookkeeping).  Two spurious-EOG
// guards (this model class emits frequent spurious EOGs): EOG-recovered
// origin samples are excluded from the tally (the recovery re-samples until
// non-EOG -- rejection sampling the EOG-conditional distribution, which the
// draft's argmax systematically misses even in a healthy context), and a
// probe with fewer than CANARY_MIN_JUDGED judged rounds is not allowed to
// call corruption (a truncated probe -- an unrecovered EOG at a natural
// turn end -- is not enough signal; a desynced context degenerates into
// long non-EOG spam and fills the cap).  A clean probe rolls the context
// back to the restore point (the user never sees it); a corrupted one
// re-runs the fast restore (the fault is intermittent on load/first-decode,
// not in the file -- the same cache restored cleanly 9x after one failure),
// bounded to MAX_CANARY_RETRIES, then falls back to the slow re-decode
// (guaranteed correct).
static constexpr int CANARY_MAX_TOKENS = 16;
static constexpr double CANARY_CLEAN_RATIO = 0.25;
static constexpr int MAX_CANARY_RETRIES = 2;
// Minimum judged origin comparisons before a low ratio may be called
// corruption.  Below this the probe had too little reliable signal: it was
// truncated (an unrecovered EOG at a natural turn end) and/or most
// comparisons were EOG-recovered -- proceed as with no oracle.  A genuinely
// desynced context degenerates (long non-EOG spam), fills the cap, and
// judges ~15 rounds, far above the floor.
static constexpr int CANARY_MIN_JUDGED = 6;

static const struct CmdInfo {
  const char* name;
  Cmd cmd;
  ArgType arg;
  const char* description;
} g_commands[] = {
  { "quit",         Cmd::QUIT,        ArgType::PATH,   "Save session and exit; /quit <path> does a named save with fast cache" },
  { "exit",         Cmd::QUIT,        ArgType::PATH,   nullptr },              // alias, not shown in help
  { "clear",        Cmd::CLEAR,       ArgType::NONE,   "Clear context (auto-saves first to log/<N>-clear.save)" },
  { "cd",           Cmd::CD,          ArgType::PATH,   "Change working directory for a new session (at startup or after /clear)" },
  { "undo",         Cmd::UNDO,        ArgType::NONE,   "Interactive undo: select a checkpoint to restore to" },
  { "continue",     Cmd::CONTINUE,    ArgType::NONE,   "Resume generation after interruption" },
  { "reset",        Cmd::RESET,       ArgType::NONE,   "Reset terminal, web search, and browser server (if stopped)" },
  { "reincarnate",  Cmd::REINCARNATE,ArgType::NONE,   "Compose new prompt in $LIM_CONFIG_DIR/userprompt, then clear and restart" },
  { "remind",       Cmd::REMIND,     ArgType::NONE,   "Re-send the system prompt to re-anchor the LLM" },
  { "save",         Cmd::SAVE,        ArgType::PATH,   "Save session state to <path>.save (default: log/<N>.save)" },
  { "load",         Cmd::RESTORE,     ArgType::PATH,   "Load session from <path>.save (at startup or after /clear); --checkpoints skips the fast cache" },
  { "delete",       Cmd::DELETE,      ArgType::PATH,   "Delete <path>.save and its fast cache" },
  { "input",        Cmd::INPUT,       ArgType::PATH,   "Feed lines of <file> as prompts (and /commands) one per turn; EOF or Ctrl+C returns to the prompt" },
  { "help",         Cmd::HELP,        ArgType::NONE,   "Show this help message" },
  { "audio",        Cmd::AUDIO,       ArgType::ONOFF,  "Toggle spoken audio output in the browser server (on/off)" },
};

// --- Load aliases from ~/.lim_aliases ---
static map<string, string> load_aliases() {
  // Built-in commands that cannot be overridden by aliases.
  static set<string> builtin_commands;
  [[maybe_unused]] static bool init_builtin = ([](){
    for (const auto& c : g_commands) {
      if (c.name) builtin_commands.insert(c.name);
    }
    return true;
  })();

  map<string, string> aliases;
  string path = string(HOME) + "/.lim_aliases";
  ifstream in(path);
  if (!in.is_open()) return aliases;
  string line;
  while (getline(in, line)) {
    // Skip comments and blank lines
    string trimmed = trim_chars(line, " \t\r\n");
    if (trimmed.empty() || trimmed[0] == '#') continue;
    size_t eq = trimmed.find('=');
    if (eq == string::npos) continue;
    string key = trim_chars(trimmed.substr(0, eq), " \t\r\n");
    string value = trim_chars(trimmed.substr(eq + 1), " \t\r\n");
    if (!key.empty() && key[0] == '/') {
      // Strip leading '/' to get the command name
      string cmd = key.substr(1);
      if (builtin_commands.count(cmd)) {
        cerr << "Warning: alias '" << key << "' shadows a built-in command, ignored." << endl;
      } else {
        aliases[key] = value;
      }
    } else if (!key.empty()) {
      cerr << "Warning: alias key '" << key << "' ignored: update "+HOME+"/.lim_aliases to use '/key=value' syntax." << endl;
    }
  }
  return aliases;
}

// --- Safe Multiline History Handlers ---
// The history file is ".lim_history", resolved against the current cwd at
// each use: it follows the working directory, as with a relaunch.  After a
// cwd change (/cd, /load to a save made elsewhere) reanchor_after_chdir()
// reloads the new directory's file as the persistent A and re-baselines
// (history_file_size_at_startup_), so flush_history never truncates a file
// to a foreign baseline.

static void load_history_safe(const char* filename) {
  ifstream in(filename);
  string line;
  while (getline(in, line)) {
    for (char& c : line) { if (c == '\x1E') c = '\n'; }
    add_history(line.c_str());
  }
}

static void save_history_safe(const char* filename, const string& input) {
  ofstream out(filename, ios::app);
  string enc = input;
  for (char& c : enc) { if (c == '\n') c = '\x1E'; }
  out << enc << "\n";
}

// Placeholder label for the mid-turn (90% crossing) checkpoint of a turn that
// crossed the 90% context threshold (see the ctx_limit_interrupt housekeeping
// in run()): the crossing-position checkpoint is labeled with this, while the
// real turn end keeps this turn's prompt as its label.  It is an /undo
// placeholder only -- it has no functional connection to the /continue
// command, it just looks like one.
static const char* CTX_LIMIT_TURN_END_LABEL = "/continue";

// --- Checkpoint selection prompt helpers (shared by /undo and /load) ---

// Format one checkpoint for the selection prompt:
// "<prompt truncated to 120 chars> (<n_past> tokens)".
static string checkpoint_label(const PromptCheckpoint& cp) {
  string label = cp.prompt.empty() ? "(empty)" : cp.prompt;
  if (label.size() > 120) label = label.substr(0, 120) + "...";
  return label + " (" + to_string(cp.n_past) + " tokens)";
}

// Extract the target n_past from the "(N tokens)" suffix of the user's
// selection at the selection prompt.  Since n_past is unique per checkpoint,
// this works even when prompts are truncated or duplicated.  Returns true and
// sets *n_past on success.
static bool parse_checkpoint_selection(const string& input, int* n_past) {
  size_t paren_open = input.rfind('(');
  size_t paren_close = input.rfind(')');
  if (paren_open == string::npos || paren_close <= paren_open) return false;
  try {
    *n_past = std::stoi(input.substr(paren_open + 1, paren_close - paren_open - 1));
    return true;
  } catch (...) {
    return false;
  }
}

// --- Helper to build context-limit diagnostic string ---
static string context_limit_diag(int n_past, int last_n_past, size_t needed) {
  if (n_past == last_n_past) return "";
  ostringstream oss;
  oss << " (n_past=" << n_past << " + " << needed << ", last_n_past=" << last_n_past << ")";
  return oss.str();
}

// --- One-time probe: does this tokenizer space-prefix raw text fragments? ---
// Vocabularies following the SPM convention (Llama, Qwen, etc.; the
// add_space_prefix setting inside llama.cpp) prepend a space to the first raw
// text fragment of a text and to every raw text fragment following a special
// token, so the first word token of each fragment carries a leading space
// (e.g. " system").  The public API does not expose the setting, so probe the
// tokenizer once: encoding "ab12" (which contains no space) yields a first
// token whose piece starts with a space iff the vocabulary space-prefixes.
// detokenize_tracker_to_text (the one-time reconstruction fallback of
// benchmark modes 1/2) uses this to keep the detokenize/re-tokenize round-trip
// lossless (the tokenizer would otherwise re-add the prefix on top of the
// space the detokenized pieces render).
static bool vocab_space_prefixes(const llama_vocab* vocab) {
  static bool cached = [](const llama_vocab* v) {
    vector<llama_token> toks = common_tokenize(v, "ab12", false, true);
    if (toks.empty()) return false;
    string piece = common_token_to_piece(v, toks[0], true);
    return !piece.empty() && piece.front() == ' ';
  } (vocab);
  return cached;
}

// --- Benchmark-mode canonical conversation text --------------------------
// Modes 1 (standard chatbot) and 2 (llama-server emulation) maintain
// SessionState::conversation_text -- the fully templated conversation text a
// text-based client would hold -- so each turn appends to it instead of
// detokenizing the cached KV.  Mode 0 (normal operation) never touches it.
static bool maintains_conversation_text() {
  return chatbot_mode == 1 || chatbot_mode == 2;
}

// Forward declarations for save helpers defined after the class.
static string save_diag(size_t n_checkpoints, size_t n_tokens);
static bool save_session_with_header(const vector<llama_token>& tokens, const string& path,
                                     bool write_v1, llama_context* ctx,
                                     const vector<PromptCheckpoint>* checkpoints, int session_num);

// Forward declaration for the browser session divider (defined after the
// class): dashed rule + "Session N" label, with "(Reincarnated)" when the
// previous session ended via /reincarnate rather than /quit.
static string session_divider(int session_num, bool reincarnated);

// ============================================================================
// ChatSession class: orchestrates the main chat turn loop
// ============================================================================

class ChatSession {
public:
  ChatSession(
    llama_context* ctx,
    const llama_vocab* vocab,
    llama_sampler* smpl,
    common_batch& batch,
    int& n_past,
    const llama_context_params& cparams,
    const vector<llama_token>& system_tokens,
    const string& system_prompt_text,
    SessionState& state
    ) : ctx_(ctx), vocab_(vocab), smpl_(smpl), batch_(batch),
        n_past_(n_past), cparams_(cparams), system_tokens_(system_tokens),
        system_prompt_text_(system_prompt_text),
        state_(state),
        g_auto_continue_depth_(0)
  {
    // Fixed for the session's lifetime: a process started from a pipe stays a
    // pipe process (pipe-EOF ends the session), while a process started from
    // a tty that later loses it (SSH disconnect) must persist, not quit.
    stdin_was_tty_ = isatty(STDIN_FILENO);
    // LIM_TTS_SYNC: a tool call waits for the browser to catch up before it
    // runs (see process_tool_call).  Default on -- the hold only ever fires
    // with audio on, so it costs nothing where nobody is listening; set
    // LIM_TTS_SYNC=0 to let calls overlap the narration.
    const char* tts_sync_env = getenv("LIM_TTS_SYNC");
    tts_sync_ = (tts_sync_env == nullptr || strcmp(tts_sync_env, "0") != 0);
  }

  bool run();

private:
  using Command = Cmd;

  // Parsed command and optional arguments
  Command last_cmd_ = Command::NONE;
  string save_prefix_;
  string restore_path_;
  string delete_path_;
  string cd_path_;
  bool restore_checkpoints_ = false;  // /load <path> --checkpoints
  bool audio_on_ = false;  // /audio <on|off>
  // LIM_TTS_SYNC: hold a tool call until the browser has caught up.
  bool tts_sync_ = false;
  // Temporary mute: a Ctrl+C during the audio paused the server's
  // speech (audio_on_ stays true; the unspoken remainder is held); the
  // next generate_response reopens it before its text (a /continue that
  // resumes a generation sends "resume" so the held remainder is spoken
  // first, a fresh prompt sends "on" so it is released unspoken), or a
  // /continue with nothing to resume reopens it at the prompt.
  bool audio_suppressed_ = false;
  // Set by /continue over a muted turn that resumes a generation: the
  // next generate_response sends the server "resume" (speak the held
  // remainder) instead of "on" (release it unspoken).  A /continue with
  // nothing to resume reopens the speech itself and does not set this.
  bool audio_resume_ = false;
  // A tool call a Ctrl+C paused during its LIM_TTS_SYNC hold, before it was
  // dispatched: /continue runs exactly this call (gen_result_ still describes
  // it) and carries the chain on.  Cleared by the resume and by any reset.
  bool held_call_pending_ = false;
  // Track if the previous turn was a manual save, so /quit can skip redundant auto-save
  bool prev_was_save_ = false;
  // The startup session divider is deferred until the first prompt or /load
  // so that a /load which re-bases the session number (via reanchor_after_chdir)
  // shows the correct number in the browser.
  bool divider_sent_ = false;
  // Track if we already logged assistant output this turn (via process_tool_call),
  // so the main loop doesn't duplicate it.
  bool assistant_logged_this_turn_ = false;
  // Last non-empty user input, used as checkpoint label for tool-call turns
  string last_user_input_;
  // Latched 90% crossing waiting for its checkpoint: set when a
  // ctx_limit_interrupt return ends the turn by handing off to a tool call
  // (auto-continue), which bypasses the checkpoint block for that return.
  // The /continue cp is pushed at the turn-end prompt return instead.
  // Cleared by a new prompt (feed) and by /clear.
  bool ctx_limit_latch_ = false;

  // Context position at the last check of the generation loop's 90% test
  // (the "old" side of the crossing test).  Session-owned so it survives
  // across the generations of a turn: a feed between generations (this
  // turn's prompt, a tool result) can cross the line without any check
  // running, and the next generation's first check then detects the
  // crossing.  The generator updates it on EVERY check, so an /undo or
  // /clear that restores below the line resets it on the first check of
  // the next generation.
  int last_context_ = 0;

  // Readline history length right after loading .lim_history at startup.
  // Marks the end of A (persistent) entries in readline history.
  int persistent_history_len_ = 0;
  // File size of .lim_history after loading A at startup.  Used to truncate
  // back to this point at /quit before rewriting surviving C entries.
  long history_file_size_at_startup_ = 0;
  // Number of user inputs actually added to history since last restore/undo.
  // Only incremented when add_history() actually adds an entry (not skipped).
  int c_count_since_restore_ = 0;

  // --- Helper methods (extracted from lambdas) ---
  vector<llama_token> tokenize(string text) {
    return common_tokenize(ctx_, text, false, true);
  }

  void repopulate_history() {
    using_history();
    // Remove stale B entries before pushing fresh checkpoint prompts.
    int stale = history_length - persistent_history_len_;
    if (stale > 0) pop_history(stale);
    for (const auto& cp : state_.prompt_checkpoints) {
      if (!cp.prompt.empty()) {
        add_history(cp.prompt.c_str());
      }
    }
    c_count_since_restore_ = 0;
  }

  // Pop the last N entries from readline history.
  void pop_history(int n) {
    while (n > 0) {
      int len = history_length;
      if (len <= 0) break;
      remove_history(len - 1);
      n--;
    }
  }

  // Restore saved B and C entries to readline history (both saved oldest-first;
  // add_history appends at the newest end, so chronological order is preserved).
  // Re-count the C entries actually added so the /quit flush persists them to
  // disk after a cancelled undo (zeroing them here would drop C from .lim_history).
  void restore_saved_history(const vector<string>& b, const vector<string>& c) {
    for (const auto& s : b) add_history(s.c_str());
    c_count_since_restore_ = 0;
    for (const auto& s : c) {
      int before = history_length;
      add_history(s.c_str());
      if (history_length > before) c_count_since_restore_++;
    }
  }
  // Flush .lim_history to disk: truncate back to the persistent baseline (A),
  // then append only the surviving C entries.  Updates the tracked file size
  // so subsequent calls treat these entries as the new A.
  void flush_history(const char* history_file) {
    FILE* f = fopen(history_file, "r+");
    bool truncated = false;
    if (f) {
      truncated = ftruncate(fileno(f), history_file_size_at_startup_) == 0;
      fclose(f);
    }
    // Re-append only when the truncate to baseline succeeded: appending to
    // an untruncated file would duplicate the C entries already on disk.
    if (truncated) {
      for (const auto& s : collect_recent_user_inputs()) {
        save_history_safe(history_file, s);
      }
    }
    struct stat st;
    if (stat(history_file, &st) == 0) {
      history_file_size_at_startup_ = st.st_size;
    }
  }

  // Re-anchor the per-directory state after the process cwd changed
  // (/cd, /load to a save made elsewhere) -- what /quit; cd; coder does
  // for everything except the model: create the relative session
  // directories in the new location, and load its .lim_history as the
  // fresh persistent A (re-baselined).  C entries typed in the old
  // directory are already on disk there (crash-safety append) and B is
  // empty in a clean context, so the switch is a plain reload.
  void reanchor_after_chdir() {
    lim_reanchor_session_dirs();
    // The session counter was assigned in the old directory: re-base it by
    // scanning the CURRENT log directory from 1 (a dir scan, so it happens
    // only here, after a chdir) -- each directory keeps its own numbering,
    // exactly as a relaunch there would.  Subsequent /clears then
    // increment as usual, and the in-flight session's log files move to
    // the new directory at the re-based number (a relaunch opens them
    // there from the start).
    state_.log_index = next_free_log_index(1);
    open_session_logs_current();
    using_history();
    clear_history();
    load_history_safe(".lim_history");
    persistent_history_len_ = history_length;
    c_count_since_restore_ = 0;
    struct stat st;
    if (stat(".lim_history", &st) == 0) {
      history_file_size_at_startup_ = st.st_size;
    } else {
      history_file_size_at_startup_ = 0;  // first session in this directory
    }
  }


  // (Re)open all log files for the given session number (same layout/
  // headers as startup: see open_session_logs in session_utils.cc and
  // write_tps_header in main.cc).
  void open_session_logs_current() {
    int idx = state_.log_index;
    chat_log.close();
    token_log.close();
    tps_log.close();
    if (!open_session_logs(idx)) {
      diag("Failed to open log files for session #" + to_string(idx), "\033[31m");
    }
    write_tps_header();
  }

  // Increment the session number and reopen the log files.  The increment
  // is a blind ++: the base number is (re)established by a directory scan
  // at startup and by reanchor_after_chdir() after every chdir, so the
  // counter is always valid for the current log directory.
  int bump_session() {
    state_.log_index++;
    open_session_logs_current();
    return state_.log_index;
  }

  // Announce the session (terminal + chat log + browser divider) now that
  // the session number is final (the first prompt or a /load has occurred
  // since the last /clear or startup).  No-op if already announced.
  void announce_session_if_pending() {
    if (!divider_sent_) {
      announce_new_session(state_.log_index);
      if (should_output_to_browser()) {
        stream_html(session_divider(state_.log_index, false));
      }
      divider_sent_ = true;
    }
  }

  void log_entry(const string& role, const string& text) {
    if (chat_log.is_open()) {
      string clean_text = text;
      vector<string> tags_to_remove = {FUNC_START, FUNC_END};
      // Strip model-specific turn markers from the log
      if (!g_model_tokens.user_turn_start.text.empty()) tags_to_remove.push_back(g_model_tokens.user_turn_start.text);
      if (!g_model_tokens.assistant_turn_start.text.empty()) tags_to_remove.push_back(g_model_tokens.assistant_turn_start.text);
      if (!g_model_tokens.system_turn_start.text.empty()) tags_to_remove.push_back(g_model_tokens.system_turn_start.text);
      if (!g_model_tokens.turn_end.text.empty()) tags_to_remove.push_back(g_model_tokens.turn_end.text);
      strip_tags(clean_text, tags_to_remove);            while (!clean_text.empty() && isspace(clean_text.back())) clean_text.pop_back();
      chat_log << "=== " << role << " ===\n" << clean_text << "\n\n";
      chat_log.flush();
    }
  }

  // Auto-save the current state to log/<N>-clear.save before clearing,
  // undoing, or reincarnating so nothing is truly lost.
  // Returns true on success so the caller can point the user at the file.
  bool autosave_before_clear() {
    string autosave_path = LIM_LOG_DIR + "/" + to_string(state_.log_index) + "-clear.save";
    bool ok = save_session_with_header(state_.all_context_tokens, autosave_path, false, nullptr, &state_.prompt_checkpoints, state_.log_index);
    if (!ok) {
      diag("Auto-save failed: could not write " + autosave_path, "\033[33m");
      return false;
    }
    diag("Auto-saved to " + autosave_path + " (" + save_diag(state_.prompt_checkpoints.size(), state_.all_context_tokens.size()) + ")", "\033[35m");
    return true;
  }

  // Full post-clear reset, shared by /clear and by recovery paths that must
  // reset the context to a fresh session (e.g. an interrupted /undo
  // re-decode): clear the KV cache and re-feed the system prompt, reset the
  // session state, persist the surviving C history entries and promote them
  // into A, and bump the session number (reopens the log files, and keeps
  // this session's <N>-clear.save name from being clobbered by a later
  // /clear).  Leaves the context in exactly the state /load requires, so a
  // saved session can be restored straight from the fresh prompt.  The
  // caller performs the pre-clear auto-save.
  // bump=false: the session number was just assigned by
  // reanchor_after_chdir() (a /cd); /clear and the recovery paths bump
  // as usual.
  void clear_session(const char* history_file, const string& cleared_diag,
                     const char* color = "\033[32m", bool bump = true) {
    clear_context();
    state_.auto_continue = false;
    state_.prev_was_interrupted = false;
    reset_session_state();
    // Reset checkpoint tracking after full context clear.
    state_.checkpoint_stack_offset = 0;
    state_.tool_correction_checkpoint_idx = -1;
    state_.rs_checkpoint_saved_this_turn = false;
    state_.last_t_count = 0;
    state_.last_elapsed = 0.0;
    state_.last_n_past = n_past_;
    state_.first_turn_done = true;
    flush_history(history_file);
    if (bump) bump_session();

    // The session announcement is deferred (announce_session_if_pending)
    // until the next prompt or /load: a /clear followed by /load may
    // re-base the session number via a chdir, so the number isn't final
    // yet.  Send only the context diagnostic for immediate feedback.
    divider_sent_ = false;
    if (should_output_to_browser()) {
      string ctx_str = context_pos(n_past_, (int)cparams_.n_ctx);
      pipe_write(&SEG_SPEED, 1);
      string speed_msg = "Cleared | " + ctx_str;
      pipe_write(speed_msg.c_str(), speed_msg.length());
    }

    diag(cleared_diag, color);
    // Remove B (checkpoint prompts) while preserving A (persistent)
    // and C (user inputs since last restore).  After flush_history above,
    // the surviving C entries are now on disk, so promote them into A.
    {
      vector<string> saved_c = collect_recent_user_inputs();  // oldest first
      pop_history(history_length - persistent_history_len_);
      for (const auto& s : saved_c) {
        add_history(s.c_str());
      }
      // Promote C into A: these entries are now persisted on disk.
      persistent_history_len_ = history_length;
      c_count_since_restore_ = 0;
    }
  }

  // Collect the C entries (user inputs since last restore/clear), oldest first.
  vector<string> collect_recent_user_inputs() {
    vector<string> saved_c;
    for (int i = c_count_since_restore_ - 1; i >= 0; i--) {
      HIST_ENTRY* he = history_get(history_length - i);
      if (he) saved_c.push_back(he->line);
    }
    return saved_c;
  }

  // Stream the user's input to the browser as a blue code block.
  void stream_user_input_html(const string& input) {
    if (should_output_to_browser() && pipe_fd >= 0) {
      string user_html = "\n\n<div style=\"color: #79c0ff;\"><pre><code>" + html_escape_for_browser(input) + "</code></pre></div>\n\n";
      stream_html(user_html);
    }
  }

  // Mid-turn iff the last tracked token is not an EOG; fresh sessions
  // (system prompt only) are never mid-turn.  Read-only.
  bool position_ends_mid_turn() {
    if (state_.all_context_tokens.size() <= system_tokens_.size()) return false;
    return !llama_vocab_is_eog(vocab_, state_.all_context_tokens.back());
  }

  // Text form of a new user turn: optional turn-end close (if the previous
  // turn was interrupted) + user turn + assistant prefill.  Takes the flag
  // explicitly so the text can be built before or after the token build
  // (build_new_user_turn_tokens consumes state_.prev_was_interrupted).
  static string new_user_turn_text(bool prev_was_interrupted, const string& input) {
    string text = prev_was_interrupted ? g_model_tokens.turn_end.text : "";
    text += build_user_assistant_turn_text(input);
    return text;
  }

  // Build tokens for a new user turn: optional turn-end close (if the
  // previous turn was interrupted) + user turn + assistant prefill.
  vector<llama_token> build_new_user_turn_tokens(const string& input) {
    string turn_close_str = (state_.prev_was_interrupted || position_ends_mid_turn()) ? g_model_tokens.turn_end.text : "";
    state_.prev_was_interrupted = false;
    vector<llama_token> tokens;
    if (!turn_close_str.empty()) {
      auto close_tok = common_tokenize(ctx_, turn_close_str, false, true);
      tokens.insert(tokens.end(), close_tok.begin(), close_tok.end());
    }
    auto user_ass = build_user_assistant_turn(ctx_, input);
    tokens.insert(tokens.end(), user_ass.begin(), user_ass.end());
    return tokens;
  }

  // --- Canonical conversation text (benchmark modes 1/2 only) -----------
  // Detokenize a cached token sequence back to conversation text, token by
  // token.  One-time reconstruction fallback for events that discard the
  // text (session start, /undo, /load, tool rollback) -- steady-state turns
  // append to the maintained text and never pay this.  For space-prefixing
  // vocabularies, the first content token of every fragment following a
  // special token (or the start of text) carries an encoding space that
  // common_token_to_piece renders as a literal; re-tokenization would
  // re-add its own prefix on top, so strip exactly one leading space from
  // those fragments to keep the round-trip lossless (mirrors is_prev_special
  // in the tokenizer).
  string detokenize_tracker_to_text(const vector<llama_token>& toks) {
    bool space_prefixes = vocab_space_prefixes(vocab_);
    string text;
    bool prev_was_special = true;  // start of text is a special boundary
    for (llama_token tok : toks) {
      bool is_special = (llama_vocab_get_attr(vocab_, tok) &
                         (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) != 0;
      string piece = common_token_to_piece(vocab_, tok, true);
      if (!is_special && prev_was_special && space_prefixes &&
          !piece.empty() && piece.front() == ' ') {
        piece.erase(0, 1);
      }
      text += piece;
      prev_was_special = is_special;
    }
    return text;
  }

  // Should a one-pass re-tokenization of the canonical conversation text
  // prepend BOS?  Only when the cached stream started with BOS AND the BOS
  // detokenizes to an empty piece: if it has a visible piece, that piece is
  // already in the text and add_bos=true would double it (degenerating the
  // prefix match to 0); without add_bos the literal marker parses back to
  // the BOS token instead.  (build_system_prompt_tokens likewise leaves the
  // BOS decision to common_tokenize(add_bos=true).)
  bool should_add_bos(const vector<llama_token>& toks) {
    const llama_token bos = llama_vocab_bos(vocab_);
    if (toks.empty() || toks[0] != bos) return false;
    return common_token_to_piece(vocab_, bos, true).empty();
  }

  // New user turn text, consuming state_.prev_was_interrupted exactly like
  // build_new_user_turn_tokens (used by the mode 1/2 branches, which feed
  // the turn themselves instead of going through feed_user_message).
  string build_new_user_turn_text(const string& input) {
    bool was_interrupted = state_.prev_was_interrupted || position_ends_mid_turn();
    state_.prev_was_interrupted = false;
    return new_user_turn_text(was_interrupted, input);
  }

  // Full conversation text for a benchmark turn: the canonical text plus
  // the new turn (steady state, pure append), or a one-time detokenize
  // reconstruction of the tracker when the text was discarded (session
  // start, /undo, /load, tool rollback).
  string build_full_conversation_text(const vector<llama_token>& tracker,
                                      const string& new_turn_text) {
    if (!state_.conversation_text.empty()) {
      return state_.conversation_text + new_turn_text;
    }
    return detokenize_tracker_to_text(tracker) + new_turn_text;
  }

  // --- Rollback instrumentation ------------------------------------------
  // Rollback + tool-correction n_past logging: written to BOTH stderr and
  // chat_log so the record survives a context clobber. Gated on is_debug
  // (LIM_DEBUG=1). `path` is "correction" or "undo".
  void log_rollback(const char* path, int n_past_before, long target_pos,
                    bool seq_rm_ok, int n_past_after) {
    if (!is_debug) return;
    long delta = (long)n_past_before - target_pos;
    ostringstream oss;
    oss << "[ROLLBACK path=" << path << "]\n"
        << "  n_past_before = " << n_past_before << "\n"
        << "  target_pos    = " << target_pos << "\n"
        << "  delta         = " << delta << "\n"
        << "  idx           = " << state_.tool_correction_checkpoint_idx << "\n"
        << "  stack_offset  = " << state_.checkpoint_stack_offset << "\n"
        << "  n_checkpoints = " << state_.prompt_checkpoints.size() << "\n"
        << "  all_ctx_size  = " << state_.all_context_tokens.size() << "\n"
        << "  --- after ---\n"
        << "  n_past_after  = " << n_past_after << "\n"
        << "  seq_rm_ok     = " << (seq_rm_ok ? "true" : "false") << "\n";
    string s = oss.str();
    cerr << s;
    if (chat_log.is_open()) { chat_log << s; chat_log.flush(); }
  }

  // Log a tool_correction_n_past assignment so we can see when it was last
  // set and to what value. Gated on is_debug (LIM_DEBUG=1). idx_was is the
  // checkpoint index at the moment of assignment.
  void log_tc_npast_set() {
    if (!is_debug) return;
    ostringstream oss;
    oss << "[TC_NPAST_SET] n_past=" << n_past_
        << " idx_was=" << state_.tool_correction_checkpoint_idx << "\n";
    string s = oss.str();
    cerr << s;
    if (chat_log.is_open()) { chat_log << s; chat_log.flush(); }
  }

  // Roll back to the tool-correction checkpoint (removes bad call + any
  // correction tokens). Returns 0 if the fast seq_rm succeeded (the slot
  // holds the R/S state for the target), 2 if the prompt-checkpoint anchor
  // suffix re-decode succeeded, -1 on failure (no anchor available or a
  // feed failed; the caller ejects to the prompt).  Never clears and
  // re-decodes the full context.
  int rollback_to_tool_checkpoint(bool eject_on_failure) {
    llama_memory_t mem = llama_get_memory(ctx_);
    int n_past_before = n_past_;
    long target_pos = state_.tool_correction_n_past;

    // --- Diagnostics: capture state before the rollback attempt (LIM_DEBUG=1) ---
    if (is_debug) {
      uint32_t rs_seq = llama_n_rs_seq(ctx_);
      llama_pos mem_max = llama_memory_seq_pos_max(mem, 0);
      std::string d = "System: [ROLLBACK-DIAG] cp_idx=" + std::to_string(state_.tool_correction_checkpoint_idx) +
        " target_n_past=" + std::to_string(state_.tool_correction_n_past) +
        " n_past=" + std::to_string(n_past_before) +
        " mem_max=" + std::to_string((long)mem_max) +
        " n_rs_seq=" + std::to_string(rs_seq) +
        " tracker=" + std::to_string((int)state_.all_context_tokens.size()) +
        " prompt_cps=" + std::to_string((int)state_.prompt_checkpoints.size()) +
        " stack_off=" + std::to_string(state_.checkpoint_stack_offset);
      if (g_mtp) {
        d += " mtp_valid=" + std::string(g_mtp->valid() ? "1" : "0");
        d += " mirror_pos=" + std::to_string(g_mtp->mirrorPos());
      }
      d += " has=" + std::string(state_.has_tool_correction_checkpoint ? "1" : "0") +
        " saved=" + std::string(state_.rs_checkpoint_saved_this_turn ? "1" : "0");
      diag(d, "\033[36;1m");
      // Compute expected stack size from LIM-side bookkeeping and flag mismatches.
      // The tool slot holds one extra entry IFF the hook actually pushed it
      // (a lockstep FUNC_START; a non-lockstep one skips the push and the
      // stack stays one short of cp_idx -- the WARNING below catches it).
      int expected_stack = (int)state_.prompt_checkpoints.size() - state_.checkpoint_stack_offset +
        (state_.rs_checkpoint_saved_this_turn ? 1 : 0);
      if (state_.tool_correction_checkpoint_idx >= 0 &&
          state_.tool_correction_checkpoint_idx >= expected_stack) {
        diag("System: [ROLLBACK-DIAG] WARNING: cp_idx >= expected stack size " +
             std::to_string(expected_stack) + " -- restore will no-op", "\033[31;1m");
      }
    }
    // --- End diagnostics ---

    // The rollback target must exist in the token tracker: every re-decode
    // path below slices the tracker at the target position.  A tracker
    // shorter than the target means an earlier feed failed partway (n_past_
    // was synced to the partial KV, the tracker stayed short) -- re-slicing
    // would resize-GROW the tracker with garbage default tokens and feed
    // them to the model.
    if ((int)state_.all_context_tokens.size() < (int)target_pos) {
      diag("System: Correction aborted: token tracker (" + std::to_string(state_.all_context_tokens.size()) +
           ") is shorter than the rollback target (" + std::to_string(target_pos) +
           "). Type '/clear' to reset.", "\033[1;31m");
      if (eject_on_failure) state_.auto_continue = false;
      return -1;
    }

    // Fast path: only when the slot holds the R/S state for the target
    // position (has_tool_correction_checkpoint: the FUNC_START was in
    // lockstep and the hook saved/overwrote the slot).  With a stale or
    // absent slot (non-lockstep FUNC_START under MTP: uncommitted verify
    // cells left the recurrent state ahead of n_past_ when the hook
    // skipped the save), a restore would apply state from the wrong
    // position (or no-op) and make seq_rm falsely succeed -- the R/S
    // state would then be inconsistent with the truncated attention KV.
    // Skip the fast path; the anchor re-decode below rebuilds the state
    // from a valid prompt checkpoint.  prune is only safe here: it must
    // never run against a short stack (resize would grow it with default
    // entries), and has_tool_correction_checkpoint guarantees the slot
    // exists.
    bool rm_ok = false;
    if (state_.has_tool_correction_checkpoint) {
      llama_memory_rs_checkpoint_restore(mem, 0, (uint32_t)state_.tool_correction_checkpoint_idx);
      llama_memory_rs_checkpoint_prune(mem, 0, (uint32_t)state_.tool_correction_checkpoint_idx);
      rm_ok = llama_memory_seq_rm(mem, 0, state_.tool_correction_n_past, -1);
    }
    if (rm_ok) {
      n_past_ = state_.tool_correction_n_past;
      state_.all_context_tokens.resize(state_.tool_correction_n_past);
      // Tracker rewound: the canonical conversation text no longer
      // describes it -- invalidate (benchmark modes 1/2 rebuild from the
      // tracker on the next turn).
      state_.conversation_text.clear();
      // MTP stays enabled: the mirror is left ahead of the
      // truncated main context and self-heals in process() -- the
      // injected clean call is decoded right after the rollback,
      // at positions behind the mirror's stale max, so its
      // position guard seq_rm's the mirror back to that position
      // and re-mirrors with fresh hidden states.  Rows before the
      // rollback point are untouched and remain valid in the
      // mirror.  Only pending_h_ is stale: it feeds the embd of
      // exactly one re-mirrored row (the first after the heal
      // point) -- negligible for acceptance, irrelevant for
      // correctness (verify re-samples every committed token from
      // the main model); the same decode refreshes it.
      log_rollback("correction", n_past_before, target_pos, true, n_past_);
      return 0;
    }
    if (state_.has_tool_correction_checkpoint) {
      // Slot valid but seq_rm failed: fall back to the anchor re-decode.
      diag("System: Correction rollback failed, re-decoding...", "\033[33m");
    } else {
      // Slot stale/absent: the fast path was skipped above; rebuild the
      // R/S state from the newest valid prompt checkpoint.
      diag("System: Tool-correction slot unavailable (non-lockstep FUNC_START); re-decoding suffix from prompt checkpoint.", "\033[33m");
    }

    // Fast fallback: anchor at the newest prompt checkpoint at or before
    // the target.  Prompt checkpoints are always saved at lockstep prompt
    // boundaries, so their R/S state is valid -- restore it, roll back
    // there, and re-decode only the short suffix.  Much cheaper than a
    // full clear + re-decode of the whole context, and the mirror
    // self-heals via the position guard during the suffix decode (MTP
    // stays enabled, like the fast path).
    int anchor_cp = -1;
    for (int i = (int)state_.prompt_checkpoints.size() - 1; i >= 0; i--) {
      if (state_.prompt_checkpoints[i].n_past <= state_.tool_correction_n_past &&
          i - state_.checkpoint_stack_offset >= 0) {
        anchor_cp = i;
        break;
      }
    }
    if (anchor_cp >= 0) {
      const int anchor_pos = state_.prompt_checkpoints[anchor_cp].n_past;
      llama_memory_rs_checkpoint_restore(mem, 0,
                                         (uint32_t)(anchor_cp - state_.checkpoint_stack_offset));
      if (llama_memory_seq_rm(mem, 0, (llama_pos)anchor_pos, -1)) {
        diag("Correction: re-decoding " + std::to_string((int)(target_pos - anchor_pos)) +
             " tokens from prompt checkpoint", "\033[35m");
        n_past_ = anchor_pos;
        state_.all_context_tokens.resize((size_t)target_pos);
        vector<llama_token> suffix(
          state_.all_context_tokens.begin() + anchor_pos,
          state_.all_context_tokens.end());
        state_.all_context_tokens.resize((size_t)anchor_pos);
        if (feed_tokens_impl(suffix)) {
          // Tracker rewound (anchor + re-decoded suffix): invalidate
          // the canonical conversation text, same as the fast path.
          state_.conversation_text.clear();
          log_rollback("correction", n_past_before, target_pos, false, n_past_);
          return 2;
        }
        // Suffix feed failed (interrupt, decode error, or truncated
        // batch): feed_tokens_impl already restored the invariant --
        // n_past_ synced to the partial KV ([0, anchor) plus the fully
        // decoded suffix rows) and the decoded prefix re-attached to
        // the tracker.  The context is a consistent truncated state;
        // fall through to the abort below.  The user can carry on
        // with a prompt (the LLM sees the truncated history) or
        // /clear recovers fully.
      }
    }

    // No anchor (or the suffix re-decode above failed): eject rather than
    // clear and re-decode the full context -- a slow decode of the whole
    // context is worse than ending the turn.  The context is left as-is
    // (bad call still in place, or truncated to the anchor with a partial
    // suffix); the LLM sees it on the next turn and /clear recovers fully.
    diag("System: Correction aborted: no prompt checkpoint available for suffix re-decode. Type '/clear' to reset.", "\033[1;31m");
    log_rollback("correction", n_past_before, target_pos, false, n_past_);
    if (eject_on_failure) state_.auto_continue = false;
    return -1;
  }

  // Progress in the browser status bar (same "t/s | pos (pct)" format as
  // generation): the position counter is the token progress.  Visible
  // feedback for long feeds (slow-restore/undo re-decode); no-op when
  // browser output is off.  start/n_past_start describe the feed this
  // progress belongs to (restore feeds start at 0, mid-session feeds at
  // the feed's starting position).
  void stream_feed_progress(chrono::high_resolution_clock::time_point start, int n_past_start) {
    if (!should_output_to_browser()) return;
    double el = chrono::duration<double>(chrono::high_resolution_clock::now() - start).count();
    int tps = (el > 0) ? round_int((n_past_ - n_past_start) / el) : 0;
    stream_speed(format_speed_ctx(tps, n_past_, (int)cparams_.n_ctx));
  }

  // Feed a token vector into the KV cache in n_batch chunks.  On success
  // the tracker gains exactly toks, so the invariant tracker == KV ==
  // n_past_ holds.  On any failure -- a user interrupt, a mid-feed decode
  // error, or a truncated final batch (KV exhaustion) -- the feed is
  // PARTIALLY APPLIED: the KV holds the fully decoded prefix rows.  Before
  // returning false this function restores the invariant: n_past_ is
  // synced to the KV (on the interrupt path it still counts the
  // queued-but-undecoded batch rows) and the decoded prefix tokens are
  // re-attached to the tracker.  Callers can therefore treat a failed
  // feed as "applied up to the decoded boundary" (the undecoded tail is
  // dropped) and the state stays save/restore/undo-consistent no matter
  // which feed was interrupted (user prompt, correction prompt, tool
  // result, injected call, re-decode).  The decoded tokens become
  // official context -- the model sees them -- which is the only repair
  // available on hybrid models (their recurrent state cannot be rolled
  // back beyond the n_rs_seq window without a checkpoint).
  bool feed_tokens_impl(const vector<llama_token>& toks) {
    batch_.clear();
    auto feed_start = chrono::high_resolution_clock::now();
    int n_past_feed_start = n_past_;
    bool failed = false;
    for (size_t i = 0; i < (int)toks.size() && !failed; i++) {
      if (stop_generation) {
        failed = true;
        break;
      }
      batch_.add(toks[i], n_past_++, 0, (i == (int)toks.size() - 1));
      if (batch_.size() == (int)cparams_.n_batch && i != (int)toks.size() - 1) {
        if (!handle_llama_decode_error(ctx_, batch_)) {
          failed = true;
          break;
        }
        batch_.clear();
        stream_feed_progress(feed_start, n_past_feed_start);
      }
    }
    if (!failed && batch_.size() > 0) {
      if (!handle_llama_decode_error(ctx_, batch_, "KV Cache Exhausted. Type '/clear' to reset.", false)) {
        failed = true;
      } else {
        sync_n_past(ctx_, n_past_);
        stream_feed_progress(feed_start, n_past_feed_start);
      }
    }
    if (!failed && n_past_ != n_past_feed_start + (int)toks.size()) {
      // A "successful" final batch can still be truncated (KV
      // exhaustion: should_break=false reports the error but returns
      // true): the KV holds fewer rows than the feed queued.  Treat
      // it as a partial feed (the sync below finds the true KV max).
      sync_n_past(ctx_, n_past_);
      failed = true;
    }
    if (failed) {
      // Re-attach the decoded prefix to the tracker, keeping
      // tracker == KV == n_past_.  The undecoded tail is simply
      // dropped -- the caller may retry the feed or eject to the
      // prompt, and the state is consistent either way.  Sync FIRST:
      // on the interrupt path and the mid-feed decode failure,
      // n_past_ still counts queued-but-undecoded batch tokens (a
      // rejected or never-decoded batch wrote no rows).  Leaving it
      // ahead of the KV would open a position gap the next feed
      // can't fill (batches must start exactly at KVmax+1) -- the
      // next prompt would then die on the same "inconsistent
      // sequence positions" error and look fatal until /clear.
      sync_n_past(ctx_, n_past_);
      int decoded = std::min(n_past_ - n_past_feed_start, (int)toks.size());
      if (decoded > 0) {
        state_.all_context_tokens.insert(state_.all_context_tokens.end(),
                                         toks.begin(), toks.begin() + decoded);
      }
      return false;
    }
    // Track all tokens fed into context for save/restore
    state_.all_context_tokens.insert(state_.all_context_tokens.end(), toks.begin(), toks.end());
    return true;
  }

  // Reload the system prompt from disk (prompt file + localprompt + cwd +
  // date/time + escape contract, when enabled) so /clear re-feeds exactly
  // what startup did.
  // Returns true on success, false if the prompt file is missing (old tokens AND
  // old text kept -- the pair must stay in lockstep for conversation_text).
  bool reload_system_prompt() {
    string system_prompt;
    if (!load_system_prompt_text(system_prompt)) return false;  // Keep old pair.
    system_tokens_ = build_system_prompt_tokens(ctx_, system_prompt);
    system_prompt_text_ = system_prompt;
    return true;
  }

  void clear_context() {
    llama_memory_clear(llama_get_memory(ctx_), true);
    // Reset the MTP mirror with the main cache: the re-fed system prompt
    // rebuilds the mirror via the mirror hook, re-arming the speculator.
    if (g_mtp) g_mtp->clear();
    n_past_ = 0;
    // Reset context token tracker to empty; feed_tokens_impl will rebuild it.
    state_.all_context_tokens.clear();
    state_.prompt_checkpoints.clear();
    state_.file_cache.clear();

    // Reload system prompt from disk to pick up any edits + fresh timestamp.
    if (!reload_system_prompt()) {
      diag("Prompt file not found; reusing cached system prompt.", "\033[33m");
    }
    feed_tokens_impl(system_tokens_);

    // Benchmark modes 1/2: re-seed the canonical conversation text to
    // exactly what was just fed (an empty prompt means no system turn,
    // which is the empty/invalid text).
    if (maintains_conversation_text()) {
      state_.conversation_text = build_system_turn_text(system_prompt_text_);
    }

    // Reset sampler state (penalty history, RNG) for a fresh start
    llama_sampler_reset(smpl_);
  }

  void reset_session_state() {
    state_.correction_attempted_this_turn = false;
    state_.minor_tool_error_self_fix_used = false;
    state_.tool_correction_note.clear();
    state_.auto_sloppy_used = false;
    NetworkTools().reset_search();
    NetworkTools::reset_context_usage();
    g_browser_warning_suppressed = false;

    state_.partial_tool_text.clear();
    state_.tool_interrupt_pending = false;
    held_call_pending_ = false;  // a /clear, /undo or restore abandons the pause
    state_.thinking_block_open = false;
    state_.interrupted_checkpoint_idx = -1;
    state_.rs_checkpoint_saved_this_turn = false;
    ctx_limit_latch_ = false;  // a /clear abandons a pending 90% crossing cp
  }

  // Clear the per-turn failure latches: they are only meaningful within one
  // auto-continue chain, so they must start fresh once the user gets control
  // back.  Step 9 (normal prompt return) clears them on the fall-through;
  // the eject paths that `continue` past it clear them explicitly.  Clearing
  // also lets /continue trigger a fresh correction / minor self-fix.
  void reset_turn_failure_latches() {
    state_.correction_attempted_this_turn = false;
    state_.minor_tool_error_self_fix_used = false;
    state_.tool_correction_note.clear();
  }

  // Push back on a rejected call instead of dropping to the prompt: feeds the
  // operator's /sloppy text as an ordinary user turn and continues the chain.
  // Once per turn -- a successful correction, or a new prompt, resets the budget --
  // so a model that keeps failing is not scolded indefinitely.  The alias is the
  // source of truth: no second copy of the text to drift out of sync.  Returns
  // false when there is nothing to send (no alias, budget spent, or the turn will
  // not fit), so the caller keeps its eject behavior.
  bool auto_sloppy() {
    if (state_.auto_sloppy_used) return false;
    const auto alias_it = aliases_.find("/sloppy");
    if (alias_it == aliases_.end()) return false;
    const string scold = alias_it->second;
    if (trim_chars(scold, " \t\r\n").empty()) return false;

    // Size the feed before claiming the budget: a turn that does not fit must
    // still eject rather than burn the one scold on nothing.
    const bool close_needed = state_.prev_was_interrupted || position_ends_mid_turn();
    const vector<llama_token> tokens = build_new_user_turn_tokens(scold);
    if (n_past_ + (int)tokens.size() >= (int)cparams_.n_ctx) {
      diag("System: Auto-scold skipped: does not fit in the remaining context. Type '/clear' to reset.", "\033[1;33m");
      return false;
    }

    state_.auto_sloppy_used = true;
    diag("System: Malformed tool call -- sending the operator's /sloppy turn instead of ejecting.", "\033[1;33m");
    if (!feed_user_message(scold)) return false;
    state_.auto_continue = true;
    log_entry("SYSTEM", "Auto-scold sent after a malformed tool call");
    return true;
  }

  // --- Main loop methods ---
  string get_user_input();
  // Terminal is gone (SSH disconnect): block (zero CPU) until a terminal is
  // reattached (the user's Ctrl+C wakes the wait) or SIGTERM asks to quit.
  // Returns true when the terminal is back, false on graceful quit.
  bool wait_for_terminal_reattach();
  Command handle_command(const string& input);
  bool feed_new_user_turn(const string& input);
  bool feed_user_message(const string& input);
  TokenGenerator::Result generate_response(bool is_correction_gen = false);
  // The automatic interrupt mute: pause the server's speech (audio_on_
  // stays true; the unspoken remainder is held server-side), so a
  // /continue can re-speak it (a generation resume) or reopen the
  // speech at the prompt (nothing to resume); a fresh prompt or an
  // explicit /audio releases it unspoken instead.
  void temp_mute_audio();
  // The /audio on|off effect, shared by the terminal command and the
  // browser icon so the two cannot drift.  announce prints the terminal
  // line and is used only by the typed command: a click applies the same
  // state change silently, so it can never interleave with generation
  // output.  Returns false, applying nothing, when browser output is off.
  bool apply_audio(bool on, bool announce);
  // Drain browser-originated audio requests (lim.cmds) and apply them.
  // Non-blocking; called where a tool call has just completed and in the
  // prompt's input wait, so a request is applied as soon as lim can act
  // without ever interrupting the work in flight.
  void poll_browser_audio();
  bool process_tool_call();
  // One-shot tool-call correction cycle (step 8b).  Returns true only
  // when a handoff auto-continues the turn (the main loop keeps
  // going); every ejection and a handoff that ends the turn return
  // false, so the turn falls through to the prompt-return block.
  bool handle_tool_correction();
  bool handle_reincarnate_completion();
  // Push a prompt checkpoint at n_past with the given label and do the
  // per-turn recurrent (R/S) slot bookkeeping (the three-way
  // tool_correction_checkpoint_idx / rs_checkpoint_saved_this_turn logic),
  // keeping the live R/S stack at exactly one slot per prompt_checkpoint.
  // Shared by the end-of-turn checkpoint and the latched 90% crossing.
  void push_turn_checkpoint(int n_past, const string& label);

  // Consolidated /load restore: fast path (V1 cache) + pre-turn canary +
  // bounded retry + slow re-decode fallback + common tail (git check,
  // sampler reset, history, browser status).  Extracted from run() so the
  // canary retry can re-run the fast restore by calling this one function
  // (no logic duplication, no re-injected /load command).
  RestoreStatus perform_restore(const string& rpath);
  // Roll a CLEAN canary back to exactly the restore point: restore the
  // restore-point R/S checkpoint (saved unconditionally by the fast path),
  // truncate the attention KV + R/S position, drop the probe tokens from
  // the tracker, and reset the sampler so the user's turn starts fresh.
  void roll_back_canary(int restore_point);

  // Regenerate the browser transcript from the restored token sequence (called
  // from perform_restore's common tail): re-segment the detokenized
  // conversation and re-emit it so the browser view matches the restored
  // session.  A pure function of the tracker -- no model decode, no tool
  // re-execution (the tool output is read straight from the tokens).  No-op
  // when browser output is disabled or the session holds only the system
  // prompt.
  void replay_browser_transcript();
  // Re-emit one assistant response, routing thinking blocks (think_start..
  // think_end) to the think stream and the rest to the LLM-text stream --
  // the same routing the live generator uses, so the restored view matches.
  void replay_assistant_content(const string& text);
  // Re-emit a user/tool turn: a "[Tool Result]"-prefixed turn becomes a green
  // result box, anything else a blue user-input box.  The result box shows a
  // concise summary rebuilt from the tool call in prev_assistant (the
  // preceding response) rather than the full token content: the live display
  // string is not persisted in saves, and the raw content would flood the
  // transcript with, e.g., the entire read_files output.
  void replay_user_or_tool(const string& content, const string& prev_assistant);

  // --- Member variables ---
  llama_context* ctx_;
  const llama_vocab* vocab_;
  llama_sampler* smpl_;
  common_batch& batch_;
  int& n_past_;
  const llama_context_params& cparams_;
  vector<llama_token> system_tokens_;
  // The text system_tokens_ was built from (build_system_prompt_tokens).
  // Kept in lockstep with the tokens so benchmark modes 1/2 can seed
  // state_.conversation_text after a clear/restore without re-reading disk
  // (and so "prompt file not found, reusing cached prompt" keeps the old
  // pair instead of mixing new text with old tokens).
  string system_prompt_text_;
  SessionState& state_;

  map<string, string> aliases_;
  bool stdin_was_tty_ = false;  // stdin was a tty at session start (see constructor)
  // /input script feeding: when input_active_ is set, get_user_input() reads
  // each non-empty line of input_file_ (opened by /input <file>, path relative
  // to cwd) and returns it as the user input, so the main loop dispatches it
  // normally -- plain lines are fed as prompts and lines starting with '/' run
  // as commands (/save, /load, /clear, ...).  The batch ends, returning to the
  // normal prompt, on EOF or when input_batch_stop_ is latched by a Ctrl+C
  // interrupt (set in feed_new_user_turn / after generate_response, because
  // stop_generation is reset at the top of every loop iteration).
  bool input_active_ = false;
  std::ifstream input_file_;
  string input_path_;
  bool input_batch_stop_ = false;
  int g_auto_continue_depth_;

  // Stack index of the restore-point R/S checkpoint saved by the fast
  // restore path in perform_restore; -1 when the fast path did not run.
  // The canary rollback (roll_back_canary) restores the recurrent state
  // from it -- clean-case only, when the checkpoint is clean.
  int restore_point_ckpt_idx_ = -1;

  // Generation result shared between generate_response and process_tool_call
  TokenGenerator::Result gen_result_;
  string generated_text_;
  int t_count_;
  bool was_mid_tool_call_;
  int max_auto_continue_;


};

// --- get_user_input: readline callback interface with Ctrl+J newline support ---
string ChatSession::get_user_input() {
  string user_input = "";

  // USR1/SIGTERM are blocked process-wide (setup_signals) so no worker thread
  // can steal a poke or a `kill lim`; re-unblock them on the main thread now,
  // before it blocks for input.
  {
    sigset_t main_thread_only{};
    sigemptyset(&main_thread_only);
    sigaddset(&main_thread_only, SIGUSR1);
    sigaddset(&main_thread_only, SIGTERM);
    pthread_sigmask(SIG_UNBLOCK, &main_thread_only, nullptr);
  }

  // /input script feeding: while a batch is active and the previous turn has
  // fully finished (not auto-continuing a tool chain), return the next
  // non-empty line of the script file as the user input.  The main loop then
  // dispatches it normally, so plain lines are prompts and lines starting
  // with '/' run as commands (/save, /load, /clear, ...).  On a Ctrl+C
  // interrupt (input_batch_stop_) or EOF the batch ends and we fall through
  // to the normal prompt below -- the session is NOT quit.
  if (input_active_ && !state_.auto_continue) {
    if (input_batch_stop_) {
      input_batch_stop_ = false;
      input_active_ = false;
      input_file_.close();
      diag("Input stopped; returning to the prompt.", "\033[35m");
    } else {
      string line;
      while (getline(input_file_, line)) {
        line = trim_chars(line, " \t\r\n");
        if (line.empty()) continue;  // skip blank lines
        return line;
      }
      // EOF
      input_active_ = false;
      input_file_.close();
      diag("Input complete (" + input_path_ + "); returning to the prompt.", "\033[35m");
    }
    // Fall through to the normal prompt below.
  }

  // If stdin was a pipe from session start, read lines directly.
  // Empty lines are skipped; EOF returns "/quit" to exit cleanly.
  if (!stdin_was_tty_) {
    if (state_.first_turn_done && state_.last_t_count > 0) {
      diag_speed(n_past_, cparams_.n_ctx, state_.last_t_count,
                 state_.last_elapsed, state_.last_decode_time);
    }
    string line;
    while (getline(cin, line)) {
      if (!line.empty()) return line;
    }
    return "/quit";  // EOF
  }

  if (!state_.auto_continue) {
    // stdin was a tty but is now gone (e.g. the SSH connection dropped):
    // this is not pipe-EOF (that would /quit the session) -- idle-wait
    // instead, until relim reattaches a pty or SIGTERM asks to quit.
    // (Inside the auto-continue guard so a tool-call chain still running
    // when the terminal dies runs to completion first.)
    if (stdin_was_tty_ && !isatty(STDIN_FILENO)) {
      if (!wait_for_terminal_reattach()) {
        return "";  // quit requested; the main loop turns it into /quit
      }
      // Terminal is back: fall through to the readline prompt below.
    }

    // Print Speed from previous generation right before >>> (skip first turn).
    // Deferred here so we have all the information we need.
    if (state_.first_turn_done && state_.last_t_count > 0) {
      // Ensure the diagnostic appears on its own line.
      consoleEnsureNewline();
      diag_speed(n_past_, (int)cparams_.n_ctx, state_.last_t_count,
                 state_.last_elapsed, state_.last_decode_time, true);
    } else if (!state_.first_turn_done && should_output_to_browser()) {
      // First turn: show context position while user types their prompt.
      stream_speed(context_pos(n_past_, (int)cparams_.n_ctx));
    }

    const char* main_p = "\001\033[1;96m\002>>> \001\033[96m\002";

    // Bind Ctrl+J to insert a literal newline instead of accepting the line.
    // In callback mode, \r (Enter/Return) remains bound to accept-line (submit).
    // rl_bind_key('\n') works in xterm but not VS Code (pty translates \n -> \r).
    // For VS Code, the extension sends \x1c (File Separator) for Ctrl+J.
    rl_bind_key('\n', rl_insert_newline);
    rl_bind_key('\x1c', rl_insert_newline);  // File separator = Ctrl+J in VS Code

    bool input_complete = false;
    string captured_line;

    // Callback is invoked by readline when a complete line is available.
    // rl_done is unreliable here because _rl_callback_newline() resets it
    // to 0 before rl_callback_read_char() returns, so we use static
    // variables shared with the callback.
    static string g_captured_line;
    static bool g_input_complete = false;
    g_captured_line.clear();
    g_input_complete = false;

    auto storing_callback = [](char* line) {
      g_captured_line = line ? line : "";
      g_input_complete = true;
      // Suppress _rl_callback_newline() so readline doesn't redraw the
      // prompt after accepting the line.
      rl_linefunc = nullptr;
    };

    // Set screen size BEFORE installing the handler so readline knows
    // the terminal width from the start.  This avoids needing
    // rl_forced_update_display() afterward (which would duplicate the prompt).
    // SIGWINCH resizes during the session are handled by readline internally.
    {
      struct winsize ws;
      if (ioctl(0, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        rl_set_screen_size(ws.ws_row, ws.ws_col);
      }
    }

    rl_callback_handler_install(main_p, storing_callback);

    // Save readline's raw termios so we can restore it after Ctrl+Z / fg.
    // The shell restores cooked mode during suspend; on resume we need to
    // put the terminal back into readline's expected raw-mode state.
    struct termios saved_raw_tios{};
    tcgetattr(STDIN_FILENO, &saved_raw_tios);

    // Event loop: poll for input with select(), check for interrupts
    while (!input_complete) {
      if (g_was_interrupted || g_quit_requested) {
        break;
      }

      // After Ctrl+Z / fg, SIGCONT sets g_was_resumed. The shell has
      // restored cooked terminal mode, so restore readline's raw settings.
      if (g_was_resumed) {
        g_was_resumed = 0;
        tcsetattr(STDIN_FILENO, TCSANOW, &saved_raw_tios);
        rl_forced_update_display();
      }

      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(0, &fds);  // stdin
      // The browser's audio requests (lim.cmds): a click at the prompt has
      // to take effect at once, not on the next keystroke.
      const int cmd_fd = ensure_cmds_fd();
      // pselect takes the highest fd plus one, not a count, so this is
      // cmd_fd + 1 and not 2 (a bare 2 would leave the FIFO unwatched).
      int nfds = 1;
      if (cmd_fd >= 0) {
        FD_SET(cmd_fd, &fds);
        nfds = cmd_fd + 1;
      }

      // Use pselect with an empty signal mask so that SIGCONT (from fg)
      // and SIGINT (Ctrl+C) wake us immediately.  Blocks indefinitely --
      // no timeout needed since signals provide the wakeup.
      sigset_t empty_mask;
      sigemptyset(&empty_mask);

      int ret = pselect(nfds, &fds, nullptr, nullptr, nullptr, &empty_mask);
      if (ret < 0) {
        if (errno == EINTR) continue;
        break;
      }

      if (cmd_fd >= 0 && FD_ISSET(cmd_fd, &fds)) {
        poll_browser_audio();
      }

      if (ret > 0 && FD_ISSET(0, &fds)) {
        rl_callback_read_char();
      }

      // Check our static flag set by the callback instead of rl_done,
      // which gets reset to 0 by _rl_callback_newline() inside
      // rl_callback_read_char() before we can observe it.
      if (g_input_complete) {
        input_complete = true;
      }
    }

    rl_callback_handler_remove();
    rl_unbind_key('\n');  // Restore default \n binding

    // _rl_callback_newline() was suppressed (rl_linefunc = nullptr), so
    // readline left the cursor at the end of the accepted input.

    captured_line = g_captured_line;
    if (!captured_line.empty()) {
      user_input = captured_line;

      if (!user_input.empty()) {
        save_history_safe(".lim_history", user_input);
        int before = history_length;
        add_history(user_input.c_str());
        if (history_length > before) c_count_since_restore_++;
      }
    } else {
      // EOF (Ctrl+D on empty line) -- treat as interrupt/break
      g_was_interrupted = 0;
    }
  }

  // Strip leading whitespace so commands like " /quit" work.
  {
    size_t start = user_input.find_first_not_of(" \t");
    if (start != string::npos) {
      user_input = user_input.substr(start);
    } else if (!user_input.empty()) {
      // Input is entirely whitespace -- treat as empty.
      user_input.clear();
    }
  }

  // Alias expansion: if user_input matches an alias key, replace with its value (single-level only).
  {
    auto alias_it = aliases_.find(user_input);
    if (alias_it != aliases_.end()) {
      user_input = alias_it->second;
    }
  }

  return user_input;
}

// --- wait_for_terminal_reattach: the terminal is gone, keep the session alive ---
bool ChatSession::wait_for_terminal_reattach() {
  const string pid = to_string(getpid());
  diag("Terminal disconnected -- lim stays alive (pid " + pid
       + "). Reconnect from a new terminal with: relim", "\033[35m");
  log_entry("SYSTEM", "Terminal disconnected; waiting for reattach (relim)");
  if (should_output_to_browser()) {
    stream_html("\n\n<div style=\"text-align:center;margin:12px 0;\">"
                "<span style=\"color:#d0a030;font-size:14px;font-weight:bold;\">"
                "Terminal disconnected &mdash; lim stays alive. Reconnect: "
                "<code>relim</code></span>"
                "</div>\n");
  }

  // Wait for the new pty, blocked in the kernel at zero CPU.  Nothing about
  // the reattach reaches lim on its own: `relim` runs `reptyr -s` (without
  // -s, reptyr's tty-fd scan finds nothing to move on a detached lim and it
  // waits forever in its proxy loop), then the user presses Ctrl+C, which
  // reptyr forwards to lim as SIGINT and interrupts this wait.  (Reptyr's
  // own closing SIGCONT occasionally wakes the wait with no input; USR1/
  // SIGTERM are blocked process-wide and unblocked only in the main thread,
  // so a manual poke or `kill lim` always reaches THIS thread.)
  // Never wait on fd 0 itself: a dead pty slave makes select()/poll() report
  // readable (persistent EOF) on every call, spinning at 100% CPU.
  while (!isatty(STDIN_FILENO)) {
    if (g_quit_requested) return false;
    select(0, nullptr, nullptr, nullptr, nullptr);  // wake on SIGINT, SIGUSR1, or SIGTERM
  }

  // A terminal is back (reptyr attached a new pty).  Writes to the dead tty
  // may have left the iostreams in fail state -- clear it so terminal
  // output resumes (the browser was unaffected: it uses the FIFO).
  cout.clear();
  cin.clear();
  diag("Terminal reattached", "\033[32m");
  log_entry("SYSTEM", "Terminal reattached");
  if (should_output_to_browser()) {
    stream_html("\n\n<div style=\"text-align:center;margin:12px 0;\">"
                "<span style=\"color:#7ec87e;font-size:14px;font-weight:bold;\">"
                "Terminal reattached</span>"
                "</div>\n");
  }
  return true;
}

// --- handle_command: detect which command the input represents ---
// Commands must be prefixed with '/'.  /undo takes no argument; /save, /load,
// /delete, and /quit take an optional path argument.

// Match 'rest' (input after '/') against the command table: the exact command
// name, or the name followed by whitespace separating it from its argument.
// Returns the matching table entry, or nullptr if no command name matches.
static const CmdInfo* match_command(const string& rest) {
  for (const auto& c : g_commands) {
    if (!c.name) continue;
    int len = (int)strlen(c.name);
    if (rest.size() == (size_t)len) {
      if (rest == c.name) return &c;
    } else if (rest.size() > (size_t)len && isspace(rest[len])) {
      if (rest.substr(0, len) == c.name) return &c;
    }
  }
  return nullptr;
}

ChatSession::Command ChatSession::handle_command(const string& input) {
  if (input.empty() || input[0] != '/') return Command::NONE;

  // Strip the leading '/'
  string rest = input.substr(1);

  const CmdInfo* c = match_command(rest);
  if (!c) return Command::NONE;

  // Parse optional argument.
  string arg = trim_chars(rest.substr((int)strlen(c->name)), " \t\r\n");
  switch (c->arg) {
    case ArgType::PATH:
      save_prefix_.clear();
      restore_path_.clear();
      delete_path_.clear();
      cd_path_.clear();
      input_path_.clear();
      restore_checkpoints_ = false;
      if (c->cmd == Cmd::SAVE)    save_prefix_   = arg;
      if (c->cmd == Cmd::RESTORE) {
        // Optional trailing flag: "/load <path> --checkpoints"
        restore_checkpoints_ = strip_checkpoints_flag(arg);
        restore_path_ = arg;
      }
      if (c->cmd == Cmd::DELETE)  delete_path_   = arg;
      if (c->cmd == Cmd::QUIT)    save_prefix_   = arg;
      if (c->cmd == Cmd::CD)      cd_path_       = arg;
      if (c->cmd == Cmd::INPUT)   input_path_    = arg;
      return static_cast<Command>(c->cmd);

    case ArgType::NONE:
      save_prefix_.clear();
      restore_path_.clear();
      if (!arg.empty()) {
        diag("/" + string(c->name) + " does not accept arguments", "\033[31m");
        return Command::NONE;
      }
      return static_cast<Command>(c->cmd);

    case ArgType::ONOFF:
      save_prefix_.clear();
      restore_path_.clear();
      audio_on_ = false;
      if (arg == "on") {
        audio_on_ = true;
      } else if (arg != "off") {
        diag("/audio takes 'on' or 'off'", "\033[31m");
        return Command::NONE;
      }
      return static_cast<Command>(c->cmd);
  }
  return Command::NONE;
}

// --- feed_new_user_turn: build and feed the tokens of a new user turn ---
// Shared by feed_user_message (a typed prompt) and the /remind turn (run()
// expands "/remind" to the system prompt text before the feed, so this sees
// plain text): optional turn-end close (the previous turn was interrupted)
// + user turn + assistant prefill.  Keeps the canonical conversation text
// (benchmark modes 1/2) in lockstep.  Returns false if the turn does not fit
// in the context or the feed fails -- in both cases nothing is fed.
bool ChatSession::feed_new_user_turn(const string& input) {
  // Build user turn + assistant prefill using model-type-aware token vectors.
  // Read the close decision BEFORE build_new_user_turn_tokens: it consumes
  // state_.prev_was_interrupted while tokenizing the turn-close, and the
  // text form below needs it.  position_ends_mid_turn() is read-only.
  bool turn_was_closed = state_.prev_was_interrupted || position_ends_mid_turn();
  vector<llama_token> tokens = build_new_user_turn_tokens(input);

  // Benchmark modes 1/2: text form of exactly what the feed below adds, so
  // the canonical conversation text stays in lockstep with the tracker.
  string turn_text;
  if (maintains_conversation_text() && !state_.conversation_text.empty()) {
    turn_text = new_user_turn_text(turn_was_closed, input);
  }

  if (n_past_ + (int)tokens.size() >= (int)cparams_.n_ctx) {
    string ctx_diag = context_limit_diag(n_past_, state_.last_n_past, tokens.size());
    diag("Context Limit Reached! Cannot process input" + ctx_diag + ". Type '/clear' to reset.", "\033[31m");
    return false;
  }

  if (!feed_tokens_impl(tokens)) {
    if (stop_generation) {
      diag("Input Evaluation Interrupted", "\033[31m");
      if (input_active_) input_batch_stop_ = true;  // Ctrl+C during a /input feed stops the batch
      stop_generation = 0;
    }
    return false;
  }

  // The feed succeeded: keep the canonical text in lockstep (only when it
  // is currently valid -- an empty text is rebuilt from the tracker by the
  // next mode 1/2 turn instead of being appended to stale state).
  if (!turn_text.empty()) state_.conversation_text += turn_text;

  // Log user input tokens to token_log when debug is enabled
  log_tokens("FEED USER_INPUT", tokens, ctx_);
  return true;
}

// --- feed_user_message: construct and feed user message tokens ---
bool ChatSession::feed_user_message(const string& input) {
  // If user provides regular input (not "continue"), clear any pending tool interrupt state.
  if (!state_.auto_continue) state_.tool_interrupt_pending = false;
  if (!state_.auto_continue) held_call_pending_ = false;  // a new prompt abandons a paused call
  if (!state_.auto_continue) state_.partial_tool_text.clear();  // abandoned partial would otherwise be prepended to the next executed call
  if (!state_.auto_continue) state_.thinking_block_open = false;
  if (!state_.auto_continue) {
    log_entry("USER", input);
    stream_user_input_html(input);
  }
  return feed_new_user_turn(input);
}

// The automatic interrupt mute (see the declaration): the server keeps
// the unspoken remainder held.  No console message: this is the
// automatic interrupt mute, not an /audio command (the log entry stays
// for the record).
void ChatSession::temp_mute_audio() {
  stream_audio("pause");
  log_entry("SYSTEM", "Audio output off");
  audio_suppressed_ = true;
}

// The /audio on|off effect (see the declaration).  audio_on_ is set here
// so both callers land on the same state: the typed command has already
// set it while parsing the argument, and the browser path has nowhere
// else to set it.
bool ChatSession::apply_audio(bool on, bool announce) {
  if (!should_output_to_browser()) return false;
  audio_on_ = on;
  stream_audio(on ? "on" : "off");
  audio_suppressed_ = false;  // the explicit toggle re-synced the server
  // The log names the source: a browser click is not a typed /audio, and
  // the session log should not blur the two.  The console line is for the
  // typed command only -- a click's would interleave with generation
  // output (the log entry stays for the record, as with the interrupt
  // mute).
  log_entry("SYSTEM", string("Audio output ") + (on ? "on" : "off") +
                      (announce ? string() : " (browser click)"));
  if (announce) {
    diag("Audio output " + string(on ? "enabled" : "disabled"), "\033[1;32m");
  }
  return true;
}

// Apply any browser-originated audio request (see the declaration).  The
// state travels absolutely (one byte naming on or off, never a flip), so a
// repeat click or a second tab cannot disagree with the first.
void ChatSession::poll_browser_audio() {
  const string want = poll_audio_request();
  if (want.empty()) return;
  apply_audio(want == "on", false);
}

// --- generate_response: invoke TokenGenerator and update state ---
TokenGenerator::Result ChatSession::generate_response(bool is_correction_gen) {
  // The interrupted turn's temporary mute (audio_suppressed_): reopen
  // the server's gate before this turn's text.  A /continue (the
  // audio_resume_ flag) sends "resume": the server speaks the held
  // unspoken remainder, then this turn's text, so the speech picks up
  // where it stopped.  A fresh prompt sends "on": the remainder is
  // released unspoken (the display catches up) and the new turn is
  // spoken.
  if (audio_on_ && audio_suppressed_) {
    audio_suppressed_ = false;
    stream_audio(audio_resume_ ? "resume" : "on");
    audio_resume_ = false;
    // No console message: this is the automatic re-open after an
    // interrupted turn, not an /audio command (the log entry stays for
    // the record).
    log_entry("SYSTEM", "Audio output on");
  }

  // Reset terminal color to default before LLM text starts printing.
  // Readline draws the >>> prompt in cyan; without this reset, all LLM output
  // would appear in cyan.
  if (should_output_to_stdout()) {
    cout << "\033[0m";
    cout.flush();
    // \033[0m is an escape sequence, not a newline.
    // Don't change g_stdout_ended_with_newline - escape codes don't affect cursor position.
  }

  if (!state_.auto_continue) g_auto_continue_depth_ = 0;

  // Reset sampler between user turns so the penalties ring buffer starts
  // fresh.  Only generated tokens are tracked (user input goes through
  // feed_tokens_impl, not the sampler chain), so repetition penalties
  // apply only to what the model itself produces this turn.
  if (!state_.auto_continue) {
    llama_sampler_reset(smpl_);
  }

  // Zero the turn's decode-phase counters (LIM_MTP_TIMING) here rather than at
  // the report below, so the prompt prefill -- which runs before generate() --
  // stays out of the first turn's numbers.
  g_mtp_timings.reset();
  mtp_perf_reset(ctx_, g_mtp ? g_mtp->draft_ctx() : nullptr);

  // Compute turn timeout from environment
  static constexpr double DEFAULT_TURN_TIMEOUT_SEC = 3600.0;
  const char* timeout_env = getenv("LIM_TURN_TIMEOUT");
  double turn_timeout_sec = DEFAULT_TURN_TIMEOUT_SEC;
  if (timeout_env != nullptr && strlen(timeout_env) > 0) {
    char* endp = nullptr;
    double val = strtod(timeout_env, &endp);
    if (*endp == '\0') turn_timeout_sec = val;
  }
  if (turn_timeout_sec < 5.0) turn_timeout_sec = DEFAULT_TURN_TIMEOUT_SEC;

  static constexpr int DEFAULT_MAX_AUTO_CONTINUE = 500;
  const char* max_auto_env = getenv("LIM_MAX_AUTO_CONTINUE");
  max_auto_continue_ = (max_auto_env != nullptr && strlen(max_auto_env) > 0) ? atoi(max_auto_env) : DEFAULT_MAX_AUTO_CONTINUE;
  if (max_auto_continue_ < 5) max_auto_continue_ = DEFAULT_MAX_AUTO_CONTINUE;

  // When resuming mid-tool-call via state.tool_interrupt_pending, initialize tracking
  // variables to reflect that we are already inside a tool call.
  was_mid_tool_call_ = state_.tool_interrupt_pending;
  state_.tool_interrupt_pending = false;

  // When resuming mid-think (interrupted inside an open thinking block), the
  // generator starts in thinking mode: the opening tag is already in the
  // context, and the viewer is reminded via the SEG_THINK of the first chunk.
  bool was_mid_thinking_block = state_.thinking_block_open;
  state_.thinking_block_open = false;

  // The turn's recurrent checkpoint slot is saved lazily by the on_tool_start
  // hook (passed to TokenGenerator below), right after the FUNC_START token is
  // fed -- the only point where "right before the tool-call body" is reachable.
  // If a generation produces no tool call, no slot activity happens; the
  // end-of-turn block pushes one if the whole turn used none.
  // Per-turn flags reset only on the first generate_response() of a turn;
  // subsequent calls (auto-continue, correction cycle) preserve the existing
  // checkpoint index so rollback still works.
  if (!is_correction_gen && state_.tool_correction_checkpoint_idx < 0) {
    state_.has_tool_correction_checkpoint = false;
    state_.correction_attempted_this_turn = false;
    state_.minor_tool_error_self_fix_used = false;
  }

  auto start = chrono::high_resolution_clock::now();


  // --- TOKEN GENERATION via TokenGenerator class ---
  // The on_tool_start hook fires right after the FUNC_START token is fed+decoded:
  // it (re)saves the turn's recurrent checkpoint slot at that exact position and
  // sets tool_correction_n_past to match, so a later correction rollback restores
  // recurrent state from exactly where seq_rm truncates the attention cache.
  // The correction's own regeneration (is_correction_gen) gets no hook: it must
  // not touch the slot or the target, or a second correction attempt on the same
  // call would roll back incorrectly.
  std::function<void(bool lockstep)> on_tool_start;
  if (!is_correction_gen) {
    on_tool_start = [this](bool lockstep) {
      llama_memory_t mem = llama_get_memory(ctx_);
      if (state_.tool_correction_checkpoint_idx < 0) {
        // First FUNC_START of this turn: create the slot.
        state_.tool_correction_checkpoint_idx =
          (int)state_.prompt_checkpoints.size() - state_.checkpoint_stack_offset;
      }
      if (lockstep) {
        // R/S state is at n_past_: safe to save/overwrite the checkpoint.
        if (state_.rs_checkpoint_saved_this_turn) {
          llama_memory_rs_checkpoint_overwrite(mem, 0,
                                               (uint32_t)state_.tool_correction_checkpoint_idx);
        } else {
          llama_memory_rs_checkpoint_save(mem, 0);
          state_.rs_checkpoint_saved_this_turn = true;
        }
        state_.has_tool_correction_checkpoint = true;
      } else {
        // R/S state is ahead of n_past_ (uncommitted verify cells):
        // a checkpoint from an earlier position would be stale for
        // this target -- mark the fast rollback path as unavailable
        // (the correction rollback re-decodes the suffix from the
        // newest prompt checkpoint instead; never a full-context
        // re-decode).
        state_.has_tool_correction_checkpoint = false;
      }
      // Always update the rollback target: n_past_ is correct
      // regardless of whether the R/S state is in lockstep.
      state_.tool_correction_n_past = n_past_;
      log_tc_npast_set();
    };
  }
  TokenGenerator tg(ctx_, vocab_, smpl_, batch_, n_past_, cparams_,
                    turn_timeout_sec, was_mid_tool_call_, state_.last_n_past,
                    last_context_,
                    &state_.all_context_tokens, state_.last_feed_time,
                    state_.reincarnate_mode, on_tool_start,
                    was_mid_thinking_block);
  gen_result_ = tg.generate();

  if (gen_result_.prefix_redecoded) {
    // spec_rollback_redecode cleared the main memory: the live R/S
    // checkpoint stack is gone.  Reset the bookkeeping exactly as the
    // /undo re-decode fallback does -- all historical checkpoints are
    // non-live (offset = size), no slot, no provisional interrupt
    // checkpoint.  The end-of-turn block pushes the turn's entry at
    // live slot 0, restoring the one-entry-per-checkpoint invariant.
    state_.checkpoint_stack_offset = (int)state_.prompt_checkpoints.size();
    state_.tool_correction_checkpoint_idx = -1;
    state_.rs_checkpoint_saved_this_turn = false;
    state_.interrupted_checkpoint_idx = -1;
    state_.has_tool_correction_checkpoint = false;
  }

  // Signal the viewer that generation is complete so it can render
  // remaining raw tails (no arbitrary timeout needed).  Skipped on the
  // 90% force-end: the mid-turn checkpoint must be totally transparent
  // to the browser, as it is to the LLM and the console.  A
  // SEG_TURN_END here would prematurely collapse an open thinking
  // block that the auto-resumed generation continues into, and a
  // collapsed incomplete block cannot be reopened until completion.
  // The thinking-simulation tripwire abort needs the same treatment:
  // the recovery flow injects a "continue" user turn and auto-continues,
  // so the resumed generation continues into the open thinking block
  // too.  The injection must stay invisible to the viewer -- a
  // SEG_TURN_END here would collapse the block and hide the resumed
  // output until the turn's final completion.  (If the recovery
  // exhausts its budget or fails to feed "continue" and ejects to the
  // prompt instead, the block stays open until the next user input,
  // which renders the raw tail and collapses it as any other
  // non-thinking segment does.)
  // A generation that ends in a tool call (complete or stuck) needs it
  // as well: the turn continues -- the tool executes and auto-continues,
  // or the correction cycle regenerates -- and nothing is streamed
  // between this segment and the next generation.  If the call sat
  // inside a still-open thinking block, the next generation's thinking
  // coalesces into this segment's block in the viewer; a SEG_TURN_END
  // here would collapse it first and hide the correction's diagnostic
  // thinking until the turn's final completion.  (A valid call's
  // result streams as a non-thinking segment, which collapses the
  // block as SEG_TURN_END would; an ejection leaves it open until the
  // next user input, as in the tripwire case.)

  if (!gen_result_.ctx_limit_interrupt && !gen_result_.thinking_sim_abort &&
      !gen_result_.has_tool_call && !gen_result_.stuck_in_tool_call) {
    // The temporary mute (audio_on_ stays true; the server KEEPS the
    // unspoken remainder): the paragraph-boundary scan finds the "pause"
    // while the speech is running and stops it at the boundary.  The
    // next generate_response reopens the gate: a /continue that resumes
    // a generation speaks the held remainder first, then the resumed
    // text; a /continue with nothing to resume reopens the speech at
    // the prompt; a fresh prompt releases the remainder unspoken and
    // speaks the new turn.
    if (audio_on_ && gen_result_.was_interrupted) {
      // Interrupted turn: mute the server's speech.
      temp_mute_audio();
    }
    pipe_write(&SEG_TURN_END, 1);
    if (audio_on_ && !gen_result_.was_interrupted) {
      // Defer the return to the user prompt until the browser has the
      // whole turn: with audio off the server releases every paragraph
      // immediately, so the browser already has the turn and the prompt
      // must not be gated on the event round-trip.
      // The turn completed, but the speech may still be playing: a
      // Ctrl+C that cancels the wait mutes the audio tail the same way
      // (the prompt lands immediately either way).
      if (wait_prompt_ready()) {
        temp_mute_audio();
      }
    }
  }

  generated_text_ = gen_result_.text;
  t_count_ = gen_result_.token_count;

  // Benchmark modes 1/2: the generated tokens just landed in the tracker;
  // append their streamed text (the same text a text-based chatbot or
  // llama-server's client would send back on the next turn).  Its
  // re-tokenization may drift from the sampled tokens -- that is the real
  // drift the prefix match measures.  Interrupted generations append their
  // partial text, which matches the partial tracker.
  // A non-recovered EOG termination feeds the EOG token into the tracker
  // WITHOUT appending its piece to the streamed text (the break precedes
  // the detokenize block in TokenGenerator): mirror that piece here, or the
  // next turn's re-tokenization comes up one token short at every turn
  // boundary -- a systematic "drift" the old detokenize path reproduced
  // for free.
  if (maintains_conversation_text() && !state_.conversation_text.empty()) {
    string turn_text = gen_result_.text;
    // The tripwire break (and its racing-interrupt resolution) leaves the
    // break token's piece in `text` without feeding it: truncate it so the
    // canonical text mirrors the fed tokens exactly -- the next mode 1/2
    // re-tokenization then matches the tracker with no drift re-decode, and
    // the model never conditions on the unfed tail (as in mode 0).
    if (gen_result_.unfed_tail_len > 0) {
      turn_text.erase(turn_text.length() - gen_result_.unfed_tail_len);
    }
    if (gen_result_.ended_on_eog) {
      turn_text += common_token_to_piece(vocab_, llama_vocab_eot(vocab_), true);
    }
    state_.conversation_text += turn_text;
  }

  // Handle mid-tool-call state saving (regardless of exit reason).
  // A silent-loop abort (stuck_in_tool_call) is excluded: the correction cycle
  // rolls back to right after FUNC_START, so no resume state is needed -- and
  // any stale partial text from a previous interrupted generation would corrupt
  // ToolExecutor's extraction of the injected call.
  if (gen_result_.stuck_in_tool_call) {
    state_.partial_tool_text.clear();
  } else if (gen_result_.tool_start != string::npos && gen_result_.tool_end == string::npos) {
    state_.tool_interrupt_pending = true;
    if (was_mid_tool_call_) {
      state_.partial_tool_text = state_.partial_tool_text + generated_text_;
    } else {
      state_.partial_tool_text = generated_text_.substr(gen_result_.tool_start);
    }
  }

  // Update session state based on exit reason
  if (gen_result_.was_interrupted) {
    state_.prev_was_interrupted = true;
    state_.auto_continue = false;
    state_.reincarnate_mode = false;
    // Interrupted inside an open thinking block: /continue must resume in
    // thinking mode (see the consume at the top of this function).
    state_.thinking_block_open = gen_result_.was_in_thinking_block;
  } else if (gen_result_.early_exit) {
    state_.auto_continue = false;
    state_.reincarnate_mode = false;
  } else if (!gen_result_.has_tool_call) {
    // Normal EOG
    state_.prev_was_interrupted = false;
    if (state_.reincarnate_first_turn) {
      // LLM hit EOG prematurely on the first turn after reincarnate.
      // Auto-continue so it can produce a full response rather than
      // dropping to the prompt and requiring the user to type /continue.
      state_.reincarnate_first_turn = false;
      // Keep auto_continue = true so generation resumes immediately.
    } else {
      state_.auto_continue = false;
    }
  }

  auto end = chrono::high_resolution_clock::now();
  const double gen_elapsed = chrono::duration<double>(end - start).count();

  // TokenGenerator::generate() already flushes remaining unprinted text to
  // stdout with a trailing newline, so the speed diagnostic in get_user_input()
  // will naturally appear on its own line.

  state_.last_t_count = t_count_;
  state_.last_elapsed = gen_elapsed + state_.last_feed_time;
  state_.last_decode_time = gen_result_.decode_time;
  state_.last_n_past = n_past_;
  state_.first_turn_done = true;

  // Per-turn MTP acceptance stats (benchmark: compare against mode 0 runs).
  if (g_mtp) {
    std::string mtp_stats;
    if (g_mtp->stats_line(mtp_stats)) {
      if (tps_log.is_open()) {
        tps_log << mtp_stats;
      }
      if (is_debug) {
        diag(std::string("MTP this turn: ") + mtp_stats, "\033[90m");
      }
      g_mtp->reset_stats();
    }
  }

  // Per-turn decode-phase timing (LIM_MTP_TIMING=1): which of the three decodes
  // the turn's time goes to. Reported with and without MTP, so the same phases
  // can be compared against the mode 0 baseline.
  if (mtp_timings_enabled()) {
    const std::string timings = g_mtp_timings.line() + " || " +
                                mtp_perf_line(ctx_, g_mtp ? g_mtp->draft_ctx() : nullptr);
    if (tps_log.is_open()) {
      tps_log << "# MTP timing: " << timings << "\n";
    }
    diag(std::string("MTP timing: ") + timings, "\033[90m");
  }

  // Flush TPS log so data is durable after each turn
  tps_log.flush();

  if (stop_generation) {
    stop_generation = 0;
    state_.auto_continue = false;
  }

  return gen_result_;
}

// --- process_tool_call: execute tool via ToolExecutor if needed ---
bool ChatSession::process_tool_call() {
  bool trigger_tool_execution = gen_result_.has_tool_call;
  size_t tool_start = gen_result_.tool_start;
  size_t tool_end = gen_result_.tool_end;

  if (trigger_tool_execution && tool_start != string::npos && tool_end != string::npos) {
    // The turn's recurrent checkpoint was already saved by the on_tool_start
    // hook right after FUNC_START was fed -- do NOT touch the checkpoint
    // bookkeeping here: by the time process_tool_call runs, n_past is already
    // past the call, so saving now would desync the rollback (checkpoint
    // position != tool_correction_n_past).  Likewise do NOT overwrite
    // has_tool_correction_checkpoint: the hook already set it to the slot's
    // actual state (a non-lockstep FUNC_START skips the push), and forcing
    // true here would hide that and let the correction path roll back to a
    // slot that was never pushed.

    // LIM_TTS_SYNC: run the call only once the browser has caught up -- the
    // same gate the >>> prompt waits on, at a sync point instead of a turn
    // end -- so the spoken preamble reaches the page (and is heard) before
    // the tool's output starts.  A dead server or a closed gate fails open
    // inside the wait.  Ahead of the logging below, so a pause returns to the
    // prompt without having logged a call it did not run (the resume logs it
    // once, when it does).
    if (tts_sync_ && audio_on_ && !gen_result_.was_interrupted) {
      if (wait_display_synced()) {
        // Ctrl+C paused the turn during the hold: nothing has been dispatched,
        // so this is a pause, not a cancellation -- return to the prompt with
        // the call still pending (/continue runs it and carries on as if the
        // wait had simply ended).  Mute the speech for the pause (the resume
        // reopens it and re-speaks the held remainder), and end an /input batch
        // on it.  No SEG_TURN_END: the turn continues after the resume, and a
        // turn end here would collapse a think block the resumed generation
        // carries on inside (as generate_response skips it for every return
        // that a tool call continues).  A call already EXECUTING is a
        // different case: that interrupt cancels it through the tool executor's
        // own path.
        held_call_pending_ = true;
        temp_mute_audio();
        if (input_active_) input_batch_stop_ = true;
        state_.prev_was_interrupted = true;
        state_.auto_continue = false;
        state_.reincarnate_mode = false;
        state_.thinking_block_open = gen_result_.was_in_thinking_block;
        return false;
      }
    }

    // Log the assistant's preamble text (text before the tool call) so it
    // appears in the chat log just like it does in the browser.
    if (tool_start > 0) {
      string preamble = generated_text_.substr(0, tool_start);
      log_entry("ASSISTANT", preamble);
    }

    // Log the tool call itself so the chat log shows what was invoked.
    // Write directly (not via log_entry) to preserve FUNC_START/FUNC_END tags.
    {
      string tool_call = generated_text_.substr(tool_start, tool_end - tool_start + string(FUNC_END).length());
      if (chat_log.is_open()) {
        chat_log << "=== TOOL_CALL ===\n" << tool_call << "\n\n";
        chat_log.flush();
      }
    }

    // Mark that we've logged assistant output this turn so step 12 doesn't duplicate.
    assistant_logged_this_turn_ = true;

    string full_generated = generated_text_;

    auto tool_result = ToolExecutor::execute(
      state_, generated_text_, full_generated,
      tool_start, tool_end, was_mid_tool_call_,
      [this](string text) { return tokenize(text); },
      [this](const vector<llama_token>& toks) { return feed_tokens_impl(toks); },
      ctx_, n_past_, cparams_,
      g_auto_continue_depth_, max_auto_continue_
      );

    // A browser audio request that arrived during this tool call is applied
    // here: the call has completed, so nothing in flight is interrupted.
    poll_browser_audio();

    if (tool_result.should_auto_continue) {
      return true; // Signal to continue outer loop
    }

    // Tool-call correction: feed system prompt reminder, generate once,
    // parse for a valid tool call, roll back to the tool-correction
    // checkpoint (fast slot path, or the prompt-anchor suffix re-decode
    // when the slot is stale), and inject the good tool call + its output
    // cleanly.
    if (tool_result.needs_correction) {
      state_.tool_correction_mode = true;
      // Return false so we fall through to step 8b in the same iteration,
      // where the correction cycle is handled before generating again.
    }
  }

  return false;
}

// --- handle_tool_correction: one-shot tool-call correction cycle (step 8b) ---
// Feeds the system prompt, waits for a valid tool call, rolls back,
// injects the clean call into the Assistant field, then hands off to
// process_tool_call for execution.  In a fresh context (no prompt
// checkpoints yet -- first turn) there is nothing to roll back to: the
// clean call is executed in place where the correction regeneration
// left it (bad call + correction prompt stay in the LLM's history; it
// sees its own self-correction).  Returns true only when a handoff's
// process_tool_call auto-continues the turn (the main loop keeps
// going); every ejection and a handoff that ends the turn return
// false, and the main loop falls through to the prompt-return block,
// which records the turn's checkpoint at the ejection/turn-end
// position like any other turn end.
bool ChatSession::handle_tool_correction() {
  state_.tool_correction_mode = false;

  // Prefer the diagnosis detection produced for this very call: execute_tool_call
  // names the tool, the defect, and often the remedy.  A call written in the
  // native protocol is named by native_protocol_error -- that covers the calls
  // whose parsing never got far enough to produce a diagnosis of its own.  The
  // fallback is last resort only, and stays tool-agnostic: only four of the six
  // tools have a path/paths parameter, so naming one sends the others hunting for
  // a parameter they never wrote, and the function tag is never what is missing.
  string note = state_.tool_correction_note;
  state_.tool_correction_note.clear();
  if (note.empty()) note = native_protocol_error(gen_result_.text);
  if (note.empty()) {
    note = "A parameter is missing its closing tag, so everything after it was read as that parameter's value.";
  }
  // Base prompt only (no localprompt/cwd/date): the cycle rolls this feed back
  // once it has a clean call, so the message stays compact.
  string correction_msg = build_tool_correction_message(note);

  vector<llama_token> correction_tokens = build_tool_result_turn(ctx_, correction_msg);
  if (n_past_ + (int)correction_tokens.size() < (int)cparams_.n_ctx) {
    if (!feed_tokens_impl(correction_tokens)) {
      // The correction prompt could not be fully decoded: n_past_
      // is synced to the partial KV and the token tracker stays
      // short of it -- continuing would regenerate from a broken
      // context and desync save/restore.  Eject to the prompt.
      diag("System: Tool correction aborted: failed to feed correction prompt. Type '/clear' to reset.", "\033[1;31m");
      state_.conversation_text.clear();
      state_.auto_continue = false;
      reset_turn_failure_latches();
      return false;
    }
    log_tokens("FEED TOOL_CORRECTION", correction_tokens, ctx_);

    // Generate once -- LLM produces corrected tool call.
    gen_result_ = generate_response(/*is_correction_gen=*/true);
    generated_text_ = gen_result_.text;

    // If valid, roll back to checkpoint, inject good call, hand off to process_tool_call.
    if (gen_result_.has_tool_call && gen_result_.tool_start != string::npos && gen_result_.tool_end != string::npos) {
      // Extract and validate the corrected tool call before injecting it.
      // The parser only checks the call's structure; we must verify the tool name
      // and parameters are actually correct to avoid injecting another bad call.
      string corr_text = gen_result_.text;
      size_t cs = gen_result_.tool_start;
      size_t ce = gen_result_.tool_end;
      string corr_tool_call_raw = corr_text.substr(cs, ce - cs + string(FUNC_END).length());
      if (!validate_tool_call(corr_tool_call_raw)) {
        // Prefer pushing back over ending the turn: the operator's own words, fed
        // as a user turn -- what typing /sloppy by hand would do here.
        if (auto_sloppy()) {
          // The correction prompt and the rejected call are in the tracker but not
          // in the canonical text; clearing lets a benchmark-mode turn rebuild it
          // from the tracker instead of appending to a stale base.
          state_.conversation_text.clear();
          return false;
        }
        diag("System: Correction produced another invalid tool call. Ejecting to prompt.", "\033[1;31m");

        // Eject WITHOUT rolling back: a rollback would leave the
        // context at a weird place (right after FUNC_START, mid
        // tool call with no body), and the rollback itself is the
        // unstable part (a failed seq_rm falls back to the
        // prompt-anchor suffix re-decode, or aborts the turn if
        // no anchor exists).  The failed correction stays in
        // the LLM's history; it recovers on the next turn.
        // has_tool_correction_checkpoint is left as the hook
        // set it.  MTP is untouched: no rollback, so the mirror
        // stays in lockstep.  The ejection falls through to the
        // prompt-return block, which records the turn's
        // checkpoint at the ejection position and finalizes the
        // tool-correction slot there (overwrite in place when
        // the hook pushed it, fresh push otherwise).
        state_.conversation_text.clear();  // fed correction prompt is not in it; rebuild from tracker
        state_.auto_continue = false;
        reset_turn_failure_latches();
        return false;
      }
      diag("System: Tool correction successful, injecting clean tool call.", "\033[35m");
      // A recovered chain earns a fresh scold budget: this malformation was fixed,
      // so a later one in the same turn is not the same failure.
      state_.auto_sloppy_used = false;

      if (state_.prompt_checkpoints.empty()) {
        // Fresh context (no prompt checkpoints yet -- first turn):
        // no rollback anchor exists (and the slot may be stale
        // after a non-lockstep MTP FUNC_START), so skip the
        // rollback entirely and execute the clean call in place:
        // the correction regeneration above already emitted it
        // into the context, and gen_result_ points at it -- the
        // handoff below runs it directly, like a normal tool
        // call.  The bad call and the correction prompt stay in
        // the LLM's history; it simply sees its own
        // self-correction.  No sampler reset (nothing was rolled
        // back: the penalty ring matches the context).  The
        // checkpoint slot is left as the hook set it (the
        // turn-end block reuses or overwrites it, as on the
        // no-rollback eject paths), and MTP is untouched (no
        // rollback: the mirror stays in lockstep).
        state_.conversation_text.clear();  // fed correction prompt is not in it; rebuild from tracker
        // This call's correction attempt is consumed, and a
        // future malformed call in this chain gets a fresh
        // attempt.
        state_.correction_attempted_this_turn = false;

        // Hand off to process_tool_call: true auto-continues the
        // turn (the main loop keeps going); false ends the turn
        // (the main loop falls through to the prompt-return block).
        return process_tool_call();
      } else {
        // Roll back to the tool-correction checkpoint (removes bad call + system prompt + correction).
        // rc: 0 = fast seq_rm (the slot holds the R/S state for the
        // target: the FUNC_START was in lockstep), 2 = prompt-checkpoint
        // anchor + suffix re-decode (the slot is stale/absent after a
        // non-lockstep MTP FUNC_START, or seq_rm failed: the R/S state
        // is rebuilt from a valid prompt checkpoint; the re-decode ends
        // at the same FUNC_START, so the slot, if pushed, still holds
        // the R/S state for exactly this position and the end-of-turn
        // overwrite reuses it), -1 = no anchor available -- the turn
        // ejects to the prompt instead of paying for a full-context
        // re-decode.
        int rollback_rc = rollback_to_tool_checkpoint(true);
        if (rollback_rc < 0) {
          // The rollback could not complete without a full-context
          // re-decode, which we never do: eject to the prompt.  The
          // failed correction stays in the LLM's history; /clear
          // recovers fully.
          state_.conversation_text.clear();  // fed correction prompt is not in it; rebuild from tracker
          state_.auto_continue = false;
          reset_turn_failure_latches();
          return false;
        }

        // Inject the corrected tool call into the Assistant field.
        // The rollback above left context ending in [preamble][FUNC_START],
        // so feed ONLY the call body (drop the leading FUNC_START -- it is
        // already in context).  Keep the full string (with FUNC_START) for
        // ToolExecutor parsing below.
        string corr_preamble = (cs > 0) ? corr_text.substr(0, cs) : "";
        vector<llama_token> inj_tokens = tokenize(corr_tool_call_raw.substr(string(FUNC_START).length()));
        if (!feed_tokens_impl(inj_tokens)) {
          // The clean call could not be fully decoded: n_past_ is
          // synced to the partial KV and the tracker is short --
          // executing the tool now would corrupt the context.
          // The rollback already ran, so the context ends right
          // after FUNC_START; eject to the prompt.
          diag("System: Tool correction aborted: failed to feed injected tool call. Type '/clear' to reset.", "\033[1;31m");
          state_.conversation_text.clear();
          state_.auto_continue = false;
          reset_turn_failure_latches();
          return false;
        }
        log_tokens("FEED TOOL_CORRECTION_INJECT", inj_tokens, ctx_);

        // Set up gen_result_ to reflect the injected call.
        generated_text_ = corr_preamble + corr_tool_call_raw;
        gen_result_.tool_start = corr_preamble.length();
        size_t fe_pos = corr_tool_call_raw.find(string(FUNC_END));
        gen_result_.tool_end = corr_preamble.length() + (fe_pos != string::npos ? fe_pos : corr_tool_call_raw.length());
        was_mid_tool_call_ = false;

        // Reset sampler: the penalty ring buffer contains stale tokens
        // from the correction phase that were rolled back.
        llama_sampler_reset(smpl_);

        // Reset correction flags so that if this injected call also fails,
        // another correction cycle can run.  Do NOT touch the checkpoint
        // slot or tool_correction_n_past here: both still point at "right
        // after FUNC_START" (where the rollback left context), so a second
        // correction attempt on the same call rolls back to exactly the
        // same position with a matching recurrent state.  The turn-end
        // block overwrites the slot with the final state when this turn
        // completes.  After the anchor re-decode (rc 2) the slot is still
        // stale/absent for the target even though the live state was
        // rebuilt -- clear the flag so a second correction takes the
        // anchor path again instead of restoring a stale slot (rc 0
        // leaves the slot valid, as it already was).
        state_.has_tool_correction_checkpoint = (rollback_rc == 0);
        // The corrected call passed validate_tool_call, which mirrors
        // the execution checks, so it cannot come back malformed: this
        // call's correction attempt is consumed, and a future malformed
        // call in this chain gets a fresh attempt.
        state_.correction_attempted_this_turn = false;

        // Hand off to process_tool_call: true auto-continues the
        // turn (the main loop keeps going); false ends the turn
        // (the main loop falls through to the prompt-return block).
        return process_tool_call();
      }
    } else {
      // A thinking-simulation tripwire during the correction
      // regeneration is a distinct failure (the model simulated the
      // conversation instead of re-issuing the call); say so.  The
      // main-loop recovery flow does not apply here -- this is the
      // one-shot correction generation -- so the turn simply ejects
      // with the aborted text left in the context (state is
      // self-consistent: the tripwire token was never fed).
      // Same preference as above: push back with the operator's turn first.
      if (auto_sloppy()) {
        state_.conversation_text.clear();
        state_.correction_attempted_this_turn = false;
        return false;
      }
      diag(std::string("System: Correction failed to produce valid tool call") +
           (gen_result_.thinking_sim_abort ? " (thinking-simulation tripwire tripped)" : "") +
           ". Ejecting to prompt.", "\033[1;31m");

      // Eject WITHOUT rolling back: a rollback would leave the
      // context at a weird place (right after FUNC_START, mid
      // tool call with no body), and the rollback itself is the
      // unstable part (a failed seq_rm falls back to the
      // prompt-anchor suffix re-decode, or aborts the turn if
      // no anchor exists).  The failed correction stays in
      // the LLM's history; it recovers on the next turn.
      // has_tool_correction_checkpoint is left as the hook set
      // it.  MTP is untouched: no rollback, mirror in lockstep.
      // The ejection falls through to the prompt-return block,
      // which records the turn's checkpoint at the ejection
      // position and finalizes the tool-correction slot there
      // (overwrite in place when the hook pushed it, fresh push
      // otherwise).
      state_.conversation_text.clear();  // fed correction prompt is not in it; rebuild from tracker
      state_.auto_continue = false;
      // Returning control to the user prompt: the correction latch is only
      // meaningful within one auto-continue chain (step 9 clears it on the
      // fall-through).
      state_.correction_attempted_this_turn = false;
    }
  } else {
    // The correction prompt (full system prompt) itself doesn't fit in the
    // remaining context, so no correction is possible without exceeding the
    // limit. Eject to the prompt with an explanation rather than failing silently.
    diag("System: Tool correction aborted: correction prompt does not fit in remaining context (" + std::to_string(correction_tokens.size()) + " tokens needed, " + std::to_string(cparams_.n_ctx - n_past_) + " available). Type '/clear' to reset.", "\033[1;33m");
    reset_turn_failure_latches();
  }
  // The turn ends here: the paths that reach this point either
  // ejected without rolling back (no valid call, correction prompt
  // does not fit) or handed off to a process_tool_call that did
  // not auto-continue.  The ejection/turn-end position is a
  // consistent prompt return, so the main loop falls through to
  // the prompt-return block, which records the turn's checkpoint
  // at this position like any other turn end.
  return false;
}

// --- handle_reincarnate_completion: post-generation reincarnate logic ---
bool ChatSession::handle_reincarnate_completion() {
  if (!state_.reincarnate_mode || state_.auto_continue) return false;

  state_.reincarnate_mode = false;

  string userprompt_path = LIM_CONFIG_DIR + "/userprompt";

  ifstream userprompt_file(userprompt_path);
  if (!userprompt_file.is_open()) {
    diag("Reincarnate failed: LLM did not write " + userprompt_path + ". Session will not be reincarnated.", "\033[31m");
    log_entry("SYSTEM", "Reincarnate failed: userprompt was not written by LLM");
    return true; // continue outer loop
  }

  bool found_content = false;
  string line;
  while (getline(userprompt_file, line)) {
    for (char c : line) {
      if (!isspace(c)) { found_content = true; break; }
    }
    if (found_content) break;
  }
  userprompt_file.close();

  if (!found_content) {
    diag("Reincarnate failed: " + userprompt_path + " is empty. Session will not be reincarnated.", "\033[31m");
    log_entry("SYSTEM", "Reincarnate failed: userprompt is empty");
    return true; // continue outer loop
  }

  diag("Clearing context and starting reincarnated session...", "\033[35m");
  clear_context();
  // Reset checkpoint tracking before the early-return paths (context
  // limit, feed failure): clear_context() wiped the stack and the
  // checkpoint list, so the bookkeeping must already claim no live
  // entries.  The success path's push below starts the new session's
  // single entry at live slot 0.
  state_.checkpoint_stack_offset = 0;
  state_.tool_correction_checkpoint_idx = -1;
  state_.interrupted_checkpoint_idx = -1;
  state_.rs_checkpoint_saved_this_turn = false;
  flush_history(".lim_history");
  int new_log_index = bump_session();
  announce_new_session(new_log_index);

  if (should_output_to_browser()) {
    stream_html(session_divider(new_log_index, true));
    divider_sent_ = true;
  }

  string follow_prompt = "Follow the prompt in " + LIM_CONFIG_DIR + "/userprompt";
  log_entry("USER", "[reincarnated session] " + follow_prompt);

  vector<llama_token> new_session_tokens = build_user_assistant_turn(ctx_, follow_prompt);

  if (n_past_ + (int)new_session_tokens.size() >= (int)cparams_.n_ctx) {
    string ctx_diag = context_limit_diag(n_past_, state_.last_n_past, new_session_tokens.size());
    diag("Context Limit Reached! Cannot process reincarnated prompt" + ctx_diag + ".", "\033[31m");
    return true; // continue outer loop
  }

  if (!feed_tokens_impl(new_session_tokens)) {
    if (stop_generation) stop_generation = 0;
    diag("Failed to feed reincarnated session tokens. Type '/clear' to reset.", "\033[31m");
    return true; // continue outer loop
  }

  // Keep the canonical conversation text (benchmark modes 1/2) in lockstep:
  // clear_context() above re-seeded it with the system turn; append this
  // turn's text form (new_session_tokens was built by build_user_assistant_turn).
  if (maintains_conversation_text() && !state_.conversation_text.empty()) {
    state_.conversation_text += build_user_assistant_turn_text(follow_prompt);
  }

  // Log reincarnated session tokens to token_log when debug is enabled
  log_tokens("FEED USER_INPUT", new_session_tokens, ctx_);

  // Record checkpoint for the reincarnated session prompt so saves and restores work.
  state_.prompt_checkpoints.push_back({n_past_, follow_prompt});
  // Save recurrent state for instant undo on hybrid models.
  llama_memory_rs_checkpoint_save(llama_get_memory(ctx_), 0);

  state_.auto_continue = true;
  state_.reincarnate_first_turn = true;
  reset_session_state();
  log_entry("SYSTEM", "Context Cleared and Reincarnated with New Prompt");
  return true; // continue outer loop
}

// --- push_turn_checkpoint: push a prompt checkpoint + its R/S slot ---
void ChatSession::push_turn_checkpoint(int n_past, const string& label) {
  state_.prompt_checkpoints.push_back({n_past, label});

  // Overwrite the tool-correction checkpoint with the post-generation
  // undo checkpoint in place, keeping the stack at exactly one entry
  // per prompt_checkpoint.  No pop needed -- same slot is reused.
  llama_memory_t mem = llama_get_memory(ctx_);
  if (state_.tool_correction_checkpoint_idx >= 0 &&
      state_.rs_checkpoint_saved_this_turn) {
    // Tool calls occurred this turn AND the slot was actually
    // pushed (lockstep FUNC_START): overwrite it in place with
    // the final state after all tool executions.
    llama_memory_rs_checkpoint_overwrite(mem, 0,
                                         (uint32_t)state_.tool_correction_checkpoint_idx);
    state_.tool_correction_checkpoint_idx = -1;
    state_.rs_checkpoint_saved_this_turn = false;
  } else if (state_.tool_correction_checkpoint_idx >= 0) {
    // Tool calls occurred but the slot was never pushed (all
    // FUNC_STARTs were non-lockstep): push a fresh checkpoint so
    // the "one entry per prompt_checkpoint" invariant holds.
    llama_memory_rs_checkpoint_save(mem, 0);
    state_.tool_correction_checkpoint_idx = -1;
    state_.rs_checkpoint_saved_this_turn = false;
  } else {
    // No tool calls this turn: push a fresh undo checkpoint.
    llama_memory_rs_checkpoint_save(mem, 0);
  }
}

// Helper: format a save diagnostic with proper pluralization.
static string save_diag(size_t n_checkpoints, size_t n_tokens) {
  return to_string(n_checkpoints) + " checkpoint" + (n_checkpoints != 1 ? "s" : "")
    + ", " + to_string(n_tokens) + " token" + (n_tokens != 1 ? "s" : "");
}

// Helper: browser divider separating two sessions in a persistent viewer
// (limServer outlives lim).  Shows the new session's number so the viewer
// can tell which session it is watching.
static string session_divider(int session_num, bool reincarnated) {
  return "\n\n<div style=\"text-align:center;margin:24px 0;\">\n"
    "  <hr style=\"border:none;border-top:2px dashed #555;width:80%;margin:0 auto;padding:0;\">\n"
    "  <span style=\"color:#aaa;font-size:13px;font-weight:bold;margin-top:6px;display:inline-block;\">-- Session "
    + to_string(session_num)
    + (reincarnated ? " (Reincarnated)" : "")
    + " --</span>\n"
    "</div>\n\n";
}

// Helper: compact save -- write only the token sequence (not the raw KV cache).
// On restore, tokens are re-decoded through the model to regenerate the KV cache.
// For a 75K-token session this produces ~300 KB instead of ~2 GB.
// When checkpoints are available, writes V3 format with prompt-return positions.
static bool save_session_with_header(const vector<llama_token>& tokens, const string& path,
                                     bool write_v1 = false, llama_context* ctx = nullptr,
                                     const vector<PromptCheckpoint>* checkpoints = nullptr,
                                     int session_num = -1) {
  if (tokens.empty()) return false;

  // Read old tokens from the existing save file *before* overwriting it,
  // so write_v1_cache can compute and delete the stale cache entry.
  vector<llama_token> old_tokens;
  string old_hash;
  if (write_v1) {
    if (read_token_save(path, old_tokens)) {
      old_hash = cache_hash_for_save(old_tokens, g_model_path);
    }
  }

  // Write V3 format.
  bool ok = write_token_save_v3(path, tokens, *checkpoints, session_num);

  // Also write V1 cache for instant future restores (only on explicit /save)
  if (ok && write_v1) {
    char abs_buf[4096];
    string abs_path = path;
    if (realpath(path.c_str(), abs_buf)) abs_path = abs_buf;

    if (is_debug) diag("Save to cache.", "\033[35m");
    // Persist the MTP mirror KV alongside the main KV so a future fast
    // restore can bring MTP back with it (only when the mirror is currently
    // consistent with the main context; an invalidated mirror is skipped
    // and the next fast restore just falls back to disabling MTP).
    write_v1_cache(abs_path, tokens, g_model_path, ctx, old_hash,
                   (g_mtp && g_mtp->valid()) ? g_mtp->draft_ctx() : nullptr);
  }
  return ok;
}

// --- roll_back_canary: restore the context to exactly the restore point ---
// Clean-case only (see the canary notes above): the restore-point R/S
// checkpoint was saved by the fast path from the just-restored state, so it
// is clean when the canary verdict is clean.  The in-window seq_rm alone is
// too small here (n_rs_seq = mtp_draft_len, default 4, < CANARY_MAX_TOKENS);
// with rs_restored set by the checkpoint restore, the recurrent plane accepts
// the full rollback distance (llama-memory-recurrent.cpp seq_rm: the
// rs_restored branch returns true unconditionally).  The mirror is truncated
// to the restore point too (it is pure attention, so this is a plain
// truncation that restores the 1:1 mirror invariant -- the probe's mirrored
// rows and any stale draft rows from the save are dropped; see the body).
void ChatSession::roll_back_canary(int restore_point) {
  llama_memory_t mem = llama_get_memory(ctx_);
  llama_memory_rs_checkpoint_restore(mem, 0, (uint32_t)restore_point_ckpt_idx_);
  // The restore just consumed the entry (seq_rm below needs only the
  // arming flag, not the stack).  When the save holds no prompt
  // checkpoints the entry is orphaned: no prompt_checkpoint maps to it
  // and the offset bookkeeping (0) does not account for it -- the first
  // tool turn's slot would push at index 1 while the hook records index
  // 0, and a correction fast-rollback would restore the orphan (wrong
  // position) with a falsely accepted seq_rm.  With checkpoints present
  // the entry is the mapped live slot for the last checkpoint and must
  // stay.  No-op for pure attention models.
  if (state_.prompt_checkpoints.empty()) {
    llama_memory_rs_checkpoint_pop(mem, 0);
  }
  if (!llama_memory_seq_rm(mem, 0, (llama_pos)restore_point, -1)) {
    // Should be unreachable (rs_restored makes the recurrent plane accept
    // the rollback; the attention plane always truncates).  Leave the
    // probe tokens in place rather than risk a worse recovery: the KV and
    // the tracker are still in lockstep, so the user's turn simply
    // continues from the probe tail (a handful of tokens the model can
    // recover from).
    diag("Canary: rollback failed; continuing from the probe tail", "\033[33m");
    return;
  }
  n_past_ = restore_point;
  // Drop the probe tokens from the tracker (the KV now holds exactly the
  // restored prefix again).
  state_.all_context_tokens.resize(restore_point);
  // Truncate the mirror to the restore point too: the probe's feeds
  // mirrored probe rows (plus any stale draft rows from the save) past the
  // main's new max.  Left in place, they would sit mid-mirror as wrong rows
  // if a backward feed never trims them (e.g. the git-HEAD note is decoded
  // ahead of the next main feed); the mirror is pure attention, so this is
  // always a plain truncation.  The 1:1 mirror invariant holds again.
  if (g_mtp && g_mtp->valid() && g_mtp->draft_ctx()) {
    llama_memory_seq_rm(llama_get_memory(g_mtp->draft_ctx()), 0, (llama_pos)restore_point, -1);
  }
  // The user's first turn starts with a clean sampler (penalties + RNG),
  // like the between-turn reset (the probe's samples must not poison it).
  llama_sampler_reset(smpl_);
}

// --- replay_browser_transcript: regenerate the browser view on restore ---
// The browser transcript is a pure function of the conversation held in the
// tracker: user prompts, the assistant's generated text (thinking + prose +
// tool calls), and the tool results fed back.  After a restore the model is
// not re-run and tools are not re-executed, so the only faithful way to
// rebuild the browser view is to re-segment the detokenized tokens and re-emit
// them.  The token layout (build_user_turn_safe / build_tool_result_turn) is a
// strict repetition of
//   user_turn_start C (turn_end assistant_turn_start) A
// where C is a user prompt or a "[Tool Result]" and A is the assistant's
// response ending on the EOG (== turn_end).  No-op when browser output is off
// or the session holds only the system prompt.
void ChatSession::replay_browser_transcript() {
  if (!should_output_to_browser() || pipe_fd < 0) return;
  const vector<llama_token>& all = state_.all_context_tokens;
  if (all.empty()) return;

  const ModelTokens& mt = g_model_tokens;
  const string us = mt.user_turn_start.text;
  const string as = mt.assistant_turn_start.text;
  if (us.empty() || as.empty()) return;  // template without explicit markers
  const string te = mt.turn_end.text;
  const string delim = te + as;          // turn_end + assistant prefill
  // The generated turn ends on the bare EOG token (e.g. ""), whose
  // piece carries NO trailing newline -- unlike turn_end.text, which includes
  // the template's separator between turns.  Match the token's own piece to
  // trim each response (the same value the canonical text appends on
  // ended_on_eog); matching turn_end.text would miss the newline and leak the
  // marker into the browser.
  const string eog_piece = common_token_to_piece(vocab_, llama_vocab_eot(vocab_), true);

  // Detokenize the full context (system prompt included) and locate the
  // conversation at the first user_turn_start -- not by slicing off the
  // system prompt.  After a restore the tracker holds the ORIGINAL system
  // prompt (baked into the save: cwd/timestamp/localprompt from save time),
  // not the fresh system_tokens_ rebuilt at /clear/startup, and the two
  // lengths can differ (a cross-directory restore, a timestamp change, or a
  // cwd-specific localprompt), so a size-based slice would mis-frame the
  // first turn.  The system turn uses system_turn_start, not user_turn_start,
  // so the first user_turn_start in the text is the first user turn; the
  // system prompt before it is simply skipped by the find() below.  A
  // system-prompt-only session has no user_turn_start, so the walk emits
  // nothing.
  string text = detokenize_tracker_to_text(all);

  // A system-prompt-only context has no user turn, so there is nothing to
  // replay -- leave the viewer untouched (a reload signal with no follow-on
  // content would blank it).
  if (text.find(us) == string::npos) return;

  // Reload the browser before re-emitting: after a /load the persistent
  // browser may still be showing the previous session, and replaying on top of
  // it would show two copies of the transcript.  The SOH (0x01) reload signal
  // is stripped by the viewer and the rest of the frame (the replay below) is
  // kept, so the restored transcript is the only thing shown.  This is the
  // only place the viewer is reloaded: /clear does not clear the browser.
  {
    const char soh = 0x01;
    pipe_write(&soh, 1);
  }
  // Emulate the "/audio off, /load, /audio on" ritual automatically: the off
  // closes the server's speech gate before the replay, so the rebuilt
  // transcript goes out as plain text and is rendered, not spoken; the
  // final command restores the user's audio setting when the replay is done.
  stream_audio("off");

  // Walk the conversation block by block.  prev_assistant holds the previous
  // block's response so a tool-result box can be summarized from the tool
  // call that produced it (that call lives in the response right before the
  // result turn).
  string prev_assistant;
  size_t pos = 0;
  while (pos < text.length()) {
    size_t u = text.find(us, pos);
    if (u == string::npos) break;
    size_t next_u = text.find(us, u + us.length());
    size_t block_end = (next_u == string::npos) ? text.length() : next_u;
    size_t c_start = u + us.length();
    size_t di = text.find(delim, c_start);
    if (di != string::npos && di < block_end) {
      string C = text.substr(c_start, di - c_start);
      size_t a_start = di + delim.length();
      string A = text.substr(a_start, block_end - a_start);
      // Trim the trailing EOG (the bare generated token) from the response.
      if (!eog_piece.empty() && A.length() >= eog_piece.length() &&
          A.compare(A.length() - eog_piece.length(), eog_piece.length(), eog_piece) == 0) {
        A.erase(A.length() - eog_piece.length());
      }
      replay_user_or_tool(C, prev_assistant);
      // Stream the response with the executed tool call removed: the live view
      // skips the call and shows the green result box instead, so streaming it
      // would leak raw markup.  A call ends the turn only as the final content,
      // so truncate at the last FUNC_START iff that call runs to the very end of
      // A (a call merely discussed in the prose/thinking does not, and stays).
      string A_display = A;
      {
        size_t fc = A_display.rfind(FUNC_START);
        size_t fe = (fc != string::npos) ? A_display.find(FUNC_END, fc) : string::npos;
        if (fc != string::npos && fe != string::npos &&
            fe + strlen(FUNC_END) == A_display.length()) {
          A_display.erase(fc);
        }
      }
      if (!A_display.empty()) replay_assistant_content(A_display);
      prev_assistant = A;
    } else {
      // No assistant prefill in this block: a trailing user/tool prompt with
      // no response yet.
      replay_user_or_tool(text.substr(c_start, block_end - c_start), prev_assistant);
    }
    pos = block_end;
  }
  stream_audio(audio_on_ ? "on" : "off");
  audio_suppressed_ = false;  // the rebuild re-asserted the server state
}

void ChatSession::replay_assistant_content(const string& text) {
  const ModelTokens& mt = g_model_tokens;
  if (mt.think_start.empty() || mt.think_end.empty()) {
    stream(text);  // no thinking blocks: the whole response is LLM text
    return;
  }
  size_t pos = 0;
  while (pos < text.length()) {
    size_t ts = text.find(mt.think_start, pos);
    if (ts == string::npos) {
      stream(text.substr(pos));
      break;
    }
    if (ts > pos) stream(text.substr(pos, ts - pos));  // prose before the think
    size_t te = text.find(mt.think_end, ts + mt.think_start.length());
    string think;
    if (te == string::npos) {
      think = text.substr(ts + mt.think_start.length());  // unclosed think
      _strip_think_and_tool_tags(think);  // match the live think stream
      stream_think(think);
      break;
    }
    think = text.substr(ts + mt.think_start.length(),
                        te - (ts + mt.think_start.length()));
    _strip_think_and_tool_tags(think);  // match the live think stream
    stream_think(think);
    pos = te + mt.think_end.length();
  }
}

// Map a raw tool name to the live green-box display label (the prefix the
// tool executor builds in tools.cc), e.g. "read_files" -> "Read files:".
// Empty for exec_shell, whose live box is the streamed command output rather
// than a label -- the caller shows the result verbatim in that case.
static string tool_display_label(const string& name) {
  if (name == "read_files")  return "Read files:";
  if (name == "search_file") return "Search file:";
  if (name == "edit_file")   return "Edit file:";
  if (name == "write_file")  return "Write file:";
  if (name == "web_search")  return "Web search:";
  return "";
}

// Rebuild the live green-box display string from the tool call embedded in an
// assistant response (detokenized text): the display label followed by the
// call's first parameter value (the path for the file tools, the quoted query
// for web_search).  This mirrors the format the live tool executor shows, minus
// the runtime-only suffix (byte, match, change, or result counts), which is not
// persisted in saves.  Searches from the LAST FUNC_START so a tool call
// merely discussed inside a thinking block (which precedes the real one in the
// prose) is not picked up.  Returns the raw tool name and sets `display` to the
// box text ("" when no tool call is present, or for exec_shell, whose box is the
// command output).
static string summarize_tool_call(const string& response, string& display) {
  display.clear();
  size_t f = response.rfind(FUNC_START);
  if (f == string::npos) return "";
  size_t call_end = response.find(FUNC_END, f);
  if (call_end == string::npos) call_end = response.length();
  // The tool name is the front of the function tag's content up to the first
  // TAG_OPEN -- the character that opens the first parameter (TAG_CLOSE ends a
  // parameter NAME, and the two coincide only when the delimiters do); the
  // offset past FUNC_START is defensive.
  size_t name_end = response.find(TAG_OPEN, f + strlen(FUNC_START));
  if (name_end == string::npos || name_end > call_end) return "";
  string name = trim_chars(
      response.substr(f + strlen(FUNC_START), name_end - (f + strlen(FUNC_START))),
      " \t\r\n");
  string label = tool_display_label(name);
  if (label.empty()) return name;  // exec_shell (box = output) or unknown tool
  // First parameter value: the path (file tools) or the query (web_search).
  size_t p = response.find(PARAM_START, f);
  // past PARAM_START, same rule as above
  size_t key_end = (p != string::npos && p < call_end)
      ? response.find(TAG_CLOSE, p + strlen(PARAM_START)) : string::npos;
  size_t val_end = (key_end != string::npos) ? response.find(PARAM_END, key_end) : string::npos;
  if (key_end == string::npos || val_end == string::npos || val_end > call_end) {
    display = label;  // no first parameter: show the label alone
    return name;
  }
  string val = trim_chars(response.substr(key_end + 1, val_end - (key_end + 1)), " \t\r\n");
  if (val.empty()) {
    display = label;
    return name;
  }
  const size_t CAP = 80;
  if (val.length() > CAP) val = val.substr(0, CAP) + "...";
  if (name == "web_search") val = "\"" + val + "\"";  // the live box quotes the query
  display = label + " " + val;
  return name;
}

void ChatSession::replay_user_or_tool(const string& content, const string& prev_assistant) {
  static const string TOOL_PREFIX = "[Tool Result]\n";
  if (content.compare(0, TOOL_PREFIX.length(), TOOL_PREFIX) == 0) {
    // The tool output (the feedback that was fed to the model) is read
    // straight from the tokens -- not re-executed.  Show a concise summary
    // rebuilt from the tool call in the preceding response rather than the
    // full content: the live box shows the short display summary, which is
    // not persisted in saves, so the full content (e.g. an entire file from
    // read_files) would flood the restored transcript.
    string result = content.substr(TOOL_PREFIX.length());
    string display;
    string name = summarize_tool_call(prev_assistant, display);
    string box;
    if (name == "exec_shell") {
      // exec_shell's live box IS the command output, and the result read from
      // the tokens is exactly what the model saw: exec_shell already bounded
      // it to exec_truncation_limit (LIM_EXEC_TRUNCATION) at run time, so no
      // re-truncation is needed here -- showing it verbatim matches the live box.
      box = result;
    } else if (!display.empty()) {
      box = display;
    } else {
      box = name.empty() ? string("[Tool Result]") : name;
    }
    string result_html = "\n\n<div class='tool-result'><pre><code>" +
                         html_escape(box) + "</code></pre></div>\n\n";
    stream_html(result_html);
  } else {
    stream_user_input_html(content);
  }
}

// --- perform_restore: consolidated /load restore ---
// Fast path (V1 cache) with the pre-turn canary and bounded retry, slow
// re-decode fallback, and the common tail (git check, sampler reset, history,
// browser status).  Extracted verbatim from run()'s Command::RESTORE block so
// behavior is unchanged except for the canary additions: the restore-point
// R/S checkpoint is now saved unconditionally (the canary rollback needs it
// even when the save holds no prompt checkpoints) and a mirror-bearing fast
// restore runs the silent canary before handing off to the >>> prompt.
RestoreStatus ChatSession::perform_restore(const string& rpath_in) {
  // Build restore path: require a non-empty argument (no default path).
  string rpath = rpath_in;
  if (rpath.empty()) {
    diag("/load requires a path argument. Usage: /load <save_file>", "\033[31m");
    return RestoreStatus::Failed;
  }
  // Append .save if not already present (matches /save and CLI behavior),
  // then prepend LIM_SAVE_DIR to relative paths.
  rpath = apply_save_dir(append_save_ext(rpath));

  // Validate the save file exists.
  struct stat st_restore;
  if (stat(rpath.c_str(), &st_restore) != 0 || !S_ISREG(st_restore.st_mode)) {
    diag("Restore failed: save file not found: " + rpath, "\033[31m");
    return RestoreStatus::Failed;
  }

  // Verify context is in a clean state (only system prompt present).
  int expected_n_past = (int)system_tokens_.size();
  if ((int)state_.all_context_tokens.size() != expected_n_past || !state_.prompt_checkpoints.empty()) {
    diag("Restore failed: context has changed since last /clear. Type '/clear' first, then retry.", "\033[31m");
    return RestoreStatus::Failed;
  }

  // Read the whole save file in a single open (header fields, tokens,
  // checkpoints) and take the data by move: the file is small, and
  // nothing else needs it afterwards.
  // The "does not fit" message is reported from two places: the reader, which
  // rejects a header naming more tokens than the context can hold before
  // reading the payload, and the post-read check below.
  auto diag_too_big = [&](size_t n_tokens) {
    diag("Restore failed: session has " + to_string(n_tokens) +
         " tokens, which does not fit in the context size (" + to_string(cparams_.n_ctx) +
         "). Increase LIM_CTX or restore an older checkpoint.", "\033[31m");
  };

  SaveReadFailure rfail;
  SaveFile sf;
  if (!read_save_file(rpath, sf, &rfail)) {
    if (rfail.reason == SaveReadFailure::Oversized) {
      diag_too_big(rfail.tokens);
    } else {
      diag("Restore failed: invalid save file format: " + rpath, "\033[31m");
    }
    return RestoreStatus::Failed;
  }
  vector<llama_token> restored_tokens = std::move(sf.tokens);
  int saved_session = sf.session;
  string saved_cwd = std::move(sf.cwd);

  // Fail fast if the session can't fit in the context: the restore
  // decode needs one KV position per token. Without this check the
  // decode would exhaust the KV cache mid-restore, the state tracker
  // would claim a restore that never completed, and a truncated fast
  // cache entry would be written for it.
  if ((int)restored_tokens.size() >= (int)cparams_.n_ctx) {
    diag_too_big(restored_tokens.size());
    return RestoreStatus::Failed;
  }


  // Resolve to an absolute path before the chdir below (to the save's
  // recorded cwd, or to the launch dir for pre-cwd saves): a relative
  // path would silently re-resolve against the new cwd (the cache key
  // in particular is derived from it).
  char abs_buf[4096];
  if (realpath(rpath.c_str(), abs_buf)) {
    rpath = abs_buf;
  }


  // Return to the working directory the restored session claims: the
  // restored system prompt bakes it in, so the process cwd must match it.
  // This runs after rpath is resolved to an absolute path (a relative save
  // argument was typed against the old cwd).  Saves written before the cwd
  // field existed carry none: they were made in the launch directory (lim
  // never chdir'd then), so the fallback is the launch directory -- return
  // to it when the process moved away since (/cd, /load to a cwd-bearing
  // save), as with /quit; coder;  Staying in the most recent directory
  // would leave the restored system prompt and the process in different
  // places.
  // rollback_cwd_on_fail() restores it again if the restore is cancelled or
  // fails: those paths keep the old system prompt (claiming the old cwd)
  // in the KV, so the process cwd must go back with it.
  string orig_cwd;
  if (!saved_cwd.empty()) {
    // A save file is a shared, semi-trusted artifact (aishare). Do not let the
    // cwd it records steer the process outside the $LIM_AI_USER home: that
    // would redirect lim's log/.cache writes and seed the operator's >>>
    // history from an untrusted directory.
    if (!path_within_home(saved_cwd)) {
      diag("Restore failed: the save's working directory " + saved_cwd +
           " is not within " + g_home_dir + ". Restore aborted.", "\033[1;31m");
      return RestoreStatus::Failed;
    }
    char cur_cwd_buf[PATH_MAX];
    string cur_cwd = getcwd(cur_cwd_buf, sizeof(cur_cwd_buf)) ? cur_cwd_buf : string();
    if (cur_cwd != saved_cwd && chdir(saved_cwd.c_str()) != 0) {
      diag("Restore failed: the save's working directory " + saved_cwd +
           " is not accessible (" + strerror(errno) + "). Restore aborted.", "\033[1;31m");
      return RestoreStatus::Failed;
    }
    if (cur_cwd != saved_cwd) {
      orig_cwd = cur_cwd;  // non-empty only when a chdir actually happened
      diag("Working directory restored: " + saved_cwd, "\033[35m");
    }
  } else if (!g_launch_dir.empty()) {
    // Uniformly gate the launch-dir fallback too (a no-op in practice:
    // g_launch_dir is lim's own startup cwd, always under the home).
    if (!path_within_home(g_launch_dir)) {
      diag("Restore failed: the launch directory " + g_launch_dir +
           " is not within " + g_home_dir + ". Restore aborted.", "\033[1;31m");
      return RestoreStatus::Failed;
    }
    char cur_cwd_buf[PATH_MAX];
    string cur_cwd = getcwd(cur_cwd_buf, sizeof(cur_cwd_buf)) ? cur_cwd_buf : string();
    if (cur_cwd != g_launch_dir && chdir(g_launch_dir.c_str()) != 0) {
      diag("Restore failed: the launch directory " + g_launch_dir +
           " is not accessible (" + strerror(errno) + "). Restore aborted.", "\033[1;31m");
      return RestoreStatus::Failed;
    }
    if (cur_cwd != g_launch_dir) {
      orig_cwd = cur_cwd;  // non-empty only when a chdir actually happened
      diag("Working directory restored: " + g_launch_dir, "\033[35m");
    }
  }
  auto rollback_cwd_on_fail = [&orig_cwd]() {
    if (!orig_cwd.empty() && chdir(orig_cwd.c_str()) != 0) {
      diag("Failed to restore the previous working directory " + orig_cwd, "\033[31m");
    }
  };

  // --- Fast path (V1 cache) with the pre-turn canary ---
  // A corrupted canary re-runs the fast restore (the fault is
  // intermittent on load/first-decode, not in the file), bounded to
  // MAX_CANARY_RETRIES, then falls through to the slow path.
  bool restored_fast = false;
  for (int attempt = 0; attempt <= MAX_CANARY_RETRIES && !restored_fast; attempt++) {
    // Try instant restore from V1 cache first (skipped with
    // --checkpoints).  When MTP is active, the cache's mirror KV state
    // (if it holds one) is restored into the draft context alongside
    // the main KV.
    bool mtp_loaded = false;
    bool cache_hit = restore_checkpoints_ ? false
      : try_load_v1_cache(rpath, restored_tokens, g_model_path, ctx_,
                          (g_mtp && g_mtp->valid()) ? g_mtp->draft_ctx() : nullptr,
                          &mtp_loaded);
    if (!cache_hit) break;  // no cache entry: fall through to the slow path

    if (g_mtp && mtp_loaded) {
      // The mirror KV came from the same save as the main KV, so
      // it matches the restored context; re-arm the speculator.
      g_mtp->on_mirror_loaded();
    } else if (g_mtp) {
      // The cache holds no usable mirror state (saved without MTP,
      // or an incompatible mirror KV type): it can only be rebuilt
      // by a /clear or a re-decode, so drafting stops until then.
      g_mtp->invalidate("mirror stale after fast restore");
    }
    diag_restore(rpath, (int)restored_tokens.size());
    n_past_ = (int)llama_memory_seq_pos_max(llama_get_memory(ctx_), 0) + 1;

    // Update session state.
    state_.all_context_tokens = restored_tokens;
    // Restored tracker comes from disk, not from a maintained text:
    // invalidate the canonical conversation text (benchmark modes
    // 1/2 rebuild it from the tokens on the next turn).
    state_.conversation_text.clear();
    // Copy (not move): a canary retry re-runs this attempt.
    state_.prompt_checkpoints = sf.checkpoints;

    // --- Canary: pre-turn MTP-mirror validation (eligibility) ---
    // Runs only when MTP is active, the mirror was loaded (it is the
    // oracle -- the corruption class only exists with MTP, so LIM_MTP=0
    // runs exactly the pre-canary path), and the probe + a verify-batch
    // overshoot fit in the remaining context.  No mirror (non-MTP, or a
    // mirror-less cache with MTP on) -> no oracle: proceed as before.
    const bool canary_eligible = g_mtp && mtp_loaded && g_mtp->valid() &&
      n_past_ + CANARY_MAX_TOKENS + 33 < (int)cparams_.n_ctx;

    // Save a boundary checkpoint so instant undo works for the restore
    // point and subsequent new turns (same logic as CLI fast restore) --
    // plus, when the canary is eligible, also for saves that hold no
    // prompt checkpoints: its rollback needs it.  The live R/S checkpoint
    // stack is empty here: the clean-state precondition follows a /clear
    // (which clears the stack) or a canary-retry clear, and the cache
    // state load pushes nothing -- so the new entry is at index 0.
    // (No-op for pure attention models; skipped entirely when the canary
    // can't run, keeping non-MTP restores on the original code path.)
    if (canary_eligible || !state_.prompt_checkpoints.empty()) {
      llama_memory_rs_checkpoint_save(llama_get_memory(ctx_), 0);
      if (canary_eligible) restore_point_ckpt_idx_ = 0;
    }
    state_.checkpoint_stack_offset = state_.prompt_checkpoints.empty()
      ? 0
      : (int)state_.prompt_checkpoints.size() - 1;
    state_.interrupted_checkpoint_idx = -1;  // list replaced from disk

    bool canary_corrupt = false;
    if (canary_eligible) {
      const int restore_point = n_past_;
      // The probe is a fresh, silent, N-capped generation over the
      // session's real tracker: its tokens are appended (and rolled
      // back by the resize in roll_back_canary), and the MTP origin
      // comparisons it triggers are the verdict.
      TokenGenerator canary(ctx_, vocab_, smpl_, batch_, n_past_, cparams_,
                            /*turn_timeout_sec=*/3600.0,
                            /*was_mid_tool_call=*/false,
                            state_.last_n_past, last_context_,
                            &state_.all_context_tokens,
                            /*feed_time=*/0.0,
                            /*is_reincarnating=*/false,
                            /*on_tool_start=*/nullptr,
                            /*was_mid_thinking_block=*/false,
                            /*canary_max_tokens=*/CANARY_MAX_TOKENS,
                            /*canary_silent=*/true);
      auto r = canary.generate();
      // The probe's rounds must not pollute the user's first turn:
      // reset the per-turn stats (and the adaptive-disable window) so
      // the turn's .tps line and auto-disable see only real rounds.
      // (Unconditional: the counters are plain bookkeeping, resettable
      // even if the speculator self-invalidated during the probe.)
      if (g_mtp) g_mtp->reset_stats();
      // Below the judged-round floor there is not enough signal to
      // call corruption (truncated probe / EOG-forced samples) --
      // proceed as with no oracle.  Above it, a healthy mirror matches
      // well above zero even at temperature 1, so the threshold is
      // very forgiving: ~0 means a desynced main context.
      const bool clean = (r.canary_origin_total < CANARY_MIN_JUDGED) ||
        ((double)r.canary_origin_match / (double)r.canary_origin_total > CANARY_CLEAN_RATIO);
      if (r.canary_ran && clean) {
        // Clean: roll the probe back so the user starts exactly at
        // the restore point (the probe never leaks into output,
        // history, the tracker, or the sampler).
        roll_back_canary(restore_point);
        if (is_debug) {
          diag("Canary: clean (origin " + to_string(r.canary_origin_match) + "/" +
               to_string(r.canary_origin_total) + " over rounds 2.." + to_string(CANARY_MAX_TOKENS) +
               (r.ended_on_eog ? " [probe ended on EOG]" : "") +
               "); rolled back to the restore point", "\033[32m");
        }
      } else {
        // Corrupted (or a failed probe that judged rounds): do NOT
        // roll back -- recover by re-loading or re-decoding.
        canary_corrupt = true;
        diag("Canary: fast restore looks corrupted (origin " +
             to_string(r.canary_origin_match) + "/" + to_string(r.canary_origin_total) +
             " over rounds 2.." + to_string(CANARY_MAX_TOKENS) + ")" +
             (r.canary_ran ? "" : " [probe failed]"), "\033[33m");
      }
    }

    if (canary_corrupt) {
      if (attempt < MAX_CANARY_RETRIES) {
        diag("Canary: re-loading from cache (" + to_string(attempt + 1) + "/" +
             to_string(MAX_CANARY_RETRIES) + ")", "\033[33m");
        // Reset to the system prompt (clears the KV, the MTP mirror,
        // the R/S checkpoint stack, and the tracker), then re-run
        // ONLY the fast restore + canary (the token-read setup above
        // is reused).
        clear_context();
        reset_session_state();
        continue;
      }
      diag("Canary: fast restore still corrupted after " + to_string(MAX_CANARY_RETRIES) +
           " retries; falling back to a full re-decode", "\033[33m");
      break;  // slow path below (it clears the context first)
    }

    diag_session_restored(saved_session, restored_tokens.size(), (int)cparams_.n_ctx);
    log_entry("SYSTEM", "Restored session from " + rpath);
    restored_fast = true;
  }

  // --- Slow path: re-decode through the model (guaranteed correct) ---
  if (!restored_fast) {
    restore_point_ckpt_idx_ = -1;  // the canary did not run for this restore
    diag_restore(rpath, (int)restored_tokens.size());

    vector<PromptCheckpoint> restored_checkpoints = std::move(sf.checkpoints);

    // Slow restore: offer partial restore via readline history
    // navigation so the user can select a restore point.
    int restore_limit = (int)restored_tokens.size();
    int total_restore_tokens = restore_limit;
    if (!restored_checkpoints.empty()) {
      // Snapshot the current history (A + B + C) so it can be
      // restored after the selection prompt.
      vector<string> saved_hist;  // oldest first
      // history_get() is 1-based: 1 = oldest, history_length = newest,
      // so iterate forward to collect oldest-first (add_history appends
      // at the newest end, so restoring in this order preserves it).
      for (int i = 1; i <= history_length; i++) {
        HIST_ENTRY* he = history_get(i);
        if (he) saved_hist.push_back(he->line);
      }

      using_history();
      clear_history();

      diag("Save contains " + to_string(restored_checkpoints.size()) + " prompt checkpoint" + (restored_checkpoints.size() != 1 ? "s" : "") + ".", "\033[35m");
      diag("Up/down arrows to navigate, Enter to confirm.", "\033[37m");

      // Add checkpoints oldest-to-newest.
      // Pressing up from empty line shows the most recent checkpoint first.
      for (const auto& cp : restored_checkpoints) {
        add_history(checkpoint_label(cp).c_str());
      }

      char* line = readline("Restore> ");
      bool cancelled = false;
      // If Ctrl+C was pressed during readline, stop_generation is set.
      if (stop_generation) {
        cancelled = true;
        stop_generation = 0;
        if (line) free(line);
      } else if (!line) {
        cancelled = true;  // Ctrl+D (EOF)
      } else {
        string input = line;
        free(line);
        if (input == "/quit" || input == "/exit") {
          // Graceful cancel, like the Undo> prompt: return to
          // the user prompt without losing the session.
          cancelled = true;
        } else {
          // Match by the "(N tokens)" suffix (n_past is unique per
          // checkpoint, so this works even for truncated or
          // duplicated prompts).
          int target_n_past = -1;
          if (parse_checkpoint_selection(input, &target_n_past)) {
            for (const auto& cp : restored_checkpoints) {
              if (cp.n_past == target_n_past) {
                restore_limit = cp.n_past;
                break;
              }
            }
          }
        }
      }

      // Restore A + B + C history.
      clear_history();
      for (const auto& s : saved_hist) add_history(s.c_str());

      if (cancelled) {
        diag("Restore cancelled.", "\033[35m");
        rollback_cwd_on_fail();
        return RestoreStatus::Cancelled;
      }

      if (restore_limit < (int)restored_tokens.size()) {
        diag("Restoring to checkpoint: " + to_string(restore_limit) + " tokens", "\033[35m");
        // Trim to the selected range so the decode and session
        // state cover exactly the restored prefix.
        restored_tokens.resize(restore_limit);
        restored_checkpoints.erase(
          std::remove_if(restored_checkpoints.begin(), restored_checkpoints.end(),
                         [restore_limit](const PromptCheckpoint& cp) { return cp.n_past > restore_limit; }),
          restored_checkpoints.end());
      }
    }

    // Clear the KV cache before re-decoding.
    llama_memory_clear(llama_get_memory(ctx_), true);
    if (g_mtp) g_mtp->clear();  // re-decode rebuilds the mirror via the hook
    n_past_ = 0;
    state_.all_context_tokens.clear();
    // The old tracker is gone (and the decode below may fail):
    // invalidate the canonical conversation text now; the success
    // path re-invalidates after re-feeding, the failure path
    // re-seeds it with the system prompt.
    state_.conversation_text.clear();

    size_t cp_restore_idx = 0;

    auto restore_start = chrono::high_resolution_clock::now();
    bool restore_failed = false;
    for (int i = 0, chunk = 0; i < (int)restored_tokens.size() && !restore_failed; i += chunk) {
      // Size the chunk so it ends exactly on the next prompt boundary
      // when one falls within n_batch: the recurrent checkpoint saved
      // after the decode must correspond to the exact boundary position
      // (a checkpoint saved at the chunk end would let instant undo
      // "remember" up to a batch's worth of the undone turn).
      chunk = std::min((int)cparams_.n_batch, (int)restored_tokens.size() - i);
      if (cp_restore_idx < restored_checkpoints.size() &&
          restored_checkpoints[cp_restore_idx].n_past > i &&
          restored_checkpoints[cp_restore_idx].n_past < i + chunk) {
        chunk = restored_checkpoints[cp_restore_idx].n_past - i;
      }
      batch_.clear();
      for (int j = 0; j < chunk; j++) {
        batch_.add(restored_tokens[i + j], n_past_, 0, (i + j == (int)restored_tokens.size() - 1));
        n_past_++;
      }
      // should_break=true: KV exhaustion (ret 1) and aborts
      // (ret 2) must count as failures here -- with false they
      // would slip through and the code below would report a
      // successful restore of a partially decoded cache.
      if (stop_generation ||
          !handle_llama_decode_error(ctx_, batch_, "Decode failed during restore.", true)) {
        sync_n_past(ctx_, n_past_);
        restore_failed = true;
      } else {
        // n_past_ counts from 0 over the whole restore.
        stream_feed_progress(restore_start, 0);
      }
      // Save recurrent checkpoints at prompt boundaries.
      while (cp_restore_idx < restored_checkpoints.size() &&
             restored_checkpoints[cp_restore_idx].n_past <= n_past_) {
        llama_memory_rs_checkpoint_save(llama_get_memory(ctx_), 0);
        cp_restore_idx++;
      }
    }
    sync_n_past(ctx_, n_past_);

    if (restore_failed) {
      // The KV cache holds a partial restored prefix that the
      // token tracker doesn't account for (all_context_tokens
      // was cleared before the decode and is still empty).
      // Continuing would let the model answer from context that
      // /save and /undo can't see, and a /save would write a
      // corrupted file. Reset to a clean fresh session instead.
      bool was_interrupted = stop_generation;
      stop_generation = 0;  // proceed with the recovery feed
      llama_memory_clear(llama_get_memory(ctx_), true);
      n_past_ = 0;
      state_.all_context_tokens.clear();
      state_.prompt_checkpoints.clear();
      state_.file_cache.clear();
      state_.auto_continue = false;
      state_.prev_was_interrupted = false;
      state_.checkpoint_stack_offset = 0;
      state_.tool_correction_checkpoint_idx = -1;
      reset_session_state();
      if (!feed_tokens_impl(system_tokens_)) {
        diag(string("Restore ") + (was_interrupted ? "interrupted" : "failed") +
             " and the context reset also failed. Type '/clear' to recover.", "\033[31m");
      } else {
        // Fresh session re-seeded with the system prompt: re-seed
        // the canonical conversation text the same way
        // clear_context() does.
        if (maintains_conversation_text()) {
          state_.conversation_text = build_system_turn_text(system_prompt_text_);
        }
        llama_sampler_reset(smpl_);
        diag(string("Restore ") + (was_interrupted ? "interrupted" : "failed") +
             ": context reset to a fresh session", "\033[31m");
        log_entry("SYSTEM", string("Restore ") + (was_interrupted ? "interrupted" : "failed") +
                  ", context reset to a fresh session");
      }
      rollback_cwd_on_fail();
      return RestoreStatus::Failed;
    }

    auto restore_end = chrono::high_resolution_clock::now();
    double restore_elapsed = chrono::duration<double>(restore_end - restore_start).count();
    double restore_speed = (restore_elapsed > 0) ? restored_tokens.size() / restore_elapsed : 0;
    diag("KV cache regenerated: " + to_string(restored_tokens.size()) + " tokens at " +
         std::to_string((int)restore_speed) + " t/s (" +
         std::to_string((int)restore_elapsed) + "s)", "\033[35m");

    // Restored tracker comes from disk, not from a maintained text:
    // invalidate the canonical conversation text (benchmark modes
    // 1/2 rebuild it from the tokens on the next turn).
    state_.conversation_text.clear();
    state_.prompt_checkpoints = std::move(restored_checkpoints);
    state_.checkpoint_stack_offset = 0; // all checkpoints are live
    state_.interrupted_checkpoint_idx = -1;  // list replaced from disk

    // Auto-write V1 cache for instant future restores (full restore only).
    // Partial restores -- the user picked an earlier checkpoint at the
    // Restore> prompt, with or without --checkpoints -- are excluded by the
    // size checks below: a prefix KV must never be cached under the
    // full-sequence hash, or a later full restore would fast-load a short
    // KV and desync.  A user who wants to cache a truncated state can /save
    // (save file and entry stay consistent).  A full --checkpoints restore
    // writes exactly like any other slow restore: it heals a suspect
    // entry -- the usual reason for the re-decode -- and pre-populates
    // the entry so the next plain restore is instant.  The n_past_ check
    // is defense in depth; write_v1_cache re-checks the KV/token match
    // before writing.
    if (!rpath.empty() &&
        (int)restored_tokens.size() == total_restore_tokens &&
        n_past_ == (int)restored_tokens.size()) {
      if (is_debug) {
        diag("Save to cache.", "\033[35m");
      }
      // The slow-restore re-decode fed the mirror via the decode
      // hook, so it is consistent here: persist it too.
      write_v1_cache(rpath, restored_tokens, g_model_path, ctx_, "",
                     (g_mtp && g_mtp->valid()) ? g_mtp->draft_ctx() : nullptr);
    }

    // The cache write above was the last use of the local token copy:
    // move the buffer into the tracker instead of duplicating it.  The
    // count is read before the move empties the source.
    size_t restored_count = restored_tokens.size();
    state_.all_context_tokens = std::move(restored_tokens);

    diag_session_restored(saved_session, restored_count, (int)cparams_.n_ctx);
    log_entry("SYSTEM", "Restored session from " + rpath);
  }

  // --- Common tail (fast and slow) ---

  // The restored context has had no generation checks run on it yet: the
  // crossing test's "old" side is the restore point itself, so a session
  // restored at/above the line gets the warn-only path on its next turn
  // (no phantom /continue checkpoint for a crossing that happened before
  // the save), while one restored below the line still gets the checkpoint
  // when a later turn crosses.
  last_context_ = n_past_;

  // Rebuild the browser transcript from the restored tokens (no model decode,
  // no tool re-execution).  Covers both the fast (V1 cache) and slow
  // (re-decode) paths, and a partial restore shows exactly the restored
  // prefix.  Runs before the git check so the mismatch note (injected as a
  // user turn) does not appear in the transcript as a fake user prompt.
  replay_browser_transcript();

  // Check git HEAD against the saved session (git_sha came with the
  // single header read above; empty for saves written without it).
  check_git_head_on_restore(sf.git_sha, ctx_, batch_, n_past_, state_.all_context_tokens, (int)cparams_.n_batch);

  // Reset sampler state for a clean generation start.
  llama_sampler_reset(smpl_);
  // Save C (user inputs since last restore/clear) before repopulating,
  // so they survive the restore and appear after the restored prompts.
  {
    vector<string> saved_c = collect_recent_user_inputs();  // oldest first

    // A /load that moved the process cwd (to a save made elsewhere, or
    // back to the launch dir for a pre-cwd save) re-anchors the
    // per-directory state before repopulating so the restored B sits on
    // the new directory's A.  Cancel/fail paths roll the cwd back and
    // never reach here, so the history moves only with a successful
    // restore.
    if (!orig_cwd.empty()) reanchor_after_chdir();
    announce_session_if_pending();

    // Repopulate readline history from restored checkpoints so up-arrow
    // navigates through the restored session's prompts.
    repopulate_history();

    // Re-push C entries on top of the restored checkpoint prompts,
    // in chronological order. Re-count the ones actually added:
    // repopulate_history() zeroed the counter, and without this
    // the /quit flush would drop C from disk.
    for (const auto& s : saved_c) {
      int before = history_length;
      add_history(s.c_str());
      if (history_length > before) c_count_since_restore_++;
    }
  }

  // Update browser status bar with restored context position
  if (should_output_to_browser()) {
    string ctx_str = context_pos(n_past_, (int)cparams_.n_ctx);
    pipe_write(&SEG_SPEED, 1);
    string speed_msg = "Loaded | " + ctx_str;
    pipe_write(speed_msg.c_str(), speed_msg.length());
  }

  return RestoreStatus::Ok;
}

// --- run: the main chat turn loop ---
bool ChatSession::run() {
  const char* history_file = ".lim_history";
  load_history_safe(history_file);

  // --- Readline History Layout (A / B / C) ---
  // A = persistent history loaded from .lim_history at startup.
  // B = prompt checkpoints pushed onto readline history so up-arrow
  //     navigates through the session as it appeared when /save was called.
  // C = user inputs added since last restore/undo (survive across /clear).
  persistent_history_len_ = history_length;  // length of A
  c_count_since_restore_ = 0;

  // Record file size so we can truncate back to A at /quit time.
  {
    struct stat st;
    if (stat(history_file, &st) == 0) {
      history_file_size_at_startup_ = st.st_size;
    }
  }

  // Push checkpoint prompts (B) onto readline history so up-arrow
  // navigates through the session as it appeared when /save was called.
  repopulate_history();

  // Load user-defined aliases from ~/.lim_aliases
  aliases_ = load_aliases();

  // CLI restore: inject "/load <arg>" as the first input so the normal
  // /load handler runs -- identical to in-session /clear + /load.
  string pending_input;
  if (!state_.cli_restore_path.empty()) {
    pending_input = "/load " + state_.cli_restore_path;
    state_.cli_restore_path.clear();
  }

  // --- Browser connection at startup ---
  // Ask for the browser connection before the first prompt so the user can
  // open the viewer early and watch long decodes (e.g., a CLI-restore
  // re-decode) in the status bar right away.  Same semantics as the in-turn
  // prompt: block until the viewer connects, or fall back to stdout-only
  // output when interrupted (or proceed in combined mode).
  if (should_output_to_browser() && !g_browser_warning_suppressed && !check_browser_connected()) {
    if (!prompt_for_browser_connection()) {
      disable_browser_output();
    }
  }

  // Assert the per-session audio default: the server is persistent and
  // may still be on from a previous (crashed) session; every session
  // starts silent (audio is the in-session /audio on opt-in).
  stream_audio("off");

  // The session announcement is deferred (announce_session_if_pending)
  // until the first prompt or /load: a CLI restore that chdirs to a save's
  // directory re-bases the session number, so the number isn't known yet.

  // --- MAIN CHAT TURN LOOP ---
  while (true) {
    stop_generation = 0;
    g_was_interrupted = 0;
    assistant_logged_this_turn_ = false;

    // 1. Get user input (or the injected CLI restore command)
    string user_input;
    if (!pending_input.empty()) {
      user_input = pending_input;
      pending_input.clear();
    } else {
      user_input = get_user_input();
    }

    // A graceful-quit request (SIGTERM, or an interrupt while detached)
    // routes through the normal /quit path (history flush + auto-save).
    if (g_quit_requested) {
      g_quit_requested = 0;
      user_input = "/quit";
    }

    // 2. Parse and dispatch commands (all require '/' prefix)
    last_cmd_ = handle_command(user_input);

    if (last_cmd_ == Command::QUIT) {
      // Truncate .lim_history back to the end of A, then append
      // only the surviving C entries.  This removes undone-away inputs
      // while preserving crash safety (inputs were written immediately).
      flush_history(history_file);

      // If there's actual conversation to preserve, auto-save before exiting.
      // Skip if the user just manually saved -- nothing has changed since then.
      if (!state_.prompt_checkpoints.empty() && !prev_was_save_) {
        string save_path;
        bool write_v1 = false;                if (!save_prefix_.empty()) {
          // Named save: use fast cache for instant future restores.
          save_path = apply_save_dir(append_save_ext(save_prefix_));
          write_v1 = true;
        } else {
          save_path = LIM_LOG_DIR + "/" + to_string(state_.log_index) + SAVE_EXT;
        }
        bool ok = save_session_with_header(state_.all_context_tokens, save_path, write_v1, ctx_, &state_.prompt_checkpoints, state_.log_index);
        if (!ok) {
          diag("Auto-save failed: could not write " + save_path, "\033[33m");
        } else {
          diag("Auto-saved to " + save_path + " (" + save_diag(state_.prompt_checkpoints.size(), state_.all_context_tokens.size()) + ")", "\033[35m");
        }
      }

      return false;
    }
    if (last_cmd_ == Command::CLEAR) {
      // Auto-save before clearing so nothing is truly lost.
      // Uses a distinct name (e.g., log/5-clear.save) so it doesn't conflict
      // with the regular save file that /quit or /exit will overwrite.
      autosave_before_clear();
      clear_session(history_file, "Context Cleared Successfully");
      // The flush stops the in-flight speech (the browser's queue and the
      // server's unspoken hold are released as plain text) and leaves the
      // gate open: the held remainder is gone, so the interrupted-turn
      // suppression (and any stale resume flag) is resolved.
      audio_suppressed_ = false;
      audio_resume_ = false;
      stream_audio("flush");
      continue;
    }

    if (last_cmd_ == Command::CD) {
      if (cd_path_.empty()) {
        diag("/cd requires a directory argument. Usage: /cd <directory>", "\033[31m");
        continue;
      }
      // Same clean-state precondition as /load: only the system prompt may
      // be present, because /cd re-feeds it for the new directory.  (A
      // later /load restores a saved session, which returns to that
      // session's own directory: /cd picks where a new session starts.)
      if ((int)state_.all_context_tokens.size() != (int)system_tokens_.size() ||
          !state_.prompt_checkpoints.empty()) {
        diag("/cd is only allowed with an empty context. Type '/clear' first.", "\033[31m");
        continue;
      }
      struct stat st_cd;
      if (stat(cd_path_.c_str(), &st_cd) != 0 || !S_ISDIR(st_cd.st_mode)) {
        diag("/cd failed: " + cd_path_ + " is not an accessible directory", "\033[31m");
        continue;
      }
      // Confinement: lim's working directory stays within the $LIM_AI_USER
      // home (checked at startup; enforced on every chdir).  Checked before
      // the history flush so a refused /cd has no side effects.
      if (!path_within_home(cd_path_)) {
        diag("/cd failed: " + cd_path_ + " is outside " + g_home_dir, "\033[31m");
        continue;
      }
      // /quit part: persist the C entries to the current directory's
      // history file before the switch.
      flush_history(history_file);
      char cwd_before_buf[PATH_MAX];
      string cwd_before = getcwd(cwd_before_buf, sizeof(cwd_before_buf)) ? cwd_before_buf : string();
      if (chdir(cd_path_.c_str()) != 0) {
        diag("/cd failed: " + cd_path_ + " (" + strerror(errno) + ")", "\033[31m");
        continue;
      }
      // Then /quit; cd; coder minus the model: re-anchor the per-directory
      // state (session directories, history), and run the /clear flow --
      // KV reset, system prompt re-fed for the new directory (plus any
      // directory-specific localprompt), new session number whose logs
      // open in the new directory, browser divider.  The context held only
      // the old system prompt, so nothing is lost.
      char new_cwd_buf[PATH_MAX];
      string new_cwd = getcwd(new_cwd_buf, sizeof(new_cwd_buf)) ? new_cwd_buf : cd_path_;
      // No-op /cd: nothing moved, so re-anchoring (which re-bases the
      // session number by scanning the log directory and reopens the log
      // files) must not run -- the counter's own log file is present here
      // and the number would jump.
      if (new_cwd == cwd_before) {
        diag("Already in " + new_cwd, "\033[35m");
        continue;
      }
      reanchor_after_chdir();
      clear_session(history_file, "Changed working directory to " + new_cwd,
                    "\033[35m", /*bump=*/false);
      continue;
    }

    if (last_cmd_ == Command::INPUT) {
      if (input_path_.empty()) {
        diag("/input requires a file argument. Usage: /input <file> (path relative to cwd)", "\033[31m");
        continue;
      }
      input_file_.close();  // also releases a previously active batch's file
      input_file_.open(input_path_);
      if (!input_file_.is_open()) {
        diag("Input failed: cannot open " + input_path_ + " (relative to cwd)", "\033[31m");
        continue;
      }
      input_active_ = true;
      input_batch_stop_ = false;
      diag("Reading prompts from " + input_path_ + " (Ctrl+C stops; EOF returns to the prompt)", "\033[35m");
      log_entry("SYSTEM", "Input from " + input_path_);
      continue;
    }

    if (last_cmd_ == Command::UNDO) {
      // Nothing to undo.
      if (state_.prompt_checkpoints.empty()) {
        diag("No checkpoints available to undo to.", "\033[33m");
        continue;
      }
      // Auto-save before undoing so nothing is truly lost.
      bool undo_autosave_ok = autosave_before_clear();
      string pre_undo_save = LIM_LOG_DIR + "/" + to_string(state_.log_index) + "-clear.save";

      // Interactive checkpoint selection, modeled on the Restore> prompt.
      size_t num_cps = state_.prompt_checkpoints.size();
      diag("Save contains " + to_string(num_cps) + " checkpoint" + (num_cps != 1 ? "s" : "") + ".", "\033[35m");
      diag("Up/down arrows to navigate, Enter to confirm, Ctrl+C to cancel.", "\033[37m");
      // Save B (checkpoint prompts) and C (user inputs) separately
      // using the known boundary between them.
      // NOTE: history_get() uses 1-based indexing.
      int b_count = history_length - c_count_since_restore_ - persistent_history_len_;
      vector<string> saved_b;
      for (int i = 0; i < b_count; i++) {
        HIST_ENTRY* he = history_get(persistent_history_len_ + 1 + i);
        if (he) saved_b.push_back(he->line);
      }
      vector<string> saved_c = collect_recent_user_inputs();  // oldest first

      // Pop B+C from history, leaving A (persistent) intact.
      pop_history(b_count + c_count_since_restore_);

      // Add Undo> entries oldest-to-newest so pressing Up from empty line
      // shows the most recent checkpoint first (same order as Restore>).
      for (const auto& cp : state_.prompt_checkpoints) {
        add_history(checkpoint_label(cp).c_str());
      }
      int undo_entries_added = (int)state_.prompt_checkpoints.size();

      char* line = readline("Undo> ");
      if (stop_generation || !line) {
        // Ctrl+C or Ctrl+D -- cancel undo, restore B+C.
        if (line) free(line);
        stop_generation = 0;
        diag("Undo cancelled.", "\033[33m");
        pop_history(undo_entries_added);
        restore_saved_history(saved_b, saved_c);
        continue;
      }

      string input = line;
      free(line);

      // Treat /quit and /exit at the Undo> prompt as a graceful cancel,
      // not as a failed checkpoint match.
      if (input == "/quit" || input == "/exit") {
        diag("Undo cancelled.", "\033[33m");
        pop_history(undo_entries_added);
        restore_saved_history(saved_b, saved_c);
        continue;
      }

      // Match the user's selection by the "(N tokens)" suffix (n_past is
      // unique per checkpoint, so this works even for truncated or
      // duplicated prompts).
      int selected_idx = -1;
      int target_n_past = -1;
      if (parse_checkpoint_selection(input, &target_n_past)) {
        for (int i = 0; i < (int)state_.prompt_checkpoints.size(); i++) {
          if (state_.prompt_checkpoints[i].n_past == target_n_past) {
            selected_idx = i;
            break;
          }
        }
      }

      // If nothing matched, cancel and restore B+C.
      if (selected_idx < 0) {
        diag("Undo cancelled: no matching checkpoint.", "\033[33m");
        pop_history(undo_entries_added);
        restore_saved_history(saved_b, saved_c);
        continue;
      }

      // Restore to the selected checkpoint.
      PromptCheckpoint& target = state_.prompt_checkpoints[selected_idx];

      // If the user selected the last checkpoint, it's a no-op -- restore B+C.
      if (selected_idx == (int)state_.prompt_checkpoints.size() - 1) {
        pop_history(undo_entries_added);
        restore_saved_history(saved_b, saved_c);
        continue;
      }

      // Pop Undo> entries and rebuild history from saved B+C.
      pop_history(undo_entries_added);

      // Restore B (checkpoint prompts) up to selected_idx
      // (capped at original b_count).
      int b_to_restore = std::min(selected_idx + 1, b_count);
      for (int i = 0; i < b_to_restore; i++) add_history(saved_b[i].c_str());
      // Restore C entries that were not undone away.
      // saved_c is stored oldest-first.  The number of C entries to keep
      // equals the checkpoints within C range that are <= selected_idx.
      int c_to_restore = std::max(0, selected_idx + 1 - b_count);
      // These are the oldest C entries, at the start of saved_c.
      for (int i = 0; i < c_to_restore; i++) {
        add_history(saved_c[i].c_str());
      }
      c_count_since_restore_ = c_to_restore;

      diag("Restoring to: \"" + target.prompt.substr(0, min((int)target.prompt.size(), 60)) + "\" (" + to_string(target.n_past) + " tokens)", "\033[35m");

      // Truncate the token tracker to what we're keeping.  The canonical
      // conversation text no longer describes the tracker: invalidate it
      // (benchmark modes 1/2 rebuild it from the truncated tracker on the
      // next turn) rather than trying to find the text offset of the
      // checkpoint boundary.
      state_.all_context_tokens.resize(target.n_past);
      state_.conversation_text.clear();

      // Undo via seq_rm.  For pure attention models this works instantly.
      // For hybrid models (Qwen3.5/3.6) we first restore the saved recurrent
      // checkpoint, then seq_rm succeeds because plane 0 already holds the
      // correct R/S state - instant undo with no re-decode.
      // Falls back to clear+re-decode only if no checkpoint is available.
      {
        llama_memory_t mem = llama_get_memory(ctx_);

        // Translate the prompt_checkpoints index into a live stack index.
        int stack_idx = selected_idx - state_.checkpoint_stack_offset;
        int n_past_before = n_past_;
        long target_pos = target.n_past;

        if (stack_idx >= 0) {
          // Restore recurrent state from the target checkpoint.
          // No-op for pure attention models (no recurrent state).
          llama_memory_rs_checkpoint_restore(mem, 0, (uint32_t)stack_idx);
        }
        // If stack_idx < 0: no live recurrent checkpoint exists for this
        // pre-restore position.  Skip the restore; seq_rm below will fail
        // on hybrid models (no rs_restored flag), triggering the clear+re-decode fallback.

        bool ok = llama_memory_seq_rm(mem, 0, target.n_past, -1);
        if (ok) {
          n_past_ = target.n_past;
          // Prune stale recurrent checkpoints beyond the restored index.
          if (stack_idx >= 0) {
            llama_memory_rs_checkpoint_prune(mem, 0, (uint32_t)stack_idx);
          }
          // If stack_idx < 0: nothing to prune (no live entries for pre-restore).
          // MTP: the mirror is left ahead of the truncated main context and
          // self-heals in process() -- the next main decode (the user's new
          // prompt) lands behind the mirror's stale max, so its position guard
          // seq_rm's the mirror back to that position and re-mirrors with fresh
          // hidden states.  Rows before the undo point are untouched by the
          // undo and remain valid in the mirror.  Only pending_h_ is stale: it
          // feeds the embd of exactly one re-mirrored row (the first after the
          // heal point) -- negligible for acceptance, irrelevant for
          // correctness (verify re-samples every committed token from the main
          // model); the same decode refreshes it.  When MTP is already valid
          // this just lets the self-heal proceed; when it had been disabled by
          // a KV-exhausted truncation, re-arm it here -- the same invariant
          // holds (the mirror's rows up to the undo point are still valid), so
          // no re-decode is needed and the context the undo just freed is
          // usable for speculation again.
          if (g_mtp) g_mtp->rearm_if_kv_exhausted(target.n_past);
          log_rollback("undo", n_past_before, target_pos, true, n_past_);
        } else {
          diag("Regenerating KV cache for " + to_string(target.n_past) + " tokens...", "\033[35m");
          llama_memory_clear(mem, true);
          if (g_mtp) g_mtp->clear();  // re-decode rebuilds the mirror via the hook
          n_past_ = 0;
          // Recurrent checkpoints were lost with the clear; reset tracking.
          state_.checkpoint_stack_offset = (int)state_.prompt_checkpoints.size();
          state_.tool_correction_checkpoint_idx = -1;
          state_.rs_checkpoint_saved_this_turn = false;

          // Re-decode only the prefix up to the undo target.  Feeding
          // the whole tracker (as before) would re-feed the undone
          // content -- the model would keep "remembering" it -- and
          // would leave the KV cache ahead of the tracker, so a later
          // /save would be rejected by the fast-restore consistency
          // check.  Copy the prefix first: feed_tokens_impl appends
          // what it feeds to the tracker, so feeding the tracker
          // itself would double it.
          state_.all_context_tokens.resize(target.n_past);
          vector<llama_token> undo_prefix = state_.all_context_tokens;
          state_.all_context_tokens.clear();

          auto start = chrono::high_resolution_clock::now();
          if (!feed_tokens_impl(undo_prefix)) {
            bool was_interrupted = stop_generation;
            stop_generation = 0;  // proceed with the recovery reset
            log_rollback("undo", n_past_before, target_pos, false, n_past_);
            // The KV holds a partial re-decoded prefix that the
            // (empty) token tracker doesn't account for, and the
            // R/S checkpoint stack was lost with the memory clear:
            // continuing would append the next prompt to a
            // mid-system-prompt KV (garbage context), and /save
            // would write a corrupted file.  Reset to a fresh
            // session exactly as /clear does (clear_session) -- no
            // manual /clear needed.  The pre-clear auto-save is
            // skipped: the tracker is empty, and the pre-undo state
            // is already in the auto-save written when the undo
            // started.  Bumping the session keeps that
            // <N>-clear.save from being clobbered by a later
            // /clear, and leaves the context in exactly the state
            // /load requires.
            string msg = string("Undo re-decode ") +
              (was_interrupted ? "interrupted" : "failed") +
              ", context reset to a fresh session";
            if (undo_autosave_ok) {
              msg += "; the pre-undo state is in " + pre_undo_save +
                " -- /load it to restore.";
            } else {
              msg += "; the pre-undo auto-save failed, so it could not be preserved.";
            }
            clear_session(history_file, msg, "\033[31m");
            log_entry("SYSTEM", string("Undo re-decode ") +
                      (was_interrupted ? "interrupted" : "failed") +
                      ", context reset to a fresh session");
            continue;
          }

          // The re-decode ended exactly at the undo target, so the
          // recurrent state is precisely the target's: save it as
          // live slot 0 (the stack is empty after the clear) and
          // mark exactly this checkpoint live.  A later /undo back
          // to this checkpoint then takes the fast path (restore +
          // seq_rm) instead of re-decoding the whole prefix a
          // second time.  No-op for pure attention models (no
          // recurrent state), matching the /load save calls.
          llama_memory_rs_checkpoint_save(llama_get_memory(ctx_), 0);
          state_.checkpoint_stack_offset = selected_idx;

          auto end = chrono::high_resolution_clock::now();
          double elapsed = chrono::duration<double>(end - start).count();
          int secs = (int)elapsed;
          double speed = target.n_past / (elapsed > 0 ? elapsed : 1.0);
          diag("KV cache regenerated: " + to_string(target.n_past) + " tokens at " + to_string(round_int(speed)) + " t/s (" + to_string(secs) + "s)", "\033[35m");
          log_rollback("undo", n_past_before, target_pos, false, n_past_);
        }
      }

      // Compute how many turns we went back (for the browser message).
      int turns_back = (int)state_.prompt_checkpoints.size() - selected_idx - 1;

      // Erase all checkpoints at and beyond the undo boundary.
      int erased_count = 0;
      for (int i = selected_idx + 1; i < (int)state_.prompt_checkpoints.size(); i++) {
        if (i < state_.checkpoint_stack_offset) erased_count++;
      }
      state_.prompt_checkpoints.erase(state_.prompt_checkpoints.begin() + selected_idx + 1, state_.prompt_checkpoints.end());
      state_.checkpoint_stack_offset = std::max(0, state_.checkpoint_stack_offset - erased_count);

      // Reset generation state so the session is ready for a fresh user prompt.
      state_.auto_continue = false;
      state_.prev_was_interrupted = false;
      reset_session_state();
      // Clear file cache: after undo, the LLM may re-read files it "already saw"
      // in the undone-away turns, but from its current conversation position it
      // has no context of having seen them.  Without clearing, read_files would
      // return false cache hits and skip content the LLM genuinely needs.
      state_.file_cache.clear();
      state_.last_t_count = 0;
      state_.last_elapsed = 0.0;
      state_.last_n_past = n_past_;
      state_.first_turn_done = true;

      log_entry("SYSTEM", "Restored to checkpoint: \"" + target.prompt.substr(0, min((int)target.prompt.size(), 60)) + "\"");

      if (should_output_to_browser()) {
        string ctx_str = context_pos(n_past_, (int)cparams_.n_ctx);
        pipe_write(&SEG_SPEED, 1);
        string speed_msg = "Undid " + to_string(turns_back) + " | " + ctx_str;
        pipe_write(speed_msg.c_str(), speed_msg.length());
      }

      diag("Undo successful", "\033[32m");

      continue;
    }

    if (last_cmd_ == Command::RESET) {
      NetworkTools().reset_search();
      int reset_status = system("/usr/bin/reset");
      if (reset_status == -1 ||
          (WIFEXITED(reset_status) && WEXITSTATUS(reset_status) != 0)) {
        diag("Terminal reset failed: 'reset' could not run or exited non-zero.", "\033[33m");
      }
      // (Re)start the browser server when it cannot deliver output: it
      // died (single-user: a free port means our persistent server is
      // gone), or it is alive but reading a deleted/replaced FIFO node
      // (start_lim_server_if_needed detects that via /proc/<pid>/fd and
      // replaces it).  Also fires when browser output is currently
      // suppressed -- that is exactly the stuck state this recovers:
      // step 5 can only lift the suppression after a viewer reconnects,
      // which is impossible while the server is dead.  The flag is only
      // ever set on top of a browser-enabled session (disable_browser_
      // output is only reachable through should_output_to_browser()), so
      // LIM_OUTPUT=0/1 -- no browser at all -- never triggers a restart,
      // and a healthy live server is never touched.  The user then
      // reloads the viewer; the per-turn re-enable (step 5) turns
      // browser output back on once the connection returns.
      if ((should_output_to_browser() || g_browser_warning_suppressed) && !is_lim_server_healthy()) {
        ServerStart ss = start_lim_server_if_needed();
        if (ss == ServerStart::Started) {
          if (wait_for_server_ready()) {
            diag("Browser server restarted. Reload the viewer page to reconnect.", "\033[35m");
          } else {
            diag("Browser server did not become ready. Check the port and retry /reset.", "\033[31m");
          }
        } else if (ss == ServerStart::Reused) {
          // Raced a concurrent start between the health check and
          // here; the server already serves the current FIFO node.
        } else if (ss == ServerStart::Error) {
          diag("Could not restart the browser server (port in use by another process, or LIM_CONFIG_DIR unset).", "\033[31m");
        }
      }
      log_entry("SYSTEM", "Terminal and search reset");
      diag("Terminal Reset Successfully", "\033[32m");
      continue;
    }
    if (last_cmd_ == Command::AUDIO) {
      // The BROWSER SERVER speaks the LLM text while it is on (server-side
      // Kokoro): the toggle rides the FIFO as a SEG_AUDIO payload that
      // limServer handles.  Audio needs the browser output path: with
      // LIM_OUTPUT=0/1 nothing reaches the server, so there is nothing to
      // speak.
      if (!apply_audio(audio_on_, true)) {
        diag("/audio: browser output is disabled (LIM_OUTPUT=0 or 1); the spoken audio needs it.", "\033[33m");
      }
      continue;
    }
    if (last_cmd_ == Command::REMIND) {
      // Re-send the full system prompt, unescaped, as an ordinary user
      // turn so the LLM re-anchors to its instructions.  It is sent by
      // LIM rather than read by the model: routed through a tool result,
      // the prompt would arrive with PARAM_END (and turn tokens) escaped
      // per the reserved-token contract, and the model's write-back
      // shortcut ("use the exact same text you saw") would then corrupt
      // the tool schema it is being reminded of.
      if (system_prompt_text_.empty()) {
        diag("/remind: no system prompt to re-send (the prompt file is empty).", "\033[33m");
        continue;
      }
      // Otherwise fall through to the ordinary user-message path: step 6
      // expands "/remind" to the system prompt text for the feed (the
      // /undo checkpoint and the readline history keep the typed
      // "/remind" label).
    }
    if (last_cmd_ == Command::REINCARNATE) {
      // Auto-save before reincarnating so nothing is truly lost.
      // Uses the same -clear.save name since reincarnate calls clear_context internally.
      autosave_before_clear();

      string reincarnate_path = LIM_CONFIG_DIR + "/reincarnate";
      ifstream reincarnate_file(reincarnate_path);
      if (!reincarnate_file.is_open()) {
        diag("Reincarnate failed: Cannot open " + reincarnate_path, "\033[31m");
        continue;
      }
      stringstream reincarnate_buffer;
      reincarnate_buffer << "Use the write_file tool to write a new prompt to "
                         << LIM_CONFIG_DIR << "/userprompt. Read the following instructions and compose an appropriate prompt, deferring further detailed thinking to the next session. Do not dither: write it and return without further comment. Spurious leading and trailing newlines in the handoff instructions are fine. Do not resume your task. "
                         << reincarnate_file.rdbuf();
      string reincarnate_text = reincarnate_buffer.str();
      reincarnate_file.close();

      string userprompt_check_path = LIM_CONFIG_DIR + "/userprompt";
      {
        ofstream userprompt_clear(userprompt_check_path, ios::trunc);
        if (!userprompt_clear.is_open()) {
          diag("Warning: Cannot truncate " + userprompt_check_path + " before reincarnate.", "\033[33m");
        }
      }

      diag("Sending reincarnate request to LLM...", "\033[35m");
      log_entry("USER", "[reincarnate] " + reincarnate_text);
      vector<llama_token> reincarnate_tokens = build_new_user_turn_tokens(reincarnate_text);

      if (n_past_ + (int)reincarnate_tokens.size() >= (int)cparams_.n_ctx) {
        string ctx_diag = context_limit_diag(n_past_, state_.last_n_past, reincarnate_tokens.size());
        diag("Context Limit Reached! Cannot process reincarnate" + ctx_diag + ". Type '/clear' to reset.", "\033[31m");
        continue;
      }

      if (!feed_tokens_impl(reincarnate_tokens)) {
        if (stop_generation) stop_generation = 0;
        continue;
      }

      // The reincarnate turn was fed but not appended to the canonical
      // conversation text: invalidate it.  The successful path clears the
      // context again (re-seeding the text); if generation is interrupted
      // before that, the invalid text is rebuilt from the tracker by the
      // next mode 1/2 turn instead of being used stale.
      state_.conversation_text.clear();

      // Log reincarnate tokens to token_log when debug is enabled
      log_tokens("FEED USER_INPUT", reincarnate_tokens, ctx_);

      state_.auto_continue = true;
      state_.reincarnate_mode = true;
      reset_session_state();
      continue;
    }
    if (last_cmd_ == Command::SAVE) {
      string default_path = LIM_LOG_DIR + "/" + to_string(state_.log_index) + SAVE_EXT;
      string save_path = apply_save_dir(save_prefix_.empty() ? default_path : append_save_ext(save_prefix_));

      // Named saves (with a meaningful argument) are cached in fast format
      // for instant restore. Unnamed saves are compact-only since they're
      // ephemeral and overwritten each session.
      bool write_v1 = !save_prefix_.empty();

      diag("Saving session to " + save_path + "...", "\033[35m");

      bool ok = save_session_with_header(state_.all_context_tokens, save_path, write_v1, ctx_, &state_.prompt_checkpoints, state_.log_index);
      if (!ok) {
        diag("Save failed: could not write " + save_path, "\033[31m");
      } else {
        diag("Session saved to " + save_path + " (" + save_diag(state_.prompt_checkpoints.size(), state_.all_context_tokens.size()) + ")", "\033[32m");
        log_entry("SYSTEM", "Session saved to " + save_path);
        prev_was_save_ = true;
      }
      continue;
    }

    if (last_cmd_ == Command::RESTORE) {
      // Consolidated restore: fast path (V1 cache) + pre-turn canary +
      // bounded retry + slow re-decode fallback + common tail (git
      // check, sampler reset, history, browser status).  The status is
      // diagnostic only -- all per-outcome diagnostics live inside
      // perform_restore -- so the loop just continues to the prompt.
      perform_restore(restore_path_);
      continue;
    }

    if (last_cmd_ == Command::DELETE) {
      // Build delete path: require a non-empty argument.
      string dpath = delete_path_;
      if (dpath.empty()) {
        diag("/delete requires a path argument. Usage: /delete <save_file>", "\033[31m");
        continue;
      }
      // Append .save if not already present (matches /save and /load behavior),
      // then prepend LIM_SAVE_DIR to relative paths.
      dpath = apply_save_dir(append_save_ext(dpath));

      // Validate the save file exists.
      struct stat st_del;
      if (stat(dpath.c_str(), &st_del) != 0 || !S_ISREG(st_del.st_mode)) {
        diag("Delete failed: save file not found: " + dpath, "\033[31m");
        continue;
      }

      int cache_removed = 0;
      bool ok = delete_save_and_cache(dpath, g_model_path, &cache_removed);
      if (!ok) {
        diag("Delete failed: could not remove " + dpath, "\033[31m");
      } else {
        string msg = "Deleted " + dpath;
        if (cache_removed > 0) {
          msg += " and " + std::to_string(cache_removed) + " cache file" + (cache_removed > 1 ? "s" : "");
        }
        diag(msg, "\033[32m");
      }
      continue;
    }

    if (last_cmd_ == Command::HELP) {
      diag("Available Commands:", "\033[1;35m");
      for (size_t i = 0; i < sizeof(g_commands) / sizeof(g_commands[0]); ++i) {
        const auto& c = g_commands[i];
        if (!c.description) continue;

        // Group consecutive aliases with the same Command value (e.g., quit/exit).
        string names = c.name;
        for (size_t j = i + 1; j < sizeof(g_commands) / sizeof(g_commands[0]); ++j) {
          if (g_commands[j].cmd == c.cmd && !g_commands[j].description) {
            names += " or /" + string(g_commands[j].name);
          } else {
            break;
          }
        }

        // Align descriptions in a fixed-width column.
        string cmd_col = "  /" + names;

        // Append argument hint based on ArgType.
        if (c.arg == ArgType::PATH) {
          cmd_col += " <path>";
        } else if (c.arg == ArgType::ONOFF) {
          cmd_col += " <on|off>";
        }

        // Expand $LIM_CONFIG_DIR in description.
        string desc = c.description;
        string token = "$LIM_CONFIG_DIR";
        size_t pos;
        while ((pos = desc.find(token)) != string::npos) {
          desc.replace(pos, token.size(), LIM_CONFIG_DIR);
        }

        while (cmd_col.size() < 24) cmd_col += ' ';
        diag((cmd_col + desc).c_str(), "\033[37m");
      }
      diag("Multi-line input: Ctrl+J to insert newline, Enter to submit", "\033[1;35m");
      continue;
    }

    if (last_cmd_ == Command::CONTINUE) {
      // A muted (interrupted) turn that still resumes a generation: the
      // next generate_response sends the server "resume" so the held
      // unspoken remainder is spoken before the resumed text (audio_on_
      // && audio_suppressed_ is only true right after such an interrupt;
      // an explicit /audio or /load re-sync has already cleared the
      // suppression).  With nothing to resume the audio branch below
      // reopens the speech at the prompt instead.
      if (audio_on_ && audio_suppressed_) audio_resume_ = true;
      if (held_call_pending_) {
        // A Ctrl+C paused the turn during a LIM_TTS_SYNC hold, before the call
        // was dispatched: run that call now.  gen_result_ still describes it,
        // so process_tool_call dispatches exactly the one that was waiting and
        // feeds its result; no generation runs first, because the model has
        // already produced this call.  The chain then continues as it would
        // have without the pause (the executor's own auto-continue).
        held_call_pending_ = false;
        diag("Resuming held tool call...", "\033[1;33m");
        if (process_tool_call()) continue;
        if (state_.tool_correction_mode && handle_tool_correction()) continue;
        continue;  // an ejection ends the turn: back to the prompt
      }
      if (state_.tool_interrupt_pending) {
        state_.prev_was_interrupted = false;
        diag("Resuming after tool interruption...", "\033[1;33m");
        state_.auto_continue = true;
        user_input = "";
      } else if (state_.prev_was_interrupted) {
        state_.prev_was_interrupted = false;
        diag("Resuming generation...", "\033[1;33m");
        state_.auto_continue = true;
        user_input = "";
      } else if (audio_on_ && audio_suppressed_) {
        // Nothing to resume, but the speech is muted (a Ctrl+C during the
        // audio): reopen it now -- the browser re-speaks the held tail.
        // Transparent to the LLM: asking the model to keep going is a
        // real user turn (type "continue"), not a /continue.
        audio_suppressed_ = false;
        audio_resume_ = false;
        stream_audio("resume");
        log_entry("SYSTEM", "Audio output on");
        diag("Audio resumed", "\033[1;32m");
        // Keep the terminal in step with the reopened speech: the
        // cancelled wait's turn-notify is still in flight behind the
        // held tail, so the server answers it when the re-spoken tail
        // reaches the browser -- defer the prompt on that reply, as a
        // completed turn does (a Ctrl+C cancels the wait and re-mutes;
        // the next /continue reopens again).  A reply that already
        // landed (the tail was fully displayed before the mute) needs
        // no wait: the prompt lands and the <=1-min audio tail plays
        // out after it.
        if (wait_prompt_inflight()) {
          temp_mute_audio();
        }
        continue;
      } else {
        // Nothing to resume: the previous turn completed (or no turn
        // happened, or a mid-turn position after /undo).  Return silently
        // to the prompt -- /continue resumes a live interruption only; a
        // continuation is a real user turn (type "continue"), and an
        // assistant prefill would let the model self-confirm a pending
        // question (e.g. "shall I commit?").
        continue;
      }
    }

    // 3. Reject unrecognized commands before they reach the LLM
    if (last_cmd_ == Command::NONE && !user_input.empty() && user_input[0] == '/') {
      // Only show "Unknown command" if no known command name was matched at all.
      // If handle_command returned NONE because of extra arguments on a recognized
      // command, it already printed its own warning -- don't double-report.
      if (!match_command(user_input.substr(1))) {
        diag("Unknown command: " + user_input + ". Type /help for available commands.", "\033[33m");
      }
      continue;
    }

    // 4. Skip empty input when not auto-continuing
    if (user_input.empty() && !state_.auto_continue) continue;

    // 5. Browser/TTY setup
    bool browser_connected = check_browser_connected();

    if (browser_connected && g_browser_warning_suppressed) {
      g_browser_warning_suppressed = false;
    }

    if (should_output_to_browser()) {
      if (!g_browser_warning_suppressed && !browser_connected) {
        browser_connected = prompt_for_browser_connection();
        if (!browser_connected) {
          disable_browser_output();
        }
      }
    }

    // 6. Feed user message (if non-empty)
    if (!user_input.empty()) {
      announce_session_if_pending();
      prev_was_save_ = false;
      // /remind is an alias for the system prompt: the feed routes below
      // take the expanded text, while last_user_input_ (the /undo label)
      // and the readline history keep the typed "/remind".
      string feed_input = (user_input == "/remind") ? system_prompt_text_ : user_input;
      last_user_input_ = user_input;
      // A new prompt finalizes any provisional interrupt checkpoint: the
      // feed prepends the turn close and the checkpoint stands at the
      // interrupt position (a legitimate mid-turn undo target).
      state_.interrupted_checkpoint_idx = -1;
      // A new prompt abandons a pending latched 90% crossing: its
      // /continue cp is dropped (the turn it belongs to is over).
      ctx_limit_latch_ = false;
      // A new turn earns a fresh auto-scold: the budget is per chain, not per life.
      state_.auto_sloppy_used = false;

      // Chatbot mode: re-decode full history each turn for comparison
      if (chatbot_mode == 1 && !state_.all_context_tokens.empty()) {
        // Mode 1: standard chatbot.  The conversation is held as TEXT
        // (like a plain chat UI): each turn re-tokenizes the full
        // conversation text and re-decodes everything from scratch --
        // no KV reuse.  Per-turn cost: O(N) re-tokenize + O(N) re-decode.
        // The canonical text is maintained per turn (see
        // SessionState::conversation_text), so steady state is a pure
        // append -- the one-time detokenize round-trip only runs after
        // an event that discarded the text (build_full_conversation_text).
        // Timing: text append + re-tokenize + clear + full re-decode
        // (modes 1/2 force LIM_HONEST_SPEED=1, so it is part of the
        // measured TPS).
        auto feed_start = chrono::high_resolution_clock::now();

        // 1. New turn text (same construction as the mode 2 branch).
        string new_turn_text = build_new_user_turn_text(feed_input);

        // 2. Full conversation text: canonical text + new turn, or the
        // one-time detokenize reconstruction if the text was discarded.
        string full_text =
          build_full_conversation_text(state_.all_context_tokens, new_turn_text);

        // 3. Re-tokenize the full conversation in one pass: BOS at
        // position 0 iff the cached stream started with BOS (see
        // build_system_prompt_tokens), and parse_special=true so literal
        // turn-marker strings round-trip back into special tokens.
        vector<llama_token> full_request =
          common_tokenize(vocab_, full_text, should_add_bos(state_.all_context_tokens), true);

        // Fail fast if the full request cannot fit in the context (like
        // the mode 2 and restore paths), before touching the KV cache.
        if ((int)full_request.size() >= (int)cparams_.n_ctx) {
          auto feed_end = chrono::high_resolution_clock::now();
          state_.last_feed_time = chrono::duration<double>(feed_end - feed_start).count();
          diag("Context Limit Reached! Mode 1 full request does not fit" +
               context_limit_diag(n_past_, state_.last_n_past, full_request.size()) +
               ". Type '/clear' to reset.", "\033[31m");
          continue;
        }

        // 4. A plain chatbot has no persistent cache: clear and re-decode
        // the whole request from scratch.
        llama_memory_clear(llama_get_memory(ctx_), true);
        n_past_ = 0;
        state_.all_context_tokens.clear();
        state_.prompt_checkpoints.clear();
        state_.checkpoint_stack_offset = 0;
        state_.tool_correction_checkpoint_idx = -1;
        state_.interrupted_checkpoint_idx = -1;
        state_.rs_checkpoint_saved_this_turn = false;
        llama_sampler_reset(smpl_);

        diag("Chatbot mode 1: re-decoding " + to_string(full_request.size()) +
             " tokens (" + to_string(full_text.size()) + " chars of conversation text)", "\033[90m");
        if (!feed_tokens_impl(full_request)) continue;
        // The feed succeeded: the tracker is exactly full_request, so the
        // canonical text is valid again.
        state_.conversation_text = full_text;
        auto feed_end = chrono::high_resolution_clock::now();
        state_.last_feed_time = chrono::duration<double>(feed_end - feed_start).count();
        log_tokens("FEED MODE1_FULL", full_request, ctx_);
        // Perform the logging/browser output that feed_user_message would do,
        // but skip its token feeding since we already included the input above.
        if (!state_.auto_continue) {
          log_entry("USER", feed_input);
          stream_user_input_html(feed_input);
        }
        // Skip feed_user_message -- tokens already fed. Fall through to generate_response().
      } else if (chatbot_mode == 2 && !state_.all_context_tokens.empty()) {                // Mode 2: cache-aware prefix matching (emulates llama-server behavior).
        // Emulate llama-server: the KV cache persists across turns, but every
        // request re-tokenizes the full conversation from scratch and decodes
        // only the delta after the longest token prefix still in the cache.
        // Per-turn cost (steady state): O(N) text append + O(N) re-tokenize +
        // O(N) prefix compare + O(delta) decode -- the detokenize tax the
        // server never pays is gone; the one-time detokenize reconstruction
        // (inside build_full_conversation_text) only runs after an event
        // that discarded the text.
        vector<llama_token> saved_history = state_.all_context_tokens;

        // Timing: text append + re-tokenize + prefix match + decode delta.
        // All of it lands in last_feed_time (modes 1/2 force
        // LIM_HONEST_SPEED=1, so it is part of the measured TPS).
        auto feed_start = chrono::high_resolution_clock::now();

        // 1. New turn text (same construction as the mode 1 branch).
        string new_turn_text = build_new_user_turn_text(feed_input);

        // 2. Full conversation text, exactly as the server would receive it:
        // the canonical conversation text (maintained per turn; see
        // SessionState::conversation_text) plus the new turn.  Steady state
        // is a pure append -- the one-time detokenize reconstruction only
        // runs when the text was discarded (session start, /undo, /load,
        // tool rollback).
        string full_text = build_full_conversation_text(saved_history, new_turn_text);

        // 3. Re-tokenize the full conversation in one pass: BOS at position 0
        // iff the cached stream started with BOS (see
        // build_system_prompt_tokens / should_add_bos), and parse_special=true
        // so literal turn-marker strings round-trip back into special tokens.
        vector<llama_token> full_request =
          common_tokenize(vocab_, full_text, should_add_bos(saved_history), true);

        // Fail fast if the full request cannot fit in the context (like the
        // restore path), before touching the KV cache.
        if ((int)full_request.size() >= (int)cparams_.n_ctx) {
          auto feed_end = chrono::high_resolution_clock::now();
          state_.last_feed_time = chrono::duration<double>(feed_end - feed_start).count();
          diag("Context Limit Reached! Mode 2 full request does not fit" +
               context_limit_diag(n_past_, state_.last_n_past, full_request.size()) +
               ". Type '/clear' to reset.", "\033[31m");
          continue;
        }

        // 4. Real prefix match: longest i with saved_history[i] ==
        // full_request[i].  Now that re-tokenization is real, the match can be
        // shorter than the cache (drift), and the request can be shorter than
        // the cache (round-trip truncation).
        size_t match_len = 0;
        size_t min_len = std::min(saved_history.size(), full_request.size());
        while (match_len < min_len && saved_history[match_len] == full_request[match_len]) {
          match_len++;
        }

        // Position the suffix feed is decoded from.  Normally match_len; on
        // drift the KV tail is removed and the feed starts where the cache was
        // truncated (the drift point, or an earlier prompt checkpoint on
        // hybrid models, or 0 after a full clear).
        size_t cut = match_len;
        if (match_len < saved_history.size()) {
          // Stale KV tail: positions match_len..end hold cache entries for
          // tokens the re-tokenized request no longer has.  Remove them so the
          // suffix decodes at the right positions and the token tracker and KV
          // cache stay consistent.  llama-server does the same: truncate the
          // cache where the match ends and re-parse the suffix.  The re-parsed
          // suffix is canonical, so the next turn matches fully again (the
          // drift is a one-time cost).
          llama_memory_t mem = llama_get_memory(ctx_);
          int cp_idx = -1;
          bool rm_ok = llama_memory_seq_rm(mem, 0, (llama_pos)match_len, -1);
          if (!rm_ok) {
            // Hybrid model: seq_rm also needs the recurrent (R/S) state at
            // the cut point, which is only checkpointed at prompt returns.
            // Anchor the cut at the newest prompt checkpoint at or before
            // the drift point: restore its recurrent state (like the undo
            // path), truncate there, and re-decode the shorter suffix.
            for (int i = (int)state_.prompt_checkpoints.size() - 1; i >= 0; i--) {
              if (state_.prompt_checkpoints[i].n_past <= (int)match_len &&
                  i - state_.checkpoint_stack_offset >= 0) {
                cp_idx = i;
                break;
              }
            }
            if (cp_idx >= 0) {
              int target = state_.prompt_checkpoints[cp_idx].n_past;
              llama_memory_rs_checkpoint_restore(mem, 0,
                                                 (uint32_t)(cp_idx - state_.checkpoint_stack_offset));
              if (llama_memory_seq_rm(mem, 0, (llama_pos)target, -1)) {
                cut = (size_t)target;
                rm_ok = true;
              }
            }
          }
          if (rm_ok) {
            n_past_ = (int)cut;
            if (cut != match_len) {
              diag("Chatbot mode 2: re-tokenization drift at token " + to_string(match_len) +
                   " of " + to_string(saved_history.size()) +
                   "; re-decoding from prompt checkpoint " + to_string(cut), "\033[35m");
              // Slots beyond the anchor describe the old (drifted) tail:
              // prune them so a later undo re-decodes instead of restoring
              // stale R/S state.  (No-op when the anchor is the newest
              // checkpoint, the common case.)
              int live_top = cp_idx - state_.checkpoint_stack_offset;
              if (live_top < (int)state_.prompt_checkpoints.size() - 1 - state_.checkpoint_stack_offset) {
                llama_memory_rs_checkpoint_prune(mem, 0, (uint32_t)live_top);
                state_.checkpoint_stack_offset = cp_idx + 1;
              }
              state_.tool_correction_checkpoint_idx = -1;
              state_.rs_checkpoint_saved_this_turn = false;
            }
          } else {
            // No usable recurrent state at or before the drift point:
            // clear and re-decode the full request from scratch (like the
            // undo fallback).  Recurrent checkpoints are lost with the clear.
            diag("Chatbot mode 2: re-tokenization drift at token " + to_string(match_len) +
                 " of " + to_string(saved_history.size()) +
                 "; regenerating KV cache", "\033[35m");
            llama_memory_clear(mem, true);
            n_past_ = 0;
            cut = 0;
            state_.checkpoint_stack_offset = (int)state_.prompt_checkpoints.size();
            state_.tool_correction_checkpoint_idx = -1;
            state_.rs_checkpoint_saved_this_turn = false;
          }
          // feed_tokens_impl appends to the tracker: shrink it to the cut
          // point first so it ends up exactly full_request after the suffix feed.
          state_.all_context_tokens.resize(cut);
          // Drop checkpoints beyond the (possibly shorter) new sequence.
          int full_len = (int)full_request.size();
          state_.prompt_checkpoints.erase(
            std::remove_if(state_.prompt_checkpoints.begin(), state_.prompt_checkpoints.end(),
                           [full_len](const PromptCheckpoint& cp) { return cp.n_past > full_len; }),
            state_.prompt_checkpoints.end());
        }

        // 5. Decode only the delta after the cut point (normally the matched
        // prefix; earlier on drift, where the KV cache was truncated).
        vector<llama_token> delta(full_request.begin() + cut, full_request.end());
        diag("Chatbot mode 2: prefix match " + to_string(match_len) + "/" +
             to_string(saved_history.size()) + " tokens, decoding " +
             to_string(delta.size()) + " new", "\033[90m");
        if (!delta.empty() && !feed_tokens_impl(delta)) {
          auto feed_end = chrono::high_resolution_clock::now();
          state_.last_feed_time = chrono::duration<double>(feed_end - feed_start).count();
          continue;
        }

        // The feed succeeded: the tracker is exactly full_request (after
        // the possible drift truncation), so the canonical text is valid
        // again and the next turn appends to it.
        state_.conversation_text = full_text;

        auto feed_end = chrono::high_resolution_clock::now();
        state_.last_feed_time = chrono::duration<double>(feed_end - feed_start).count();
        if (!delta.empty()) log_tokens("FEED MODE2_DELTA", delta, ctx_);
        // Logging
        if (!state_.auto_continue) {
          log_entry("USER", feed_input);
          stream_user_input_html(feed_input);
        }

      } else {
        state_.last_feed_time = 0.0;
      }

      // Mode 1 already fed tokens above and falls through to generate_response().
      // Mode 2 fed tokens only when cache existed; otherwise needs feed_user_message.
      // Mode 0 always uses feed_user_message.
      if (chatbot_mode == 1 && !state_.all_context_tokens.empty()) {
        // Already fed history + new turn tokens above.
      } else if (chatbot_mode == 2 && !state_.all_context_tokens.empty()) {
        // Already fed delta tokens above.
      } else if (!feed_user_message(feed_input)) {
        continue;
      }
    }

    // 7. Generate response
    auto gen_result = generate_response();

    // A Ctrl+C that interrupts the generation of an active /input batch latches
    // the stop flag: get_user_input() ends the batch and returns to the normal
    // prompt on the next iteration (stop_generation itself is reset at the top
    // of the loop, so it cannot be checked there).
    if (input_active_ && gen_result.was_interrupted) input_batch_stop_ = true;

    // 7b. Thinking-simulation tripwire: the generation aborted because the
    // model emitted a nested think opener inside its still-open thinking
    // block -- the signature of a model that has started simulating the
    // conversation (tool calls + fabricated tool results) as literal text
    // inside its thinking.  The aborted tokens stay in the context (the model
    // already conditioned on them and the tracker/KV/mirror remain in
    // lockstep -- no rollback).  Resuming the turn in place reliably re-trips;
    // what recovers the model is a fresh user turn, so we feed a short
    // "continue" user turn and auto-continue.  No verbose correction is sent
    // to the model (it wasted context without helping) and nothing is
    // streamed to the browser.  last_user_input_ keeps the real prompt, so the
    // turn-end checkpoint is labeled correctly (no extra checkpoint for the
    // recovery).  The auto-continue depth cap (LIM_MAX_AUTO_CONTINUE) bounds
    // the retries.
    while (gen_result.thinking_sim_abort) {
      if (g_auto_continue_depth_ >= max_auto_continue_) {
        diag("System: Model kept re-triggering the thinking simulation (nested " + g_model_tokens.think_start + " tag); auto-continue budget exhausted. Aborting to prompt.", "\033[1;31m");
        state_.auto_continue = false;
        break;
      }
      g_auto_continue_depth_++;
      diag("System: Model began simulating the conversation inside its thinking block (nested " + g_model_tokens.think_start + " tag); sending 'continue' to recover.", "\033[1;33m");

      // Log the aborted segment -- the record of exactly where the simulation
      // began; the resumed segment is logged by step 9 (or process_tool_call)
      // as usual.
      if (!gen_result.text.empty()) {
        log_entry("ASSISTANT", gen_result.text);
      }

      // build_new_user_turn_tokens prepends the ChatML turn-end close (the
      // aborted turn is mid-turn, so position_ends_mid_turn() is true) and
      // wraps "continue" as a fresh user turn -- the same tokens a user's own
      // "continue" produces, which is what reliably recovers the model.  A
      // fresh generation starts with the model's own think opener, so
      // thinking_block_open is left false (a mid-think resume would re-trip).
      // The close decision is captured BEFORE the token build consumes
      // prev_was_interrupted: the canonical conversation text (benchmark
      // modes 1/2) must mirror the fed tokens, close included -- without
      // this turn the next mode 1/2 re-tokenization drifts from the KV.
      const bool cont_close = state_.prev_was_interrupted || position_ends_mid_turn();
      vector<llama_token> cont_tokens = build_new_user_turn_tokens("continue");

      if (n_past_ + (int)cont_tokens.size() >= (int)cparams_.n_ctx || !feed_tokens_impl(cont_tokens)) {
        diag("System: Thinking-simulation recovery aborted: could not feed 'continue' (" + std::to_string(cont_tokens.size()) + " tokens needed, " + std::to_string(cparams_.n_ctx - n_past_) + " available). Type '/clear' to reset.", "\033[1;31m");
        state_.auto_continue = false;
        break;
      }
      log_tokens("FEED THINKING_SIM_CONTINUE", cont_tokens, ctx_);
      log_entry("USER", "continue");
      // The feed succeeded: keep the canonical text in lockstep (only when
      // it is currently valid -- an empty text is rebuilt from the tracker
      // by the next mode 1/2 turn instead of being appended to stale state).
      if (maintains_conversation_text() && !state_.conversation_text.empty()) {
        state_.conversation_text += new_user_turn_text(cont_close, "continue");
      }

      state_.auto_continue = true;
      gen_result = generate_response();
      // Loop top: a repeat trip feeds another "continue" (bounded by the
      // auto-continue cap); a clean resume falls through to step 8 (tool
      // call) or the turn end.
    }

    // 8. Process tool call
    if (process_tool_call()) {
      // A 90% crossing return (ctx_limit_interrupt) that also completed a
      // tool call: the tool handoff auto-continued the turn (process_tool_call
      // returned true), so the checkpoint block below is bypassed for this
      // return and the turn does not end here.  Latch the crossing so its
      // /continue cp is pushed at the turn-end prompt return instead (top of
      // the checkpoint block); a new prompt or /clear abandons it.  A
      // non-crossing tool handoff has nothing to latch; a crossing whose tool
      // handoff does NOT auto-continue (ejection) falls through to the
      // checkpoint block in this iteration, where the gate handles it.
      if (gen_result.was_interrupted && gen_result.ctx_limit_interrupt) ctx_limit_latch_ = true;
      continue;
    }

    // 8a. Stuck tool call (silent-loop abort): handle identically to an invalid
    // tool call -- consume this call's correction attempt, then run the same
    // correction cycle in step 8b (feed system prompt, regenerate once,
    // roll back to right after FUNC_START, inject the clean call -- or, in a
    // fresh context with no prompt checkpoints yet, execute the clean call
    // in place without rolling back). The garbage tokens are simply part of
    // what the rollback removes (fresh context: they stay in the LLM's
    // history with the rest of the correction).
    // The slot may be stale when MTP speculation left the recurrent state
    // ahead of n_past_ at the FUNC_START (uncommitted verify cells: the hook
    // skipped the save) -- the rollback in step 8b handles that by re-decoding
    // the suffix from the newest prompt checkpoint (never a full-context
    // re-decode).  Ejects when this call's correction attempt is already
    // spent.
    if (gen_result.stuck_in_tool_call) {
      if (!state_.correction_attempted_this_turn) {
        diag("System: Invalid tool call. Attempting correction.", "\033[1;33m");
        state_.correction_attempted_this_turn = true;
        state_.tool_correction_mode = true;
      } else {
        diag("Aborting to prompt.", "\033[1;31m");
      }
    }

    // 8b. Tool-call correction: feed system prompt, wait for valid tool call,
    // roll back, inject into Assistant field, then let process_tool_call
    // execute (handle_tool_correction).  It returns true only when a
    // handoff auto-continues the turn; every ejection and a handoff that
    // ends the turn return false, and the turn falls through to the
    // prompt-return block below (checkpoint recorded at the
    // ejection/turn-end position, like any other turn end).
    if (state_.tool_correction_mode) {
      if (handle_tool_correction()) continue;
    }

    // 9. Log assistant output (skip if already logged via process_tool_call)
    if (!state_.auto_continue && !assistant_logged_this_turn_ && !gen_result.text.empty()) log_entry("ASSISTANT", gen_result.text);

    // Reset per-turn failure state before returning to the user prompt.
    // Correction state is only meaningful within a single auto-continue
    // chain; once the user gets control back, it starts fresh.
    // tool_interrupt_pending is NOT cleared here: it is the /continue
    // handoff (consumed by the next generate_response as
    // was_mid_tool_call_).  Staleness is covered by the clears in
    // feed_user_message (new prompt) and reset_session_state (/clear,
    // /reincarnate, restore failure).
    reset_turn_failure_latches();

    // 10. Handle reincarnate completion
    if (handle_reincarnate_completion()) continue;

    // Record checkpoint at every prompt return for partial restore.
    // Only save once per user turn -- clear last_user_input_ after use so that
    // subsequent tool-call iterations within the same turn don't create
    // duplicates.  The 90% context force-end (ctx_limit_interrupt) pushes its
    // crossing checkpoint even when last_user_input_ is empty: the turn may
    // have already spent its first prompt return (an earlier interrupt +
    // /continue), and the crossing must still get a PERMANENT /undo
    // checkpoint and the seamless auto-resume; dropping to the prompt there
    // (the old behavior) lost both, and the resumed generation's warn-only
    // check (the crossing already consumed) could never make up the
    // checkpoint.  A crossing return that also completed a tool call is
    // latched instead (step 8 bypasses this block for the auto-continue)
    // and its /continue cp is pushed here at the turn-end prompt return.
    const bool ctx_limit = gen_result.was_interrupted &&
                           gen_result.ctx_limit_interrupt;
    // Latched 90% crossing: the crossing return also completed a tool call
    // whose handoff auto-continued the turn (step 8), so this checkpoint
    // block was bypassed for that return and the latch was set instead of
    // pushing.  Now the turn has ended with a real prompt return
    // (!auto_continue): push the PERMANENT /continue cp at the current
    // position.  A new prompt (feed) or /clear clears the latch first, so it
    // is only consumed when the crossing turn actually ends.  When
    // last_user_input_ is also non-empty -- the common case, since the latch
    // is set mid-turn after the prompt was fed -- the gate below additionally
    // pushes this turn's prompt-labelled cp at the same position; the
    // double-push is harmless: every cp keeps the one-entry-per-
    // prompt_checkpoint invariant.
    if (ctx_limit_latch_ && !state_.auto_continue) {
      push_turn_checkpoint(n_past_, CTX_LIMIT_TURN_END_LABEL);
      ctx_limit_latch_ = false;
    }
    if (!last_user_input_.empty() || (ctx_limit && !state_.auto_continue)) {
      push_turn_checkpoint(n_past_,
                           ctx_limit ? CTX_LIMIT_TURN_END_LABEL : last_user_input_);

      if (ctx_limit) {
        // 90% context housekeeping: the checkpoint just pushed is
        // PERMANENT (not provisional) -- a /undo target at the 90%
        // crossing position -- labeled with the "/continue" placeholder.
        // The gate is entered here either because last_user_input_ is
        // non-empty (a fresh-prompt turn crossing in-gate) or because
        // ctx_limit && !auto_continue (a mid-turn crossing whose turn
        // already spent its prompt return on an earlier interrupt +
        // /continue, so last_user_input_ is EMPTY -- the case that used
        // to silently drop the checkpoint and the auto-resume).
        // last_user_input_ keeps this turn's prompt when present, so the
        // resumed turn's real turn-end checkpoint is labeled with it.
        // Auto-resume without dropping to the prompt: the batch still holds the
        // last row's logits, so the next generate_response() picks up
        // exactly where this one paused (as with Ctrl-C + /continue)
        // and the LLM never sees the break.  prev_was_interrupted is
        // left true so that if the auto-resume fails (context
        // exhaustion, tripwire budget exhausted) and the user gets the
        // prompt, /continue can resume the turn; it is cleared by the
        // normal EOG completion in generate_response() when the
        // auto-resume succeeds.  The "/continue" label appears in the
        // /undo list from the checkpoint itself; after an /undo,
        // repopulate_history() re-adds checkpoint prompts (including
        // "/continue") to readline history in checkpoint order.  The
        // crossing checkpoint is never marked provisional, so the
        // turn-end move below (an earlier interrupt's provisional
        // checkpoint) can only overwrite its own older slot.
        state_.auto_continue = true;
      } else {
        // An interrupted return leaves the context mid-turn: the checkpoint
        // just pushed is provisional until the user either /continue-resumes
        // the turn (the completion overwrites it in place, below) or types a
        // new prompt (finalizes it at the interrupt position, step 6).
        if (gen_result.was_interrupted) {
          state_.interrupted_checkpoint_idx = (int)state_.prompt_checkpoints.size() - 1;
        }

        last_user_input_.clear();
      }
    } else if (state_.interrupted_checkpoint_idx >= 0 &&
               state_.interrupted_checkpoint_idx < (int)state_.prompt_checkpoints.size() &&
               !gen_result.was_interrupted) {
      // /continue resumed the interrupted turn and it has now ended (EOG or
      // ejection): move the provisional interrupt checkpoint to the turn
      // end in place -- the same slot reuse as the tool-correction
      // overwrite above, so the stack keeps one entry per prompt_checkpoint.
      // The label (prompt text) is unchanged; only the position and the
      // R/S state advance.
      PromptCheckpoint& cp = state_.prompt_checkpoints[state_.interrupted_checkpoint_idx];
      cp.n_past = n_past_;
      llama_memory_t mem = llama_get_memory(ctx_);
      int stack_idx = state_.interrupted_checkpoint_idx - state_.checkpoint_stack_offset;
      if (stack_idx >= 0) {
        llama_memory_rs_checkpoint_overwrite(mem, 0, (uint32_t)stack_idx);
      }
      state_.interrupted_checkpoint_idx = -1;
    }
  }

  return true;
}

// ============================================================================
// run_chat_session: thin wrapper that creates a ChatSession and runs it
// ============================================================================

bool run_chat_session(
  llama_context* ctx,
  const llama_vocab* vocab,
  llama_sampler* smpl,
  common_batch& batch,
  int& n_past,
  const llama_context_params& cparams,
  const vector<llama_token>& system_tokens,
  const string& system_prompt_text,
  SessionState& state
  ) {
  ChatSession session(ctx, vocab, smpl, batch, n_past, cparams,
                      system_tokens, system_prompt_text, state);
  return session.run();
}

#include "token_generator.h"
#include "tokens.h"
#include "parsers.h"
#include "output.h"
#include "session_utils.h"
#include "signals.h"
#include "tools.h"
#include "model.h"
#include "mtp.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <algorithm>
#include <iomanip>
#include <string_view>
#include <readline/readline.h>

using namespace std;
using namespace Tokens;

// Tail windows for the incremental scans below: a token can split a marker
// across a boundary, so each scan must re-cover a full marker at the tail
// of generated_text_ (2x the marker for margin).  Derived from the marker
// constants at compile time so the windows can never drift out of sync with
// the markers they serve.
static constexpr size_t FUNC_SEARCH_TAIL = 2 * std::strlen(FUNC_START);

// Forward declarations for functions defined in main.cc
extern void diag(const string& msg, const char* color);
extern bool is_debug;
extern ChatLog chat_log;
extern ofstream token_log;
extern int speed_update_interval;

// --- Helper to escape token piece strings for token log ---
string escape_token_piece(const string& s) {
  string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c == '"') out += "\\\"";
    else out += c;
  }
  return out;
}

// --- Helper to strip thinking and tool-call tags from a string ---
void _strip_think_and_tool_tags(string& str) {
  static const vector<string> all_tags = {
    g_model_tokens.think_start, g_model_tokens.think_end,
    FUNC_START, FUNC_END,
    PARAM_START, PARAM_END
  };
  strip_tags(str, all_tags);
}

// File-scope statics for EOG recovery diagnostics
static int eog_event_count = 0;
static int total_poll_iters = 0;
static int max_poll_iters = 0;
static int last_printed_eog = 0;

TokenGenerator::TokenGenerator(llama_context* ctx, const llama_vocab* vocab,
                               llama_sampler* smpl, common_batch& batch,
                               int& n_past, const llama_context_params& cparams,
                               double turn_timeout_sec, bool was_mid_tool_call,
                               int last_n_past, int& last_context,
                               std::vector<llama_token>* out_tokens,
                               double feed_time,
                               bool is_reincarnating,
                               std::function<void(bool lockstep)> on_tool_start,
                               bool was_mid_thinking_block,
                               int canary_max_tokens,
                               bool canary_silent)
: ctx_(ctx), vocab_(vocab), smpl_(smpl), batch_(batch), n_past_(n_past),
  last_context_(last_context),
  cparams_(cparams), turn_timeout_sec_(turn_timeout_sec), feed_time_(feed_time),
  think_stream_(stream_think),
  print_pos_(0),
  in_tool_call_stream_(was_mid_tool_call),
  in_parameter_(false),
  tool_start_(was_mid_tool_call ? 0 : string::npos),
  tool_end_(string::npos),
  trigger_tool_execution_(false),
  func_search_pos_(0),
  context_warned_this_turn_(false),
  // Resuming mid-think: the opening tag was already in the context before
  // the interrupt, so start with the block open (think_start_ = 0 keeps
  // the open-tag re-search and the depth count from double-counting;
  // raw tool tokens are skipped as prose until think_end is found) and
  // skip the buffered first-chunk path so the opening tag is not emitted
  // to the terminal a second time.
  in_thinking_block_(was_mid_thinking_block),
  think_start_(was_mid_thinking_block ? 0 : string::npos),
  think_end_(string::npos),
  think_depth_(1),
  think_scan_pos_(0),
  think_reopen_from_(0),
  think_buffering_(!was_mid_thinking_block),
  t_count_(0),
  on_tool_start_(std::move(on_tool_start)),
  last_n_past_(last_n_past),
  was_mid_tool_call_(was_mid_tool_call),
  is_reincarnating_(is_reincarnating),
  out_tokens_(out_tokens),
  tool_call_outside_param_count_(0),
  eog_recovered_this_token_(false),
  canary_max_tokens_(canary_max_tokens),
  canary_silent_(canary_silent)
{
  generated_text_.reserve(32768);
  unprinted_text_.reserve(1024);
  if (was_mid_tool_call) {
    // Resuming mid-tool-call: the call's own FUNC_START was fed before the
    // interrupt and is not in generated_text_, so the tool-end scan starts
    // at 0 (the first tokens may complete a leading FUNC_START, which is
    // then skipped, matching the reference's search_from 0).
    tool_end_scan_.begin(0);
  }
}

// Record the text a stuck call left behind.  Written at detection because the
// correction cycle that follows replaces the generation result before the main
// loop logs assistant output, so nothing else preserves it.  Head and tail with
// an elision bound what a runaway generation can write, and the total length is
// stated so the omission reads as an omission rather than a short call.
static void log_stuck_call(const string& text, int outside_param_tokens) {
  if (!chat_log.is_open()) return;
  constexpr size_t HEAD = 400, TAIL = 200;
  string body = text;
  if (text.size() > HEAD + TAIL) {
    body = text.substr(0, HEAD) + "\n... [" + to_string(text.size() - HEAD - TAIL) +
           " bytes elided] ...\n" + text.substr(text.size() - TAIL);
  }
  chat_log << "=== STUCK TOOL CALL (" << outside_param_tokens << " tokens outside parameters, "
           << text.size() << " bytes generated) ===\n" << body << "\n\n";
  chat_log.flush();
}

TokenGenerator::Result TokenGenerator::generate() {
  auto start = chrono::high_resolution_clock::now();


  bool was_interrupted = false;
  bool early_exit = false;
  bool stuck_in_tool_call = false;
  // Tokens outside parameters when the guard tripped, held until generation
  // ends: whether the call can be completed is only known there (see below).
  int stuck_report = 0;
  bool ended_on_eog = false;
  // Thinking-simulation tripwire: set when the depth-matching scan finds a
  // nested OPEN think tag inside the still-open block (see the scan below).
  bool thinking_sim_abort = false;
  // Set when the loop exits with the last appended piece unfed (the
  // tripwire break, below): the trailing unfed_tail_len characters of
  // `text` are not in the tracker/KV.
  size_t unfed_tail_len = 0;
  bool ctx_limit_interrupt = false;
  // Swallowed in-block EOG count (EOG block in the token loop below).
  // Resets only on an EOG sampled outside the block, so the cap bounds
  // the TOTAL in-block swallows since the last out-of-block EOG, even
  // when they are separated by regular tokens: an EOG-word-EOG-word
  // degenerate loop still hits the cap and ends the turn.
  int think_eog_count = 0;

  // Edge detector for the think-stream flush: in_thinking_block_ is
  // recomputed every iteration, and a true->false edge (think end,
  // spurious-EOG recovery, or anything else that closed the block)
  // flushes the buffered think text before any non-think output of
  // this iteration reaches the browser.
  bool prev_in_thinking_block = in_thinking_block_;
  // Set when FUNC_START just became fully present in generated_text_ this
  // iteration; the on_tool_start_ hook is then fired after the end-of-iteration
  // feed so n_past lands exactly right after FUNC_START.  Fires at most once
  // per generation (tool_start_ never transitions back to npos, and a resume
  // mid-tool-call starts with tool_start_ == 0 so no transition occurs).
  bool tool_start_hook_pending = false;

  // Silent-loop threshold: max tokens allowed outside parameters while inside
  // a tool call before aborting. Constant for the run -- read once per turn,
  // not per token.
  static constexpr int DEFAULT_OUTSIDE_PARAM_LIMIT = 100;
  const char* outside_param_env = getenv("LIM_TOOL_IGNORE");
  int outside_param_limit = (outside_param_env != nullptr && strlen(outside_param_env) > 0) ? atoi(outside_param_env) : DEFAULT_OUTSIDE_PARAM_LIMIT;
  outside_param_limit = std::max(1, outside_param_limit);

  // Generation timing: matches llama-cli's "Generation: X t/s" (t_token_generation).
  // t_gen_start is set after sampling the first token (with synchronize), and
  // t_gen_end is updated after every subsequent sample+sync, including the last.
  // This measures N sampling operations + (N-1) decode cycles, identical to
  // llama-cli's server-context.cpp timing window.
  double gen_wall_time = 0.0;
  auto t_gen_start = chrono::high_resolution_clock::now();
  auto t_gen_end   = t_gen_start;

  while (true) {
    if (stop_generation) {
      if (canary_silent_) {
        // Canary probe: a signal arrived during the pre-turn decode --
        // stop silently.  The caller judges the origin rounds that
        // did run (or treats an empty probe as clean) and rolls the
        // probe back to the restore point.
        stop_generation = 0;
        g_was_interrupted = 0;
        break;
      }
      // Reset terminal color state (moved out of the SIGINT handler: iostream
      // is not async-signal-safe).  LLM text streams in default color, so this
      // is a safety net against a stray color before the interrupt notice.
      console("\033[0m");
      consoleFlush();
      diag("Task Interrupted by User", "\033[31m");
      // Flush any pending think chunk before the interrupt notice so
      // the browser shows the thinking content first.
      think_stream_.flush();
      stream("\n\n[Task Interrupted by User]\n\n");
      stop_generation = 0;
      g_was_interrupted = 0;
      was_interrupted = true;
      rl_redisplay();
      break;
    }

    if (canary_max_tokens_ > 0 && t_count_ >= canary_max_tokens_) {
      // Canary cap: stop silently after N sampled tokens (no diag, no
      // interrupt flag, no early_exit).  The caller reads the
      // origin-match stats and rolls the probe back to the restore
      // point; the post-loop round cleanup below settles any in-flight
      // MTP round.
      break;
    }

    // Pre-turn housekeeping (turn timeout, 90%-context force-end and
    // warning): skipped for the canary probe.  A force-end or warning
    // here would leak output, and updating last_context_ would change the
    // next turn's 90% crossing detection (the probe is rolled back -- the
    // session never advanced).  The probe's headroom is bounded by the
    // caller, so the context-exhaustion backstop below is unreachable
    // too (kept guarded as defense in depth).
    if (!canary_silent_) {
      {
        auto now = chrono::high_resolution_clock::now();
        double elapsed_turn = chrono::duration<double>(now - start).count();
        if (elapsed_turn >= turn_timeout_sec_) {
          diag("System: Turn timeout reached (" + std::to_string((int)elapsed_turn) + "s/" + std::to_string((int)turn_timeout_sec_) + "s). Pausing generation.", "\033[1;33m");
          // Flush any pending think chunk before the timeout notice so
          // the browser shows the thinking content first.
          think_stream_.flush();
          stream("\n\n[Turn Timeout Reached]\n\n");
          stop_generation = 0;
          g_was_interrupted = 0;
          was_interrupted = true;
          rl_redisplay();
          break;
        }
      }

      {
        int context_90pct = (int)(cparams_.n_ctx * 0.9);
        // A crossing since the previous check: last_context_ is the
        // position at the previous check (updated on EVERY check below),
        // so it covers a crossing mid-generation or in a feed between
        // generations (this turn's prompt, a tool result).  The exact
        // crossing position is not needed -- only that it happened.  The
        // update is unconditional, so an /undo or /clear that restores
        // below the line resets last_context_ on the first check of the
        // next generation; it also runs before the force-end break, or
        // the resumed generation would see the crossing again.
        bool crossed = (last_context_ < context_90pct && n_past_ >= context_90pct);
        last_context_ = n_past_;
        if (n_past_ >= context_90pct && !context_warned_this_turn_ && !is_reincarnating_) {
          context_warned_this_turn_ = true;
          if (crossed) {
            // Crossing the line: force the turn end (like Ctrl-C) so
            // the session records a /undo checkpoint at this position
            // and auto-resumes the turn without dropping to the prompt.
            // The unprinted text is flushed by the end-of-generate()
            // flush below, and the warning prints on the resumed
            // generation's first iteration (one warning total, at this
            // same spot) -- the user sees no pause beyond that existing
            // message.
            was_interrupted = true;
            ctx_limit_interrupt = true;
            break;
          }
          // Already at/above the threshold at the previous check (e.g.,
          // the auto-resume after a 90% force-end, or a turn starting
          // at/above the line after a previous 90% turn ended): warn
          // only, as before.  The turn runs to EOG or the exhaustion
          // backstop.
          if (!unprinted_text_.empty()) {
            console(unprinted_text_.c_str());
            consoleFlush();
            stream(unprinted_text_);
            g_stdout_ended_with_newline = (unprinted_text_.back() == '\n');
            unprinted_text_ = "";
          }
          diag("Context approaching limit (" + std::to_string(n_past_) + "/" + std::to_string(cparams_.n_ctx) + "). Type '/reincarnate' to start a fresh session, or '/clear' to reset.", "\033[1;33m");
        }
      }
    }

    if (!canary_silent_ && n_past_ >= (int)cparams_.n_ctx - 10) {
      string ctx_diag;
      if (n_past_ != last_n_past_) {
        ostringstream oss;
        oss << " (n_past=" << n_past_ << ", last_n_past=" << last_n_past_ << ", n_ctx=" << cparams_.n_ctx << ")";
        ctx_diag = oss.str();
      }
      diag("Context Window Exhausted!" + ctx_diag + ". Type '/clear' to reset.", "\033[31m");
      if (!unprinted_text_.empty()) {
        console(unprinted_text_.c_str());
        consoleFlush();
        stream(unprinted_text_);
        g_stdout_ended_with_newline = (unprinted_text_.back() == '\n');
      }
      early_exit = true;
      break;
    }

    if (batch_.size() < 1) {
      diag("Error: no tokens in batch to sample from", "\033[31m");
      early_exit = true;
      break;
    }
    // MTP: during an in-progress round the batch is the verify batch and
    // this iteration samples a specific verify row (the bonus, sampled
    // after all drafts matched, sits at the last row -- same index as the
    // default).  Normal iterations sample the batch's last row as before.
    const int mtp_sample_row = spec_in_progress_ ? spec_verify_row_ : batch_.size() - 1;
    llama_token next_token = llama_sampler_sample(smpl_, ctx_, mtp_sample_row);

    // Generation timing: record start on first sampled token, end on every sample.
    // llama_sampler_sample already synchronizes the context internally via
    // llama_get_sampled_*_ith -> ctx->synchronize(), so no extra sync needed.
    if (!honest_speed) {
      if (t_count_ == 0) {
        t_gen_start = chrono::high_resolution_clock::now();
      }
      t_gen_end = chrono::high_resolution_clock::now();
    }

    // Feed the sampled token into the KV cache and the token tracker in
    // lockstep: the tracker (state_.all_context_tokens) must contain
    // exactly the tokens present in the KV cache, or save files outgrow
    // the fast restore cache (one token short per turn) and the next
    // restore is rejected.  The loop-break paths (tool call completed,
    // final EOG, degeneration recovery) call this before breaking so the
    // token that ends the turn is decoded like every other generated
    // token instead of being tracked without a decode.
    auto feed_token = [&]() -> bool {
      if (spec_no_feed_) {
        // Matched draft token: the KV cell at n_past_ holds (or, for
        // the origin, is about to be created by) the verify batch,
        // which decodes this exact token.  Advance the tracker and
        // n_past in lockstep without a decode.  The tracker/KV
        // consistency invariant holds at every turn exit: a break
        // that lands before this commit (the tripwire) leaves the
        // matched-but-uncommitted round to the post-loop cleanup,
        // which discards it -- the context stays at the committed
        // prefix either way.
        if (out_tokens_) out_tokens_->push_back(next_token);
        n_past_++;
        spec_no_feed_ = false;
        return true;
      }
      if (out_tokens_) out_tokens_->push_back(next_token);
      batch_.clear();
      batch_.add(next_token, n_past_++, 0, true);
      if (!handle_llama_decode_error(ctx_, batch_)) {
        // The rejected batch wrote no rows: the KV (and the hybrid
        // recurrent state) are unchanged, so the synced n_past_ is
        // the last committed position.  The failed token was pushed
        // to the tracker before the decode -- shrink it back so
        // tracker == KV == n_past_ holds and the session ejects to
        // the prompt in an exactly-interrupted state (a new prompt,
        // /save, or /undo all work; a later /save is exact rather
        // than one phantom token long).  Shrink only: if the sync
        // instead found the KV ahead of the tracker, the desync
        // runs the other way and /clear is the recovery.
        sync_n_past(ctx_, n_past_);
        if (out_tokens_ && (int)out_tokens_->size() > n_past_) {
          out_tokens_->resize(n_past_);
        }
        return false;
      }
      return true;
    };

    if (llama_vocab_is_eog(vocab_, next_token)) {
      // Tracked tool state from the previous iteration, computed on
      // this same generated_text_ (the EOG piece is not appended yet).
      // A raw re-search here would match prose tokens inside the
      // (closed) thinking block and mis-pair them with a real call.
      bool inside_unclosed_tool = (tool_start_ != string::npos && tool_end_ == string::npos);

      int poll_iter_used = 0;
      static constexpr int DEFAULT_EOG_RESAMPLE_MAX = 256;
      const char* eog_env = getenv("LIM_EOG_RESAMPLE_MAX");
      int max_iterations = (eog_env != nullptr && strlen(eog_env) > 0) ? atoi(eog_env) : DEFAULT_EOG_RESAMPLE_MAX;
      max_iterations = std::max(1, max_iterations);

      // EOG while the thinking block is open: the model paused
      // mid-reasoning.  Swallow it (piece appended + fed at the bottom
      // of the loop) and let it continue -- no resample, and no tool
      // repair (raw FUNC_START/FUNC_END tokens inside the block are
      // prose, never a call).  This is the loop's only EOG break,
      // though: a model stuck emitting EOGs inside the block would
      // otherwise never end the turn.  Past max_iterations consecutive
      // swallows, fall through to the normal EOG termination below.
      bool swallow = false;
      if (in_thinking_block_) {
        think_eog_count++;
        if (think_eog_count > max_iterations) {
          if (is_debug && !canary_silent_) {
            message("\033[90m[EOG inside thinking block: " + std::to_string(think_eog_count) +
                    " consecutive -- ending turn]\033[0m\n");
            cout.flush();
          }
        } else {
          swallow = true;
        }
      } else {
        think_eog_count = 0;
      }

      bool recovered = false;
      if (!swallow) {
        // Poll the row the token came from (a verify row during an
        // in-progress MTP round, otherwise the batch's last row).
        llama_token polled = llama_sampler_sample(smpl_, ctx_, mtp_sample_row);
        if (!llama_vocab_is_eog(vocab_, polled)) {
          next_token = polled;
          recovered = true;
          poll_iter_used = 1;
        }
        if (!recovered) {
          for (int poll_iter = 0; poll_iter < max_iterations; ++poll_iter) {
            if (stop_generation) break;
            llama_token polled = llama_sampler_sample(smpl_, ctx_, mtp_sample_row);
            if (!llama_vocab_is_eog(vocab_, polled)) {
              next_token = polled;
              recovered = true;
              poll_iter_used = poll_iter + 2;
              break;
            }
          }
        }
      }

      if (recovered) {
        eog_event_count++;
        total_poll_iters += poll_iter_used;
        max_poll_iters = std::max(max_poll_iters, poll_iter_used);
        string recovered_piece = common_token_to_piece(ctx_, next_token);
        if (is_debug && !canary_silent_) {
          message("\033[90m[EOG recovery: token=" + recovered_piece + " | polls=" + std::to_string(poll_iter_used) + "/" + std::to_string(max_iterations) + "]\033[0m\n");
          cout.flush();
          if (eog_event_count - last_printed_eog >= 10) {
            double avg = (double)total_poll_iters / eog_event_count;
            char avg_buf[16];
            snprintf(avg_buf, sizeof(avg_buf), "%.1f", avg);
            message("\033[90m[EOG diagnostic: " + std::to_string(eog_event_count) + " spurious EOGs recovered | "
                    "avg polls: " + string(avg_buf) + "/" + std::to_string(max_iterations) +
                    " | max: " + std::to_string(max_poll_iters) + "/" + std::to_string(max_iterations) + "]\033[0m\n");
            cout.flush();
            last_printed_eog = eog_event_count;
          }
        }
        eog_recovered_this_token_ = true;

        // Reset sampler state after EOG recovery. Each call to
        // llama_sampler_sample during polling accepted the rejected
        // EOG token into the penalties ring buffer, polluting the
        // history with tokens that were never actually generated.
        // A full chain reset clears this phantom history so the
        // penalties sampler reflects only real context.
        llama_sampler_reset(smpl_);
      }

      if (!recovered && !swallow) {
        if (inside_unclosed_tool) {
          if (is_debug && !canary_silent_) {
            message("\033[31m[System: Premature End-Of-Turn detected after polling timeout. Auto-recovering tags...]\033[0m\n");
            cout.flush();
          }
          // End the call at the model's first native closer before appending
          // the forced one: the forgotten parameter close left the scan inside
          // the parameter region, so those fallback closers would otherwise be
          // executed as part of the call's last value.
          truncate_at_native_closer(generated_text_, tool_start_);
          // No leading newline: it is lim's own byte, and it would ride into
          // the call's last value as content.  tool_end_ is the closer's own
          // start, so it is taken before the append -- measuring afterwards
          // would count the trailing newline and land one byte inside the tag.
          tool_end_ = generated_text_.length();
          generated_text_ += string(FUNC_END) + "\n";
          trigger_tool_execution_ = true;
        }

        // Note: bare PARAM_START/FUNC_END in prose is not degeneration -- the
        // model may be discussing tool calls.  The inside_unclosed_tool repair
        // above handles genuine unclosed tool calls.  The tool executor
        // validates structure on its own for anything that does look like a call.

        // The EOG token is fed (decoded + tracked, or no-feed when it
        // matched a verify-row draft below) but its piece is never
        // appended to generated_text_ (this break precedes the
        // detokenize block): flag it so canonical-text maintainers
        // can mirror it.
        ended_on_eog = true;

        // MTP: this break skips the comparison block below, so mirror
        // its bookkeeping here.  If the EOG matched a verify-row
        // draft, its KV cell already holds the token -- feed without
        // re-decoding (which would advance the hybrid recurrent state
        // an extra step); the post-loop cleanup rolls back / closes
        // the round based on spec_committed_verify_.  If it did NOT
        // match, the uncommitted draft cells decoded with the verify
        // batch still occupy the positions this feed would write
        // (n_past_ .. verify tail): the position check would reject
        // the batch (KV tail ahead of the batch start), and the
        // feed-failure sync_n_past would then advance n_past_ PAST
        // the stale cells -- leaving the tracker 2-3 tokens behind
        // the KV, the turn's EOG missing from the context, and the
        // draft tokens occupying its place.  Roll the cells back
        // first, exactly like the comparison block's mismatch path.
        if (spec_in_progress_ && spec_verify_row_ < spec_verify_rows_) {
          if (next_token == spec_draft_[spec_verify_row_]) {
            spec_no_feed_ = true;
            spec_committed_verify_ = spec_verify_row_ + 1;
            if (g_mtp) g_mtp->on_verify_match();
          } else {
            const int keep_pos = n_past_;
            bool ok = llama_memory_seq_rm(llama_get_memory(ctx_), 0, keep_pos, -1);
            if (!ok) {
              diag("MTP: EOG-break rollback failed; regenerating KV cache", "\033[31m");
              ok = spec_rollback_redecode();
            }
            if (g_mtp) {
              g_mtp->on_verify_mismatch(spec_verify_row_);
              g_mtp->note_round(1 + spec_committed_verify_ + 1);
            }
            spec_in_progress_ = false;
            // The EOG ends the turn, so the target's own token takes a plain
            // 1-row feed rather than being held for a next round.
            spec_no_feed_ = false;
            spec_verify_row_ = 0;
            spec_draft_.clear();
            if (!ok) {
              early_exit = true;
              break;
            }
          }
        } else if (spec_bonus_pending_) {
          // The EOG is the round's bonus token: all drafts were
          // committed, so close the round here (count it once,
          // bonus included) and clear the flag -- otherwise the
          // post-loop cleanup would count the round again from the
          // stale spec_committed_verify_, without crediting the EOG.
          spec_bonus_pending_ = false;
          if (g_mtp) {
            g_mtp->on_bonus();
            g_mtp->note_round(1 + spec_verify_rows_ + 1);
          }
        }

        if (!feed_token()) early_exit = true;
        break;
      }
    }

    // --- MTP speculative comparison ---
    // Placed after EOG recovery so the comparison uses the token that is
    // actually committed; EOG recovery's sampler-reset side effect then
    // applies to later verify rows exactly as it does in the
    // non-speculative path.  The sampled token at each verify row is
    // always the target's own fresh sample from the full sampler chain,
    // so the committed sequence is distribution-exact regardless of the
    // sampling configuration.
    if (spec_bonus_pending_) {
      // Bonus token (all drafts matched): no comparison.  Its KV cell does not
      // exist yet either, so it is held and becomes row 0 of the next round's
      // batch.  The round's count is deferred to the round start (which is
      // where the next round is armed) so a break before it still counts the
      // round without crediting an un-sampled bonus.
      spec_bonus_pending_ = false;
      spec_round_complete_pending_ = true;
      spec_no_feed_ = true;
      if (g_mtp) g_mtp->on_bonus();
    } else if (spec_in_progress_ && spec_verify_row_ < spec_verify_rows_) {
      // Row i of the batch [t, d1..dk] holds the token at position p+i, so its
      // logits sample p+i+1 -- draft i+1.  Row 0 is the held token's own row,
      // which is what verifies d1: there is no separate origin comparison, and
      // d1's cell is created by this same batch.
      const bool origin_row = spec_origin_pending_;
      spec_origin_pending_ = false;
      const bool matched = (next_token == spec_draft_[spec_verify_row_]);

      if (canary_max_tokens_ > 0) {
        // Canary round accounting: round 1 is the mirror heal point
        // (on_mirror_loaded() does not reconstruct the hidden-state
        // bookkeeping, so the first new mirror row -- and the draft
        // from it -- is unreliable); judge rounds 2..N only.  EOG-
        // recovered tokens are excluded too: spurious-EOG models make
        // the recovery re-sample the same row until non-EOG
        // (rejection sampling from the EOG-conditional distribution),
        // and the draft's top-10 argmax systematically disagrees with
        // those forced samples even in a healthy context -- they
        // measure EOG-conditional entropy, not the restore's health.
        if (++canary_round_ >= 2 && !eog_recovered_this_token_) {
          canary_origin_total_++;
          if (matched) canary_origin_match_++;
        }
      }

      if (matched) {
        // Matched: the KV cell at this position already holds the
        // identical token (decoded with the verify batch) -- commit
        // it without a decode.
        spec_no_feed_ = true;
        spec_committed_verify_++;
        spec_verify_row_++;
        if (g_mtp) {
          if (origin_row) g_mtp->on_origin_match();
          else            g_mtp->on_verify_match();
        }
        if (spec_verify_row_ >= spec_verify_rows_) {
          // All drafts matched: the next sample (the last verify row)
          // is a free bonus token.
          spec_in_progress_ = false;
          spec_bonus_pending_ = true;
        }
      } else {
        // Mismatch: roll back the uncommitted draft cells.  The
        // n_rs_seq snapshot window covers the hybrid recurrent
        // state; the attention KV truncates in the same call.
        const int keep_pos = n_past_;
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, keep_pos, -1)) {
          // Fallback (should be unreachable): regenerate the KV
          // from the committed prefix, as the /undo fallback does.
          diag("MTP: draft rollback failed; regenerating KV cache", "\033[31m");
          if (!spec_rollback_redecode()) {
            early_exit = true;
            break;
          }
        }
        if (g_mtp) {
          if (origin_row) g_mtp->on_origin_mismatch();
          g_mtp->on_verify_mismatch(spec_verify_row_);
          // The held token is credited by the next round that decodes it, so
          // no trailing +1 for it here.
          g_mtp->note_round(1 + spec_committed_verify_);
        }
        spec_in_progress_ = false;
        // next_token is the target's own token: held (spec_no_feed_) for the
        // round armed just below, or fed normally when MTP cannot draft.
        spec_no_feed_ = true;
        spec_verify_row_ = 0;
        spec_draft_.clear();
      }
    }

    // Detokenize directly into a pre-allocated buffer to avoid per-token allocation.
    static constexpr int TOKEN_BUF_SIZE = 128;
    char token_buf[TOKEN_BUF_SIZE];
    const int n_chars = llama_token_to_piece(vocab_, next_token, token_buf, TOKEN_BUF_SIZE, 0, true);
    int n_appended = 0;  // this token's piece length (0: nothing appended)
    if (n_chars < 0) {
      // Buffer too small: fall back to heap allocation.
      // n_chars is negative and indicates the required size.
      int needed = -n_chars;
      string token_heap(needed + 1, '\0');
      const int n2 = llama_token_to_piece(vocab_, next_token, &token_heap[0], needed + 1, 0, true);
      GGML_ASSERT(n2 > 0 && "heap-allocated buffer still too small for token piece");
      generated_text_.append(token_heap.data(), n2);
      n_appended = n2;

      if (is_debug && !canary_silent_ && token_log.is_open()) {
        token_log << t_count_ << " " << next_token << " \"" << escape_token_piece(token_heap.substr(0, n2)) << "\"\n";
        token_log.flush();
      }
    } else if (n_chars > 0) {
      string_view token_sv(token_buf, n_chars);
      generated_text_.append(token_sv.data(), token_sv.size());
      n_appended = n_chars;

      if (is_debug && !canary_silent_ && token_log.is_open()) {
        string token_str(token_sv);
        token_log << t_count_ << " " << next_token << " \"" << escape_token_piece(token_str) << "\"\n";
        token_log.flush();
      }
    }
    // n_chars == 0 means unknown/out-of-range token; skip silently.

    // Think-tag detection: drives output rendering, and excludes the
    // thinking-block region from tool-call detection below.  Raw tool
    // tokens inside thinking are prose (the model may discuss the tool
    // schema while reasoning); real tool calls are sequential with
    // thinking, never nested, so a token inside the block can never be
    // a call.
    if (!g_model_tokens.think_start.empty() && !g_model_tokens.think_end.empty()) {
      if (think_start_ == string::npos) {
        think_start_ = generated_text_.find(g_model_tokens.think_start);
        if (think_start_ != string::npos) {
          // A new block starts with an empty think buffer; flush
          // defensively (normally already empty after the block-end
          // edge flush above).
          think_stream_.flush();
          // Depth 1 = the outer opening tag; scanning resumes just past it.
          think_depth_ = 1;
          think_scan_pos_ = think_start_ + g_model_tokens.think_start.length();
        }
      } else if (think_end_ != string::npos) {
        // A block closed earlier this generation: look for the NEXT
        // opening tag, scanning forward from just past the closed block
        // (the cursor keeps this O(total) like the first-block search).
        // Without this the stale first pair keeps in_thinking_block_
        // false forever and every later think block leaks into the
        // answer stream -- displayed as text, and spoken with /audio on.
        size_t p = generated_text_.find(g_model_tokens.think_start,
                                        think_reopen_from_);
        if (p != string::npos) {
          think_stream_.flush();
          think_start_ = p;
          think_end_ = string::npos;
          think_depth_ = 1;
          think_scan_pos_ = p + g_model_tokens.think_start.length();
        } else {
          // No new opener yet: advance the cursor to the tail window
          // (a partial opener split across a token boundary completes
          // within 2x the marker length of the tail), so each
          // iteration re-scans only a constant window.
          size_t window = 2 * g_model_tokens.think_start.length();
          if (generated_text_.length() > window)
            think_reopen_from_ = std::max(think_reopen_from_,
                                          generated_text_.length() - window);
        }
      }
      if (think_start_ != string::npos && think_end_ == string::npos) {
        // Depth-match the closing tag that pairs with the OUTER opening tag:
        // a spurious inner </think> can't terminate the block early (which
        // would leak the rest of the reasoning into the visible response and
        // prematurely collapse the browser's thinking box).  A spurious
        // inner OPEN tag is not tolerated on the normal path -- it trips the
        // thinking-simulation wire below; only the canary probe (where the
        // wire is suppressed) still depth-counts open tags as before.
        // Incremental scan: each character is examined at most once -> O(N).
        size_t scan = think_scan_pos_;
        if (scan > generated_text_.length()) scan = generated_text_.length();
        while (true) {
          size_t p_open  = generated_text_.find(g_model_tokens.think_start, scan);
          size_t p_close = generated_text_.find(g_model_tokens.think_end,   scan);
          if (p_open == string::npos && p_close == string::npos) break;
          bool is_open = (p_open != string::npos && (p_close == string::npos || p_open < p_close));
          size_t p = is_open ? p_open : p_close;
          if (is_open && !canary_silent_) {
            // Thinking-simulation tripwire: a nested OPEN think tag inside
            // the still-open block.  A raw think opener is a structural
            // marker the model emits to open its thinking block, not as
            // content, so a second raw opener while the block is still
            // open is the signature of a model that has started simulating
            // the conversation -- tool calls and fabricated results as
            // literal text inside the thinking block.
            // Abort here (at most a few tokens into the simulation); the
            // session feeds a fresh "continue" user turn to recover (a
            // mid-think resume in place re-trips).  The aborted tokens stay
            // in the context: the model already conditioned on them, and the
            // tracker/KV/mirror remain in lockstep (no rollback).
            thinking_sim_abort = true;
            break;
          }
          think_depth_ += is_open ? 1 : -1;
          if (!is_open && think_depth_ <= 0) {
            think_end_ = p;   // outer closing tag found
            // A later think block may open: its opener search resumes
            // just past this closing tag.
            think_reopen_from_ = p + g_model_tokens.think_end.length();
            break;
          }
          scan = p + 1;
        }
        // Resume next token from the further of: where this scan stopped
        // (so already-counted tags are never re-counted) and the tail window
        // (so a partial tag split across a token boundary is still found).
        size_t max_tag_len = std::max(g_model_tokens.think_start.length(), g_model_tokens.think_end.length());
        size_t tail = generated_text_.length() > (max_tag_len - 1) ? generated_text_.length() - (max_tag_len - 1) : 0;
        think_scan_pos_ = std::max(scan, tail);
      }
    }
    in_thinking_block_ = (think_start_ != string::npos && think_end_ == string::npos);
    if (prev_in_thinking_block && !in_thinking_block_) {
      // Left the thinking block (think end, spurious-EOG recovery, or
      // anything else that closed it): flush the buffered think text
      // before this iteration's text/tool output can reach the browser.
      think_stream_.flush();
    }
    prev_in_thinking_block = in_thinking_block_;

    if (thinking_sim_abort) {
      // The break below skips the feed: every piece appended before this
      // (tripwire-completing) token was fed at the end of its own iteration,
      // so this token's piece is the only unfed tail of `text`.  Record it
      // for the canonical-text mirror (benchmark modes 1/2), which must end
      // at the fed prefix.
      unfed_tail_len = n_appended;
      // A user interrupt that raced the tripwire (SIGINT landed after this
      // iteration's top-of-loop check) is honored as the interrupt, not the
      // tripwire: the top-of-loop check would have fired on the next
      // iteration, so treat this token as the interrupt point.  Without
      // this, generate_response() clears stop_generation on return and the
      // session's recovery loop would feed "continue" and auto-continue
      // against the user's Ctrl+C.  g_was_interrupted is consumed here.
      if (stop_generation) {
        // Reset terminal color state (moved out of the SIGINT handler:
        // iostream is not async-signal-safe).  Safety net against a stray
        // color before the interrupt notice below.
        console("\033[0m");
        consoleFlush();
        diag("Task Interrupted by User", "\033[31m");
        // Flush any pending think chunk before the interrupt notice so
        // the browser shows the thinking content first.
        think_stream_.flush();
        stream("\n\n[Task Interrupted by User]\n\n");
        stop_generation = 0;
        g_was_interrupted = 0;
        was_interrupted = true;
        thinking_sim_abort = false;
        rl_redisplay();
        break;
      }
      // Skip tool detection, output rendering, and the feed: the current
      // (tripwire-completing) token is NOT fed, so the KV/tracker end at the
      // committed prefix and the nested tag lives only in the result string
      // (when the tag split across tokens, the KV may hold the fed partial
      // fragment -- the same bounded divergence as the swallowed-EOG path).
      // The post-loop MTP cleanup settles any in-flight round, and the
      // result flag hands off to the session's recovery flow.
      break;
    }

    if (tool_start_ == string::npos) {
      size_t search_from = func_search_pos_;
      while (true) {
        size_t found = generated_text_.find(FUNC_START, search_from);
        if (found == string::npos) break;
        // Raw tool tokens inside the thinking block are prose, never
        // a call (calls are sequential with thinking, never nested):
        // skip past them so they can't start a phantom call.  When
        // think_start_ is npos the condition is false for every
        // found position, so non-thinking turns scan exactly as
        // before.
        if (found >= think_start_ &&
            (think_end_ == string::npos ||
             found < think_end_ + g_model_tokens.think_end.length())) {
          search_from = found + string(FUNC_START).length();
          continue;
        }
        tool_start_ = found;
        // Start the incremental tool-end scan at the call's own FUNC_START
        // (same from_pos the reference re-scan used: tool_start_).
        tool_end_scan_.begin(tool_start_);
        // FUNC_START just became fully present: schedule the hook for
        // after this token is fed (see end of iteration).
        tool_start_hook_pending = true;
        break;
      }
      if (tool_start_ == string::npos) {
        func_search_pos_ = generated_text_.length() > FUNC_SEARCH_TAIL ? generated_text_.length() - FUNC_SEARCH_TAIL : 0;
      }
    }
    if (tool_start_ != string::npos && tool_end_ == string::npos) {
      // Incremental tool-end scan: processes only the tail appended since
      // the previous token (O(tail) per call instead of O(text)), and is
      // byte-identical at every prefix to the full re-scan
      // find_tool_end_robust (differentially tested in test_tool_end.cc).
      tool_end_scan_.scan(generated_text_);
      in_parameter_ = tool_end_scan_.in_parameter();
      if (tool_end_scan_.tool_end() != string::npos) {
        tool_end_ = tool_end_scan_.tool_end();
        size_t search_from = was_mid_tool_call_ ? 0 : tool_start_;
        size_t exact_pos = generated_text_.find(FUNC_END, search_from);
        if (exact_pos == string::npos) {
          repair_malformed_tool_end(generated_text_, tool_end_);
          tool_end_ = generated_text_.find(FUNC_END, search_from);
        }
      }
    }

    in_tool_call_stream_ = (tool_start_ != string::npos && tool_end_ == string::npos);

    if (tool_end_ != string::npos) {
      // Truncate generated_text_ to the end of the tool call, discarding
      // any trailing garbage (e.g., ^L spam from spurious EOG recovery).
      size_t tool_call_end = tool_end_ + strlen(FUNC_END);
      generated_text_.resize(tool_call_end);
      trigger_tool_execution_ = true;
      if (!feed_token()) early_exit = true;
      break;
    }

    // Silent-loop detection: if we're inside what looks like a tool call
    // (FUNC_START found) but no complete tool call has been found yet,
    // and we're NOT inside a parameter, the model may be generating garbage.
    // Outside parameters, tool call tags are just a few tokens.  If the
    // threshold passes without PARAM_START (or its bare-tag alias) or
    // FUNC_END, something is broken.
    if (tool_call_outside_param_count_ >= outside_param_limit) {
      // Reported when generation ends rather than here: whether this call can
      // be completed is decided after it ends (see the salvage below).
      stuck_report = tool_call_outside_param_count_;
      // Preserved here rather than by the main loop's assistant logging, which
      // runs after the correction cycle has replaced this generation.  The
      // salvage truncates whatever followed the last parameter out of the
      // result text, so this is also where that tail survives.
      log_stuck_call(generated_text_, tool_call_outside_param_count_);
      stop_generation = 1;
      stuck_in_tool_call = true;
      if (!feed_token()) early_exit = true;
      break;
    }

    // --- OUTPUT RENDERING ---
    // Canary probe: suppress all output (no stdout, no browser pipe, no
    // unprinted_text_ growth).  This branch just advances print_pos_ so
    // the trailing else's flush stays a no-op, and discards any pending
    // think chunk (the probe never appends, so normally empty).
    if (canary_silent_) {
      think_stream_.discard();
      print_pos_ = generated_text_.length();
    } else if (!in_tool_call_stream_ && !in_thinking_block_) {
      size_t safe_len = generated_text_.length();
      string fstart(FUNC_START);
      string tstart(g_model_tokens.think_start);

      if (think_start_ != string::npos && think_end_ != string::npos) {
        size_t think_block_end = think_end_ + g_model_tokens.think_end.length();
        bool was_empty = think_buffering_;
        // If we had content (was_empty == false), output the closing tag to stdout.
        if (!was_empty && should_output_to_stdout()) {
          console(g_model_tokens.think_end.c_str());
          console("\n");
          consoleFlush();
          g_stdout_ended_with_newline = true;
        }
        think_buffering_ = true;
        if (print_pos_ < think_block_end) {
          print_pos_ = think_block_end;
        }
        // Only skip newlines right after advancing past the think block end,
        // not on every subsequent token.
        if (was_empty && print_pos_ == think_block_end) {
          while (print_pos_ < generated_text_.length() && generated_text_[print_pos_] == '\n') {
            print_pos_++;
          }
        }
      }

      // Only check the last N characters for tag prefixes via a small window.
      // Avoids touching the potentially-megabyte generated_text_ on every token.
      // FUNC_START_ALT holds a leaked opener while its call forms; the longest
      // partial is the one withheld, since the first would release it.
      {
        const string_view tags[] = {fstart, tstart, FUNC_START_ALT};
        size_t max_tag_len = 0;
        for (const string_view& t : tags) max_tag_len = max(max_tag_len, t.length());
        size_t partial = 0;
        const size_t limit = min(max_tag_len, generated_text_.length());
        for (size_t len = 1; len <= limit; ++len) {
          const string_view tail(generated_text_.data() + generated_text_.length() - len, len);
          for (const string_view& t : tags) {
            if (tail.compare(0, len, t.data(), len) == 0) {
              partial = len;
              break;
            }
          }
        }
        if (partial) safe_len = min(safe_len, generated_text_.length() - partial);
      }

      if (safe_len > print_pos_) {
        // unprinted_text_ is a display buffer, so strip terminal control
        // characters once here (issue 9): it covers every stdout flush of it
        // below (and the browser path, which is unaffected by the removal).
        unprinted_text_ += terminal_safe(string(generated_text_.data() + print_pos_, safe_len - print_pos_));
        print_pos_ = safe_len;
      }

      // Flush on a line end, or as soon as the buffer holds a sentence
      // boundary (".!?" + whitespace): the server's TTS pipeline releases
      // text per sentence, and without this a turn fills the pipe buffer
      // and arrives as one block at the final newline.  Nothing is delayed
      // by more than one sentence (the tail flushes at the next boundary
      // or the turn end).
      if (!unprinted_text_.empty()) {
        const char back = unprinted_text_.back();
        if (back == '\n' ||
            (isspace((unsigned char)back) && unprinted_text_.length() >= 2 &&
             string(".!?").find(unprinted_text_[unprinted_text_.length() - 2]) != string::npos)) {
          console(unprinted_text_.c_str());
          consoleFlush();
          stream(unprinted_text_);
          g_stdout_ended_with_newline = (back == '\n');
          unprinted_text_ = "";
        }
      }
    } else if (in_thinking_block_) {
      size_t safe_len = generated_text_.length();
      string tend(g_model_tokens.think_end);

      // Exclude both opening and closing think tags from streamed output
      // so they never leak into the browser.  Full-match check first,
      // then fall back to prefix matching for partial tags split across
      // token boundaries (e.g., after spurious EOG recovery).
      if (!tend.empty()) {
        size_t last_occurrence = generated_text_.rfind(tend);
        if (last_occurrence != string::npos &&
            last_occurrence + tend.length() == generated_text_.length()) {
          safe_len = last_occurrence;
        } else {
          for (size_t len = 1; len <= tend.length() && len <= generated_text_.length(); ++len) {
            if (generated_text_.compare(generated_text_.length() - len, len, tend, 0, len) == 0) {
              safe_len = generated_text_.length() - len;
              break;
            }
          }
        }
      }

      // Also suppress partial opening think tags at the tail.
      {
        string tstart(g_model_tokens.think_start);
        if (!tstart.empty()) {
          for (size_t len = 1; len <= tstart.length() && len <= generated_text_.length(); ++len) {
            if (generated_text_.compare(generated_text_.length() - len, len, tstart, 0, len) == 0) {
              if (safe_len > generated_text_.length() - len) {
                safe_len = generated_text_.length() - len;
              }
              break;
            }
          }
        }
      }

      if (safe_len > print_pos_) {
        // Strip terminal control characters before display (issue 9).
        string think_output = terminal_safe(generated_text_.substr(print_pos_, safe_len - print_pos_));
        if (think_buffering_) {
          _strip_think_and_tool_tags(think_output);
          bool found_content = false;
          size_t content_start = 0;
          for (size_t i = 0; i < think_output.size(); ++i) {
            if (!isspace(think_output[i])) {
              found_content = true;
              content_start = i;
              break;
            }
          }
          if (found_content) {
            think_output = think_output.substr(content_start);
            // Output the opening think tag to stdout when content begins.
            if (should_output_to_stdout()) {
              console(g_model_tokens.think_start.c_str());
              console("\n");
              consoleFlush();
              g_stdout_ended_with_newline = true;
            }
            console_think(think_output.c_str());
            consoleThinkFlush();
            // Buffered (line/1 KB chunks); the stdout path above is
            // unchanged and stays per-token.
            think_stream_.append(think_output);
            if (!think_output.empty()) g_stdout_ended_with_newline = (think_output.back() == '\n');
            think_buffering_ = false;
          }
        } else {
          _strip_think_and_tool_tags(think_output);
          if (!think_output.empty()) {
            console_think(think_output.c_str());
            consoleThinkFlush();
            // Buffered (line/1 KB chunks); the stdout path above is
            // unchanged and stays per-token.
            think_stream_.append(think_output);
            g_stdout_ended_with_newline = (think_output.back() == '\n');
          }
        }
        print_pos_ = safe_len;
      }
    } else {
      // Entered the tool region: the think buffer should already be
      // empty (flushed at the think-end edge); flush defensively so a
      // stale chunk can never interleave after tool output.
      think_stream_.flush();
      if (!unprinted_text_.empty()) {
        console(unprinted_text_.c_str());
        consoleFlush();
        stream(unprinted_text_);
        g_stdout_ended_with_newline = (unprinted_text_.back() == '\n');
        unprinted_text_ = "";
      }
      print_pos_ = generated_text_.length();
    }

    t_count_++;

    // Track tokens outside parameters while inside a tool call stream.
    // Skip the region between FUNC_START and the first PARAM_START -- that's
    // just the function name and any preamble, always legitimate.
    // Ignore form whitespace (newlines, spaces) -- those are formatting, not garbage.
    if (in_tool_call_stream_) {
      if (in_parameter_) tool_call_seen_parameter_ = true;
      if (tool_call_seen_parameter_ && !in_parameter_) {
        // Check if the token just appended is purely form whitespace.
        int piece_len = (n_chars > 0) ? n_chars : std::max(0, -n_chars - 1);
        bool is_form_ws = true;
        for (int i = 0; i < piece_len && is_form_ws; i++) {
          if (!isspace((unsigned char)generated_text_[generated_text_.size() - piece_len + i])) {
            is_form_ws = false;
          }
        }
        if (!is_form_ws && !eog_recovered_this_token_) tool_call_outside_param_count_++;            }
    }

    {
      // Speed/context diagnostic for the browser status bar.
      // Update every N tokens so progress stays visible at any generation rate.
      // For stdout output (LIM_OUTPUT=1 or 3), skip mid-generation diagnostics;
      // they are printed once at turn end in session.cc before the >>> prompt.
      // Canary probe: never update the status bar (the probe is silent).
      if (!canary_silent_ && t_count_ > 5 && t_count_ % speed_update_interval == 0) {
        auto now = chrono::high_resolution_clock::now();
        double total_elapsed = chrono::duration<double>(now - start).count() + feed_time_;
        if (total_elapsed > 0) {
          // Denominator shared with diag_speed: the sample+sync
          // window (first to last token) in benchmark mode, else
          // the full wall clock.
          double window = (t_count_ >= 1)
            ? chrono::duration<double>(now - t_gen_start).count() : 0.0;
          double denom = speed_denominator(total_elapsed, window);
          if (denom > 0) {
            // Browser status bar only: the TPS log line is written
            // once per turn in diag_speed() at turn end.
            if (should_output_to_browser()) {
              stream_speed(format_speed_ctx(round_int(t_count_ / denom), n_past_, (int)cparams_.n_ctx));
            }
          }
        }
      }
    }

    // Reset EOG-recovery flag for the next iteration.
    eog_recovered_this_token_ = false;

    // --- MTP: close a finished round, then arm the next ---
    if (spec_round_complete_pending_) {
      // The bonus was sampled: the round committed its held token plus every
      // matched draft.  The bonus itself is held too, and the next round
      // counts it as its own row 0.
      if (g_mtp) g_mtp->note_round(1 + spec_verify_rows_);
      spec_round_complete_pending_ = false;
    }
    if (!spec_in_progress_ && !spec_verify_pending_ && !spec_bonus_pending_ &&
        !spec_origin_pending_) {
      // No round is active.  The token is either held (a mismatched target or
      // the bonus: committed, emitted, no KV cell yet) or freshly sampled.
      // Mirror it (its state is the row that sampled it), draft from that row,
      // and commit it without a decode: the round's batch decodes it as row 0,
      // which also verifies d1.  Every main decode is then the same (k+1)-row
      // shape -- the 1-row/4-row alternation would otherwise rebuild the ggml
      // graph and its CUDA graph on every single decode.
      spec_draft_.clear();
      if (g_mtp && g_mtp->can_draft()) {
        g_mtp->mirror_pending(next_token, n_past_, mtp_sample_row);
        spec_draft_ = g_mtp->draft();
      }
      if (spec_draft_.empty()) {
        // MTP cannot draft (disabled, invalidated, or the draft failed): the
        // token takes the plain 1-row feed instead of being held.
        spec_no_feed_ = false;
      } else {
        spec_origin_pending_   = true;
        spec_in_progress_      = true;
        spec_verify_row_       = 0;
        spec_verify_rows_      = (int)spec_draft_.size();
        spec_committed_verify_ = 0;
        spec_no_feed_          = true;
        spec_verify_pending_   = true;
      }
    }

    if (!feed_token()) {
      early_exit = true;
      break;
    }

    // --- MTP: decode the armed round's batch ---
    if (spec_verify_pending_) {
      // The round's held token was just committed no-feed: its KV cell does
      // not exist yet.  Decode [t, d1..dk] in one pass -- every position is
      // new, so the recurrent state advances through them exactly once, and
      // each row's logits verify the draft at the next position (row 0
      // verifies d1, ..., row k-1 verifies dk; row k yields the bonus), exactly
      // like common_sampler_sample_and_accept_n.  One forward evaluates every
      // draft at once: the speculative speedup.
      spec_verify_pending_ = false;
      batch_.clear();
      const int k = (int)spec_draft_.size();
      batch_.add(next_token, n_past_ - 1, 0, true);
      for (int i = 0; i < k; i++) {
        batch_.add(spec_draft_[i], n_past_ + i, 0, true);
      }
      if (!handle_llama_decode_error(ctx_, batch_)) {
        // Decode failed (KV exhausted or aborted): the verify cells
        // may be partially written.  Drop the uncommitted draft
        // cells (keep the held token's if it made it in), then either
        // keep it committed -- truncating the batch to its row so a
        // later /continue samples valid logits -- or, if no verify
        // cell survived, drop it from the tracker (it has no KV cell)
        // and empty the batch so /continue cannot sample stale logits.
        // MTP may have been invalidated by the hook along the way.
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, n_past_, -1)) {
          // The rollback itself failed (hybrid model: the
          // recurrent state can't be restored to n_past_ -- the
          // per-token snapshot window doesn't cover it).  The
          // verify cells beyond n_past_ would then stay in the KV
          // with a stale recurrent state: generation would
          // continue from inconsistent hybrid state.  Rebuild the
          // committed prefix from scratch (clear + re-decode; the
          // mirror rebuilds via the hook) and end the turn, like
          // the mismatch-path fallback.  The held token was already
          // emitted, so it is committed in the re-decoded prefix.
          diag("MTP: verify-abort rollback failed; regenerating KV cache", "\033[31m");
          if (spec_rollback_redecode()) {
            batch_.clear();
          }
          if (g_mtp) g_mtp->note_round(1);
          spec_in_progress_ = false;
          spec_bonus_pending_ = false;
          spec_round_complete_pending_ = false;
          spec_draft_.clear();
          early_exit = true;
          break;
        }
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_), 0) >= n_past_ - 1) {
          batch_.tokens.resize(1);
          if (g_mtp) g_mtp->note_round(1);
        } else {
          if (out_tokens_) out_tokens_->pop_back();
          n_past_--;
          batch_.clear();
          if (g_mtp) g_mtp->note_round(0);
        }
        spec_in_progress_ = false;
        spec_bonus_pending_ = false;
        spec_round_complete_pending_ = false;
        spec_draft_.clear();
        early_exit = true;
        break;
      }
      // Verify-row sampling starts next iteration (spec_verify_row_ = 0,
      // spec_in_progress_ already true).
    }

    // Fire the FUNC_START hook after the feed+decode: n_past is exactly
    // right after FUNC_START and the recurrent (R/S) state is up to date,
    // so a checkpoint saved by the hook matches this position.
    if (tool_start_hook_pending) {
      tool_start_hook_pending = false;
      // Fire the hook unconditionally so tool_correction_n_past always
      // tracks the latest FUNC_START position.  The lockstep flag tells
      // the hook whether the R/S state matches n_past_ (safe to save) or
      // is ahead (uncommitted verify cells -- skip the checkpoint save;
      // the correction path will eject instead of rolling back to a stale
      // position).
      if (on_tool_start_) {
        bool lockstep = !(spec_in_progress_ && spec_committed_verify_ < spec_verify_rows_);
        on_tool_start_(lockstep);
      }
    }
  } // END INNER TOKEN LOOP

    // --- MTP: post-loop round abort cleanup ---
    // The loop only exits via break.  If a spec round was left active (tool
    // call completed mid-round, EOG end-of-turn, interrupt, timeout, context
    // exhaustion), roll back any uncommitted draft cells and close the round
    // so the KV/tracker state is exactly the committed prefix.
  // spec_verify_pending_ needs no case here: it is armed and consumed within
  // one iteration (the round start feeds, then the batch decodes), and its
  // feed is a no-decode commit that cannot fail, so no break can land while
  // it is set.
  if (spec_in_progress_ || spec_bonus_pending_ ||
      spec_round_complete_pending_ || spec_origin_pending_) {
    // Stale verify cells exist only when the verify batch was decoded
    // but not all of its rows were committed (n_past_ is behind the
    // verify batch tail).  An empty range (nothing decoded, or all
    // committed) is a no-op.
    if (spec_in_progress_ && spec_committed_verify_ < spec_verify_rows_) {
      if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, n_past_, -1)) {
        diag("MTP: abort rollback failed; regenerating KV cache", "\033[31m");
        if (!spec_rollback_redecode()) {
          early_exit = true;
        }
      } else {
        // The verify batch's rows past the last committed one no
        // longer exist: truncate the batch so a later /continue
        // samples the last valid row (its logits predict n_past_),
        // not a rolled-back row's stale logits.
        batch_.tokens.resize(spec_committed_verify_ + 1);
      }
    }
    if (g_mtp) {
      if (spec_origin_pending_) {
        // The break landed before the origin comparison ran: count
        // the origin as not matched so the origin_ok denominator
        // always equals the round count.
        g_mtp->on_origin_mismatch();
      }
      if (spec_round_complete_pending_) {
        // The bonus was sampled but the round never closed: same count the
        // round start would have given it.
        g_mtp->note_round(1 + spec_verify_rows_);
      } else {
        // The round's held token plus every draft row that matched.  (A
        // top-of-loop exit before the first verify sample overcounts by one
        // -- rare, and the harmless direction.)
        g_mtp->note_round(1 + spec_committed_verify_);
      }
      g_mtp->on_abort(spec_committed_verify_, spec_verify_rows_);
    }
    spec_verify_pending_ = spec_in_progress_ = spec_bonus_pending_ = false;
    spec_round_complete_pending_ = false;
    spec_no_feed_ = false;
    spec_origin_pending_ = false;
    spec_verify_row_ = 0;
    spec_committed_verify_ = 0;
    spec_draft_.clear();
  }

  // Compute wall-clock generation time (first sample -> last sample).
  if (!honest_speed && t_count_ > 0) {
    gen_wall_time = chrono::duration<double>(t_gen_end - t_gen_start).count();
  }

  // Flush the pending think chunk before the unprinted text: a
  // non-empty think buffer means the block was still open at turn end
  // (tripwire, in-block EOG cap, 90% force-end, exhaustion), and the
  // old per-token streaming reached the browser before the text flushed
  // here.  Canary probe: the buffer is never appended to, so skip the
  // flush entirely (all browser output is suppressed).
  if (!canary_silent_) think_stream_.flush();

  // Flush remaining unprinted text
  if (!unprinted_text_.empty()) {
    if (unprinted_text_.back() != '\n') {
      console((unprinted_text_ + "\n").c_str());
      consoleFlush();
      stream(unprinted_text_ + "\n");
      g_stdout_ended_with_newline = true;
    } else {
      console(unprinted_text_.c_str());
      consoleFlush();
      stream(unprinted_text_);
      g_stdout_ended_with_newline = true;
    }
    unprinted_text_ = "";
  }

  // A call does not need its closer to be complete.  When generation ends with a
  // call region still open -- the model reached EOG, or the outside-parameter
  // guard tripped, after closing every parameter -- execute what it wrote instead
  // of discarding a valid call for want of a cosmetic token.  The closer is
  // inserted at the end of the last closed parameter so everything downstream sees
  // the shape it already handles.  An interrupt or a failed feed leaves the context
  // mid-flight, so those keep the old behavior.
  if (tool_start_ != string::npos && tool_end_ == string::npos && !was_interrupted && !early_exit) {
    const size_t pe_len = strlen(PARAM_END);
    const size_t last_close = generated_text_.rfind(PARAM_END);
    // Exactly one call region: a second opener means the text spans more than the
    // call this region started, and closing it here would swallow both.
    const size_t next_open = tool_start_ + strlen(FUNC_START);
    if (last_close != string::npos && last_close >= tool_start_ &&
        generated_text_.find(FUNC_START, next_open) == string::npos) {
      const size_t call_end = last_close + pe_len;
      if (validate_tool_call(generated_text_.substr(tool_start_, call_end - tool_start_))) {
        generated_text_.insert(call_end, FUNC_END);
        tool_end_ = call_end;
        generated_text_.resize(call_end + strlen(FUNC_END));
        trigger_tool_execution_ = true;
        stuck_in_tool_call = false;  // the call is complete: nothing is stuck
        stuck_report = 0;
        // The only record that LIM altered what the model wrote.
        chat_log << "=== TOOL CALL completed without its closer; closer inserted, call executed ===\n\n";
        chat_log.flush();
      }
    }
  }

  // The guard's verdict follows that outcome: a call completed above was never
  // broken, so only an unsalvaged one is reported.
  if (stuck_report > 0) {
    diag("System: Stuck generating tool call after " + std::to_string(stuck_report) + " tokens outside parameters.", "\033[1;31m");
  }

  // Build result
  Result result;
  // Drop a leaked opener sitting directly above a completed call, and rebase
  // the call's offsets onto the shortened text.
  const size_t spurious_len = strlen(SPURIOUS_TAG);
  if (tool_start_ != string::npos && tool_end_ != string::npos &&
      tool_start_ >= spurious_len &&
      generated_text_.compare(tool_start_ - spurious_len, spurious_len, SPURIOUS_TAG) == 0) {
    generated_text_.erase(tool_start_ - spurious_len, spurious_len);
    tool_start_ -= spurious_len;
    tool_end_ -= spurious_len;
  }
  result.text = generated_text_;
  result.token_count = t_count_;
  result.tool_start = tool_start_;
  result.tool_end = tool_end_;
  result.has_tool_call = trigger_tool_execution_ && tool_start_ != string::npos && tool_end_ != string::npos;
  result.was_interrupted = was_interrupted;
  result.ctx_limit_interrupt = ctx_limit_interrupt;
  result.early_exit = early_exit;
  result.prefix_redecoded = prefix_redecoded_;
  result.stuck_in_tool_call = stuck_in_tool_call;
  result.thinking_sim_abort = thinking_sim_abort;
  result.unfed_tail_len = unfed_tail_len;
  result.ended_on_eog = ended_on_eog;
  result.was_in_thinking_block = in_thinking_block_;
  result.decode_time = gen_wall_time;
  if (canary_max_tokens_ > 0) {
    // The probe is a valid verdict only when it ran to its cap or a
    // normal termination without a decode error / interrupt.
    result.canary_ran = !early_exit && !was_interrupted && !ctx_limit_interrupt;
    result.canary_origin_match = canary_origin_match_;
    result.canary_origin_total = canary_origin_total_;
  }

  return result;
}

// Fallback for a failed MTP draft rollback: clear the main KV cache and
// re-decode the committed prefix (the token tracker holds exactly the tokens
// present in the KV).  The MTP mirror rebuilds via the mirror hook on each
// re-decoded chunk, so the speculator stays consistent (and, if it was the
// cause of the failure, has been invalidated by the hook).
bool TokenGenerator::spec_rollback_redecode() {
  llama_memory_clear(llama_get_memory(ctx_), true);
  n_past_ = 0;
  if (!out_tokens_) return false;
  const size_t n = out_tokens_->size();
  for (size_t i = 0; i < n; i += (size_t)cparams_.n_batch) {
    const size_t chunk = std::min((size_t)cparams_.n_batch, n - i);
    batch_.clear();
    for (size_t j = 0; j < chunk; j++) {
      batch_.add((*out_tokens_)[i + j], n_past_++, 0, false);
    }
    if (!handle_llama_decode_error(ctx_, batch_, "KV Cache Exhausted (MTP rollback re-decode).", true)) {
      sync_n_past(ctx_, n_past_);
      return false;
    }
    batch_.clear();
  }
  const bool ok = (n_past_ == (int)n);
  // Success path only: the prefix was fully rebuilt, so the caller's
  // recurrent-checkpoint bookkeeping (which described the pre-clear stack)
  // is now stale and must be reset.  On failure we eject (caller) and the
  // flag stays false -- nothing was rebuilt.
  if (ok) prefix_redecoded_ = true;
  return ok;
}

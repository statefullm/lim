#ifndef SESSION_H
#define SESSION_H

#include "llama.h"
#include "common.h"

#include <string>
#include <vector>
#include <set>
#include <map>
#include <fstream>
#include <functional>
#include <chrono>
#include "filesystem.h"

struct SessionState {
  bool auto_continue = false;
  bool reincarnate_mode = false;
  bool reincarnate_first_turn = false;  // True for the first generation after reincarnate completes
  bool prev_was_interrupted = false;
  bool first_turn_done = false;
  int last_t_count = 0;
  double last_elapsed = 0.0;
  double last_decode_time = 0.0;  // Wall-clock generation time (first-token to last-token decode)
  double last_feed_time = 0.0;    // Time spent feeding/re-decoding tokens (chatbot mode)
  int last_n_past = 0;
  std::map<std::string, std::string> file_cache;  // path -> content hash (for cache validation)
  // Internal state (was static inside the function)
  bool tool_interrupt_pending = false;
  std::string partial_tool_text;
  // True when the last generation was interrupted inside an open thinking
  // block.  Consumed by the next generate_response and passed to the
  // TokenGenerator, which resumes in thinking mode so the viewer re-enters
  // the thinking display.  Cleared on a new prompt (feed_user_message) and
  // in reset_session_state.
  bool thinking_block_open = false;
  // All tokens fed into context, for save/restore
  std::vector<llama_token> all_context_tokens;
  // Benchmark modes only (LIM_CHATBOT_MODE=1/2; mode 0 never touches it): the
  // canonical text that, fed chunk-wise as done by the build_* helpers in
  // model.cc, reproduces all_context_tokens -- i.e. the fully templated
  // conversation (system turn + user/assistant turns, including the streamed
  // text of generated tokens) that a text-based chatbot or llama-server would
  // hold and re-tokenize on the next turn.  EMPTY means invalid: the next mode
  // 1/2 turn rebuilds it from the cached tokens (one-time detokenize
  // round-trip).  In-memory only; never written to save files.
  // Tool-result and correction-cycle feeds are NOT appended (tools don't occur
  // in the benchmark runs): if tools ever do run in these modes, the text is
  // simply shorter than the tracker -- mode 2 handles that as re-tokenization
  // drift (the anchored re-decode path rebuilds the text), and mode 1
  // re-tokenizes the text it holds (the model just can't see the tool results,
  // as a text chatbot whose client dropped them would).
  std::string conversation_text;
  // Token positions and prompt text at each prompt return, for partial restore
  std::vector<PromptCheckpoint> prompt_checkpoints;
  // Number of historical checkpoints not present in the live recurrent checkpoint
  // stack (e.g., after a fast restore from cache where only new prompts get saved).
  // Used to offset rs_checkpoint_restore/prune indices during undo.
  int checkpoint_stack_offset = 0;
  // Log file index (set by main.cc), so save files match chat log numbering
  int log_index = 0;
  // CLI restore: the /load argument (path plus optional trailing
  // --checkpoints) to inject as the first command (set by main.cc when
  // started with a restore argument). Empty = none.
  std::string cli_restore_path;
  // Path from the most recent search_file call, for edit_file path inference.
  std::string last_search_path;
  // Tool-correction checkpoint: saved at start of each generate_response()
  int tool_correction_n_past = 0;
  bool has_tool_correction_checkpoint = false;
  // True once this malformed call's single correction attempt has been
  // consumed.  Cleared on a validated correction injection and at prompt
  // return; a second malformed call with it set ejects to the prompt.
  bool correction_attempted_this_turn = false;
  // True once a MINOR (non-structural) tool-call validation error --
  // currently: a missing required parameter -- has been fed back as an
  // ordinary tool result, giving the model one quick chance to re-issue
  // the call complete.  Cleared whenever a non-minor tool call is
  // processed (tool_executor) and at every correction_attempted_this_turn
  // reset; a repeat minor error while it is set reverts to the correction
  // cycle.
  bool minor_tool_error_self_fix_used = false;

  // Stack index of the most recent tool-correction checkpoint (for pruning).
  int tool_correction_checkpoint_idx = -1;
  // True once the rs_checkpoint_save for this turn's slot has been pushed
  // (first lockstep FUNC_START).  Subsequent FUNC_STARTs overwrite it.
  bool rs_checkpoint_saved_this_turn = false;
  // Index into prompt_checkpoints of the checkpoint pushed at the last
  // mid-turn interrupt (or -1).  That checkpoint is provisional: if /continue
  // resumes the turn, the completion overwrites it in place (position + R/S
  // slot, the same slot reuse as the tool-correction end-of-turn overwrite);
  // a new user prompt finalizes it at the interrupt position instead.
  // Cleared at every checkpoint-tracking reset (see reset_session_state and
  // the explicit tracking resets) and in step 6 on a new prompt.
  int interrupted_checkpoint_idx = -1;
  // Correction mode: set by tool_executor when a bad tool call needs retry.
  bool tool_correction_mode = false;
  // The rejected call's own diagnosis, carried from execute_tool_call for the
  // correction cycle to feed instead of a generic sentence.  A structural
  // failure feeds nothing else -- tool_executor returns before feeding a tool
  // result -- so without this the specific cause found at detection is lost and
  // the model is told a guess.  Consumed (cleared) by handle_tool_correction
  // and by the per-turn latch reset.
  std::string tool_correction_note;
  // One auto-scold per turn: whether the operator's /sloppy text has already been
  // fed for this chain.  A new prompt and a successful correction each reset it.
  bool auto_sloppy_used = false;
};

// Run the main chat session loop.
// Returns true to continue, false when user types quit/exit.
bool run_chat_session(
  // LLM context and model (not owned)
  llama_context* ctx,
  const llama_vocab* vocab,
  llama_sampler* smpl,
  common_batch& batch,
  int& n_past,
  const llama_context_params& cparams,

  // System prompt tokens
  const std::vector<llama_token>& system_tokens,

  // System prompt text (same content the tokens were built from; keeps the
  // token/text pair in lockstep for conversation_text reconstruction in
  // benchmark modes 1/2)
  const std::string& system_prompt_text,

  // Session state (consolidated into a single struct)
  SessionState& state
  );

#endif // SESSION_H

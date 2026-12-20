#ifndef MODEL_H
#define MODEL_H

#include "llama.h"
#include "common.h"
#include <string>
#include <vector>

// --- Model Detection and Chat Template Selection ---

// Mirror of llama.cpp's internal llm_chat_template enum (from llama/src/llama-chat.h).
// We only need the families that lim supports for incremental KV-cache appending.
enum class ModelType {
  UNKNOWN,
  CHATML,       // Standard ChatML (Nemotron, Mistral, etc.)
  LLAMA3,       // Llama 3 / 3.1 / 3.2 / 3.3
  PHI_3,        // Phi-3 mini / medium
  PHI_4,        // Phi-4
  MISTRAL_V7,   // Mistral Instruct v7 (system via [SYSTEM_PROMPT])
  MISTRAL_V1,   // Mistral Instruct v1 ([INST] ... [/INST])
  MISTRAL_V3,   // Mistral Instruct v3
  GEMMA,        // Gemma / Gemma-2 IT
  ZEPHYR,       // Zephyr
  VICUNA,       // Vicuna 1.1 / 1.5
  DEEPSEEK_3,   // DeepSeek v3 / v3.1
  GRANITE,      // Granite 3.x
  LLAMA2,       // Llama 2 ([INST] ... [/INST])
};

// A template fragment: human-readable text + pre-computed token IDs.
// Text is used for display/logging; tokens are fed into the KV cache.
struct ModelFragment {
  std::string text;
  std::vector<llama_token> tokens;
};

// Pre-computed model-specific turn delimiters, populated at startup by
// asking llama.cpp (llama_chat_apply_template) what the correct tokens are.
struct ModelTokens {
  ModelType type = ModelType::UNKNOWN;

  // Turn boundaries for each role (include role label + separator).
  // E.g. for ChatML: "user\n" / "\n"
  //      for Llama3: "<|start_header_id|>user<|end_header_id|>\n\n" / "<|eot_id|>"
  ModelFragment system_turn_start;
  ModelFragment user_turn_start;
  ModelFragment assistant_turn_start;

  // Turn end / EOT marker (may be empty for templates that rely on EOS).
  ModelFragment turn_end;

  // Thinking block delimiters, determined from the model's chat template.
  // Empty strings if the model doesn't support thinking/reasoning blocks.
  std::string think_start;
  std::string think_end;

  // Whether turn_end tokens are meaningful (empty = template uses EOS only).
  bool has_explicit_turn_end() const { return !turn_end.tokens.empty(); }
};

// Global model tokens, initialized after model load.
extern ModelTokens g_model_tokens;

// Populate g_model_tokens by:
//   1. Getting the built-in template name via llama.cpp detection
//   2. Applying it to minimal test messages via llama_chat_apply_template()
//   3. Tokenizing the resulting delimiter strings through llama.cpp
// Must be called after model and context are loaded.
void init_model_tokens(llama_context *ctx, const llama_model *model);

std::string get_chat_template_name(ModelType model_type);

// Generate the complete reserved-token escape contract for the system prompt.
// Covers PARAM_END (always active) plus model-specific turn delimiters.
// Returns a string with explicit token list, rules, and examples.
std::string generate_turn_escape_contract();

// --- System prompt text assembly ---

// Read the base system prompt file: $LIM_CONFIG_DIR/prompt, falling back to
// the legacy $HOME/prompt. If $LIM_PROMPT is set (non-empty), it overrides
// those locations and is the sole prompt file. Returns the file contents
// (possibly empty) and, if 'found' is non-null, sets it to whether a prompt
// file was opened.
std::string read_prompt_file(bool* found = nullptr);

// Assemble the full system prompt text: base prompt file, with a
// site-specific localprompt (./localprompt, then $LIM_CONFIG_DIR/localprompt)
// prepended when present, and the current working directory and date/time
// appended. Returns false if no base prompt file exists (prompt left empty).
bool load_system_prompt_text(std::string& prompt);

// --- Convenience helpers for message construction (token-vector based) ---

// Build system prompt tokens: BOS + system_turn_start + content + turn_end
// Text-only variant of build_system_prompt_tokens (no tokenization): the
// exact string build_system_prompt_tokens tokenizes, so benchmark modes 1/2
// can keep a canonical conversation text in lockstep with the token tracker.
std::string build_system_prompt_text(const std::string &content);
// The system turn as the session feeds it: build_system_prompt_text, or
// empty when no system turn is fed at all (empty prompt = no system turn).
std::string build_system_turn_text(const std::string &content);
std::vector<llama_token> build_system_prompt_tokens(llama_context *ctx, const std::string &content);

// Build user turn + assistant prefill as token vector:
//   user_turn_start + content + turn_end + "\n" + assistant_turn_start
std::vector<llama_token> build_user_assistant_turn(llama_context *ctx, const std::string &user_content);

// Text-only variant: returns the formatted string without tokenizing.
// Internal helper for build_user_assistant_turn.
std::string build_user_assistant_turn_text(const std::string &user_content);

// The tool-correction message: the diagnosis of a rejected call, then the base
// prompt file and nothing else.  The cycle rolls this feed back once it has a
// clean call to inject, so localprompt/cwd/date stay out of it.  Shared by the
// correction cycle and by the executor's headroom probe, which has to measure
// exactly what the cycle feeds.
std::string build_tool_correction_message(const std::string &note);

// Build a tool result injection:
//   user_turn_start + "[Tool Result]\n" + content + turn_end + "\n" + assistant_turn_start
// Content is tokenized with parse_special=false so any <|...|> strings in
// fetched/tool output are plain text, not control tokens.
std::vector<llama_token> build_tool_result_turn(llama_context *ctx, const std::string &tool_output);

// General form: the caller supplies the content (which may or may not carry
// the "[Tool Result]\n" prefix). Structural markers are tokenized with
// parse_special=true; the content uses parse_special=false.
std::vector<llama_token> build_user_turn_safe(llama_context *ctx, const std::string &content, bool with_tool_prefix);

// Text-only variant of build_tool_result_turn (no tokenization, no escaping):
// assembles the turn-delimiter-wrapped message so callers can apply their own
// escaping before tokenizing.
std::string build_tool_result_turn_text(const std::string &tool_output);

// --- Decode Error Handling ---
bool handle_llama_decode_error(llama_context *ctx, common_batch& batch, const char* error_msg = "KV Cache Exhausted. Type 'clear' to reset.", bool should_break = true);
void sync_n_past(llama_context *ctx, int &n_past);

// --- Log Callbacks ---
void dummy_log_callback(enum ggml_log_level level, const char * text, void * user_data);
void custom_log_callback(enum ggml_log_level level, const char * text, void * user_data);

// Swallows all ggml/llama output while installed. A model load attempt that
// doesn't fit in VRAM fails with per-allocation ERROR lines that are expected
// noise, not faults -- lim reports the actual outcome itself -- so
// model_load_quiet_guard installs this over the real callback (dummy or
// custom, per LIM_DEBUG) around each load attempt and restores it afterwards.
void quiet_log_callback(enum ggml_log_level level, const char * text, void * user_data);

struct model_load_quiet_guard {
  ggml_log_callback prev_cb = nullptr;
  void * prev_ud = nullptr;
  explicit model_load_quiet_guard(bool enable) {
    if (!enable) return;
    llama_log_get(&prev_cb, &prev_ud);
    llama_log_set(quiet_log_callback, nullptr);
  }
  ~model_load_quiet_guard() {
    if (prev_cb) llama_log_set(prev_cb, prev_ud);
  }
};

#endif // MODEL_H


#include "model.h"
#include "common.h"
#include "chat.h"
#include "filesystem.h"
#include "network.h"
#include "parsers.h"
#include "token_generator.h"
#include "tokens.h"
#include "mtp.h"
#include <algorithm>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <cstring>
#include <cstdlib>
#include <limits.h>
#include <unistd.h>

using namespace std;

// Global model tokens (declared extern in model.h)
ModelTokens g_model_tokens;

// Deterministic (greedy) mode flag (defined in main.cc): when temperature is 0,
// load_system_prompt_text() omits the wall-clock timestamp so greedy runs are
// byte-reproducible.
extern bool g_deterministic_mode;

// The effort sentence and the suppressed-reasoning flag (defined in main.cc).
extern string g_effort_text;
extern bool g_thinking_suppressed;

// --- llama.cpp internal symbols, exported from libllama.so ---
// These are not in the public llama.h header but are compiled into the shared library.
// We declare them to avoid duplicating llama.cpp's own detection/template logic.

// enum llm_chat_template is defined in llama/src/llama-chat.h;
// we mirror the values we need here (must stay in sync with upstream).
enum llm_chat_template {
  LLM_CHAT_TEMPLATE_UNKNOWN = 0,
  LLM_CHAT_TEMPLATE_CHATML,
  LLM_CHAT_TEMPLATE_LLAMA_2,
  LLM_CHAT_TEMPLATE_LLAMA_2_SYS,
  LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS,
  LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP,
  LLM_CHAT_TEMPLATE_MISTRAL_V1,
  LLM_CHAT_TEMPLATE_MISTRAL_V3,
  LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN,
  LLM_CHAT_TEMPLATE_MISTRAL_V7,
  LLM_CHAT_TEMPLATE_MISTRAL_V7_TEKKEN,
  LLM_CHAT_TEMPLATE_PHI_3,
  LLM_CHAT_TEMPLATE_PHI_4,
  LLM_CHAT_TEMPLATE_FALCON_3,
  LLM_CHAT_TEMPLATE_ZEPHYR,
  LLM_CHAT_TEMPLATE_MONARCH,
  LLM_CHAT_TEMPLATE_GEMMA,
  LLM_CHAT_TEMPLATE_ORION,
  LLM_CHAT_TEMPLATE_OPENCHAT,
  LLM_CHAT_TEMPLATE_VICUNA,
  LLM_CHAT_TEMPLATE_VICUNA_ORCA,
  LLM_CHAT_TEMPLATE_DEEPSEEK,
  LLM_CHAT_TEMPLATE_DEEPSEEK_2,
  LLM_CHAT_TEMPLATE_DEEPSEEK_3,
  LLM_CHAT_TEMPLATE_DEEPSEEK_OCR,
  LLM_CHAT_TEMPLATE_COMMAND_R,
  LLM_CHAT_TEMPLATE_LLAMA_3,
  LLM_CHAT_TEMPLATE_CHATGLM_3,
  LLM_CHAT_TEMPLATE_CHATGLM_4,
  LLM_CHAT_TEMPLATE_GLMEDGE,
  LLM_CHAT_TEMPLATE_MINICPM,
  LLM_CHAT_TEMPLATE_EXAONE_3,
  LLM_CHAT_TEMPLATE_EXAONE_4,
  LLM_CHAT_TEMPLATE_EXAONE_MOE,
  LLM_CHAT_TEMPLATE_RWKV_WORLD,
  LLM_CHAT_TEMPLATE_GRANITE_3_X,
  LLM_CHAT_TEMPLATE_GRANITE_4_0,
  LLM_CHAT_TEMPLATE_GRANITE_4_1,
  LLM_CHAT_TEMPLATE_GIGACHAT,
  LLM_CHAT_TEMPLATE_MEGREZ,
  LLM_CHAT_TEMPLATE_YANDEX,
  LLM_CHAT_TEMPLATE_BAILING,
  LLM_CHAT_TEMPLATE_BAILING_THINK,
  LLM_CHAT_TEMPLATE_BAILING2,
  LLM_CHAT_TEMPLATE_LLAMA4,
  LLM_CHAT_TEMPLATE_SMOLVLM,
  LLM_CHAT_TEMPLATE_DOTS1,
  LLM_CHAT_TEMPLATE_HUNYUAN_MOE,
  LLM_CHAT_TEMPLATE_OPENAI_MOE,
  LLM_CHAT_TEMPLATE_HUNYUAN_DENSE,
  LLM_CHAT_TEMPLATE_HUNYUAN_VL,
  LLM_CHAT_TEMPLATE_KIMI_K2,
  LLM_CHAT_TEMPLATE_SEED_OSS,
  LLM_CHAT_TEMPLATE_GROK_2,
  LLM_CHAT_TEMPLATE_PANGU_EMBED,
  LLM_CHAT_TEMPLATE_SOLAR_OPEN,
};

// llama.cpp's own template detector: takes a Jinja template string (or built-in name)
// and returns the matching llm_chat_template enum.
llm_chat_template llm_chat_detect_template(const std::string &tmpl);


// --- Model Detection and Chat Template Selection ---

// Map llama.cpp's internal enum to our ModelType.
static ModelType map_llm_template(llm_chat_template tmpl) {
  switch (tmpl) {
    case LLM_CHAT_TEMPLATE_CHATML:            return ModelType::CHATML;
    case LLM_CHAT_TEMPLATE_LLAMA_3:           return ModelType::LLAMA3;
    case LLM_CHAT_TEMPLATE_PHI_3:             return ModelType::PHI_3;
    case LLM_CHAT_TEMPLATE_PHI_4:             return ModelType::PHI_4;
    case LLM_CHAT_TEMPLATE_MISTRAL_V7:
    case LLM_CHAT_TEMPLATE_MISTRAL_V7_TEKKEN: return ModelType::MISTRAL_V7;
    case LLM_CHAT_TEMPLATE_MISTRAL_V1:        return ModelType::MISTRAL_V1;
    case LLM_CHAT_TEMPLATE_MISTRAL_V3:
    case LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN: return ModelType::MISTRAL_V3;
    case LLM_CHAT_TEMPLATE_GEMMA:             return ModelType::GEMMA;
    case LLM_CHAT_TEMPLATE_ZEPHYR:            return ModelType::ZEPHYR;
    case LLM_CHAT_TEMPLATE_VICUNA:
    case LLM_CHAT_TEMPLATE_VICUNA_ORCA:       return ModelType::VICUNA;
    case LLM_CHAT_TEMPLATE_DEEPSEEK_3:        return ModelType::DEEPSEEK_3;
    case LLM_CHAT_TEMPLATE_GRANITE_3_X:
    case LLM_CHAT_TEMPLATE_GRANITE_4_0:
    case LLM_CHAT_TEMPLATE_GRANITE_4_1:       return ModelType::GRANITE;
    case LLM_CHAT_TEMPLATE_LLAMA_2:
    case LLM_CHAT_TEMPLATE_LLAMA_2_SYS:
    case LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS:
    case LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP: return ModelType::LLAMA2;
    default:                                  return ModelType::UNKNOWN;
  }
}

// Map our ModelType back to the built-in template name string that
// llama_chat_apply_template() accepts.
string get_chat_template_name(ModelType model_type) {
  switch (model_type) {
    case ModelType::CHATML:     return "chatml";
    case ModelType::LLAMA3:     return "llama3";
    case ModelType::PHI_3:      return "phi3";
    case ModelType::PHI_4:      return "phi4";
    case ModelType::MISTRAL_V7: return "mistral-v7";
    case ModelType::MISTRAL_V1: return "mistral-v1";
    case ModelType::MISTRAL_V3: return "mistral-v3";
    case ModelType::GEMMA:      return "gemma";
    case ModelType::ZEPHYR:     return "zephyr";
    case ModelType::VICUNA:     return "vicuna";
    case ModelType::DEEPSEEK_3: return "deepseek3";
    case ModelType::GRANITE:    return "granite";
    case ModelType::LLAMA2:     return "llama2";
    default:                    return "chatml";  // fallback
  }
}

// --- Tokenization helpers ---

static vector<llama_token> tok(llama_context *ctx, const string &s) {
  if (s.empty()) return {};
  return common_tokenize(ctx, s, false, true);
}

// --- init_model_tokens: ask llama.cpp for the correct tokens ---

void init_model_tokens(llama_context *ctx, const llama_model *model) {
  // Get the actual Jinja template string from GGUF metadata.
  // This is what the model itself says it uses -- more reliable than detection.
  const char *tmpl_str = llama_model_chat_template(model, nullptr);
  if (!tmpl_str || tmpl_str[0] == '\0') {
    tmpl_str = "chatml";  // safe fallback
  }

  // Detect the template family for logging and ModelType tracking.
  string tmpl(tmpl_str);
  llm_chat_template detected = llm_chat_detect_template(tmpl);
  g_model_tokens.type = map_llm_template(detected);

  char buf[8192];

  // Strategy: apply the template to carefully crafted test messages and diff
  // the outputs to isolate each delimiter fragment.

  // --- 1. Extract user_turn_start ---
  llama_chat_message msg_user = {"user", "_XTEST_X"};
  int32_t n = llama_chat_apply_template(tmpl_str, &msg_user, 1, false, buf, sizeof(buf));
  string user_no_ass(n > 0 ? buf : "");

  // Everything before our sentinel is the user turn start.
  string sentinel = "_XTEST_X";
  size_t cp = user_no_ass.find(sentinel);
  string user_turn_start_str = (cp != string::npos) ? user_no_ass.substr(0, cp) : "";

  // --- 2. Extract assistant_turn_start and turn_end ---
  // Apply with add_ass=true to get the suffix added after user content.
  n = llama_chat_apply_template(tmpl_str, &msg_user, 1, true, buf, sizeof(buf));
  string user_with_ass(n > 0 ? buf : "");

  // The tail is: everything after "_XTEST_X" in the add_ass=true output.
  string tail_after_content = "";
  if (cp != string::npos && user_with_ass.size() >= cp + sentinel.size()) {
    tail_after_content = user_with_ass.substr(cp + sentinel.size());
  }
  // tail_after_content = turn_end + assistant_turn_start

  // Now get just the assistant prefix by applying template to an assistant-only message.
  llama_chat_message msg_ass = {"assistant", "_A_"};
  n = llama_chat_apply_template(tmpl_str, &msg_ass, 1, false, buf, sizeof(buf));
  string ass_only(n > 0 ? buf : "");

  size_t ap = ass_only.find("_A_");
  string assistant_turn_start_str = (ap != string::npos) ? ass_only.substr(0, ap) : "";

  // turn_end = tail_after_content with assistant_turn_start stripped from the end.
  string turn_end_str;
  if (!assistant_turn_start_str.empty() &&
      tail_after_content.size() >= assistant_turn_start_str.size()) {
    size_t offset = tail_after_content.size() - assistant_turn_start_str.size();
    string candidate = tail_after_content.substr(offset);
    if (candidate == assistant_turn_start_str) {
      turn_end_str = tail_after_content.substr(0, offset);
    } else {
      // assistant_turn_start not at the end -- try finding it in the middle.
      size_t pos = tail_after_content.find(assistant_turn_start_str);
      if (pos != string::npos) {
        turn_end_str = tail_after_content.substr(0, pos);
      } else {
        // Fallback: entire tail is turn_end (no assistant prefix found).
        turn_end_str = tail_after_content;
      }
    }
  } else if (!tail_after_content.empty()) {
    // No assistant prefix detected -- entire tail is turn_end.
    turn_end_str = tail_after_content;
  }

  // --- 3. Extract system_turn_start ---
  llama_chat_message msg_sys = {"system", "_S_"};
  n = llama_chat_apply_template(tmpl_str, &msg_sys, 1, false, buf, sizeof(buf));
  string sys_only(n > 0 ? buf : "");

  size_t sp = sys_only.find("_S_");
  string system_turn_start_str = (sp != string::npos) ? sys_only.substr(0, sp) : user_turn_start_str;

  // --- Store results ---
  g_model_tokens.system_turn_start.text  = system_turn_start_str;
  g_model_tokens.system_turn_start.tokens = tok(ctx, system_turn_start_str);

  g_model_tokens.user_turn_start.text  = user_turn_start_str;
  g_model_tokens.user_turn_start.tokens = tok(ctx, user_turn_start_str);

  g_model_tokens.assistant_turn_start.text  = assistant_turn_start_str;
  g_model_tokens.assistant_turn_start.tokens = tok(ctx, assistant_turn_start_str);

  g_model_tokens.turn_end.text  = turn_end_str;
  g_model_tokens.turn_end.tokens = tok(ctx, turn_end_str);

  // Set thinking tags by querying the model's chat template.
  // common_chat_templates_apply populates thinking_start_tag and
  // thinking_end_tag from the Jinja template via its autoparser,
  // so we get the correct tags for any model without hardcoding.
  {
    auto tmpls = common_chat_templates_init(model, tmpl_str);
    if (tmpls) {
      common_chat_templates_inputs inputs;
      inputs.messages.push_back({{"user", "_X_"}});
      inputs.add_generation_prompt = true;
      inputs.use_jinja = true;

      try {
        auto params = common_chat_templates_apply(tmpls.get(), inputs);
        if (!params.thinking_start_tag.empty()) {
          g_model_tokens.think_start = params.thinking_start_tag;
        }
        if (!params.thinking_end_tags.empty()) {
          g_model_tokens.think_end = params.thinking_end_tags[0];
        }
      } catch (...) {
        // Template application failed -- leave tags empty.
        // Thinking block detection will simply never match.
      }
    }

    // Fallback: if the autoparser didn't detect thinking tags (e.g., due to a
    // template change that breaks autodetection), use the standard Qwen think
    // tags as a default. This covers Qwen3.8 and other models that use
    // <think> but whose Jinja template doesn't expose them to the parser.
    if (g_model_tokens.think_start.empty()) {
      g_model_tokens.think_start = "<think>";
      g_model_tokens.think_end = "</think>";
    }
  }

  // Log what we detected (useful for debugging)
  if (is_debug) {
    cerr << "[model] Detected template: " << get_chat_template_name(g_model_tokens.type) << "\n";
    cerr << "[model] system_turn_start  = \"" << escape_token_piece(system_turn_start_str) << "\"\n";
    cerr << "[model] user_turn_start    = \"" << escape_token_piece(user_turn_start_str) << "\"\n";
    cerr << "[model] assistant_turn_start = \"" << escape_token_piece(assistant_turn_start_str) << "\"\n";
    cerr << "[model] turn_end           = \"" << escape_token_piece(turn_end_str) << "\"\n";
    cerr << "[model] think_start      = \"" << escape_token_piece(g_model_tokens.think_start) << "\"\n";
    cerr << "[model] think_end        = \"" << escape_token_piece(g_model_tokens.think_end) << "\"\n";
  }
}

// Generate the complete reserved-token escape contract for the system prompt.
// Covers PARAM_END (always active) plus model-specific turn delimiters.
string generate_turn_escape_contract() {
  // Helper: escape control characters for display in prompt.
  // Also breaks up known special token strings so the tokenizer doesn't
  // interpret them as structural boundaries when this contract is fed to the model.
  auto display = [](const string &t) -> string {
    string out;
    for (char c : t) {
      if (c == '\n') out += "\\n";
      else if (c == '\r') out += "\\r";
      else if (c == '\t') out += "\\t";
      else if (c < 32 && c > 0) {
        char buf[8];
        snprintf(buf, sizeof(buf), "\\x%02x", (unsigned char)c);
        out += buf;
      } else {
        out += c;
      }
    }
    // Break up special token strings so the tokenizer won't recognize them.
    // Insert a zero-width space (U+200B) after '<|' to prevent tokenization.
    string broken = out;
    size_t pos = 0;
    while ((pos = broken.find("<|", pos)) != string::npos) {
      broken.insert(pos + 2, "\xe2\x80\x8b"); // UTF-8 for U+200B
      pos += 4;
    }
    return broken;
  };

  // Helper: produce escaped form of a token (one ESCAPE_CHAR after first char).
  auto esc = [](const string &t) -> string {
    if (t.size() < 2) return t;
    return t.substr(0, 1) + std::string(1, Tokens::ESCAPE_CHAR) + t.substr(1);
  };

  // Helper: produce double-escaped form.
  auto esc2 = [&esc](const string &t) -> string {
    return esc(esc(t));
  };

  // Collect all active reserved tokens with labels.
  struct TokenDesc { string label; string text; };
  vector<TokenDesc> tokens;

  // PARAM_END is always active.
  tokens.push_back(TokenDesc{"parameter closing tag", Tokens::PARAM_END});

  // Extract base turn tokens from model markers (strip role labels and newlines).
  // Reuse the shared <|...|> scanner; the contract only lists special tokens,
  // so plain-text markers (added by collect_base_turn_tokens for escaping) are skipped.
  vector<string> base_tokens;
  collect_base_turn_tokens(base_tokens);
  for (const auto &token : base_tokens) {
    if (token.find("<|") != 0) continue;
    bool seen = false;
    for (auto &td : tokens) { if (td.text == token) { seen = true; break; } }
    if (!seen) {
      tokens.push_back(TokenDesc{"turn token", token});
    }
  }

  string contract = "RESERVED TOKEN ESCAPING CONTRACT:\n";
  contract += "The following strings are reserved structural markers and can never\n";
  contract += "appear literally in tool calls or tool responses. When they appear\n";
  contract += "in file content, they are escaped with one additional backslash after\n";
  contract += "the first character.\n\n";

  for (auto &td : tokens) {
    contract += "- " + display(td.text) + " (" + td.label + ")\n";
  }

  contract += "\n1. SYSTEM -> LLM: Any reserved tokens in file content arrive escaped\n";
  contract += "   (one extra backslash after the first character). You will NEVER see\n";
  contract += "   unescaped reserved tokens in tool responses.\n\n";
  contract += "2. LLM -> SYSTEM: If you want to write text containing a reserved token,\n";
  contract += "   use the escaped form with one extra backslash after the first character.\n";
  contract += "   The system removes that backslash before writing to disk; any other\n";
  contract += "   backslashes are preserved as-is.\n\n";
  contract += "Examples (on disk -> in response):\n";

  for (auto &td : tokens) {
    contract += "  " + display(td.text) + " -> " + display(esc(td.text)) + "\n";
    contract += "  " + display(esc(td.text)) + " -> " + display(esc2(td.text)) + "\n";
  }

  contract += "\nActionable shortcut: whatever form you see in a tool response, use that exact\n";
  contract += "same text when writing it back. The system handles both directions symmetrically.\n";

  return contract;
}

// Forward declaration of the diagnostic helper defined in main.cc.
extern void diag(const string& msg, const char* color);

// Read the base system prompt file: $LIM_CONFIG_DIR/prompt, falling back to
// the legacy $HOME/prompt. If $LIM_PROMPT is set (non-empty), it overrides
// those locations and is the sole prompt file. Returns the file contents
// (possibly empty) and, if 'found' is non-null, sets it to whether a prompt
// file was opened.
string read_prompt_file(bool* found) {
  if (found) *found = false;
  string prompt;

  vector<string> candidates;
  const char* env_prompt = getenv("LIM_PROMPT");
  if (env_prompt && env_prompt[0]) {
    candidates.push_back(env_prompt);
  } else {
    candidates.push_back(LIM_CONFIG_DIR + "/prompt");
    candidates.push_back(HOME + "/prompt");
  }

  for (const auto& path : candidates) {
    ifstream prompt_file(path);
    if (!prompt_file.is_open()) continue;
    stringstream buffer;
    buffer << prompt_file.rdbuf();
    prompt = buffer.str();
    prompt_file.close();
    if (found) *found = true;
    break;
  }
  return prompt;
}

// Assemble the full system prompt text: the base prompt file
// (read_prompt_file()), preceded by the reasoning-effort sentence
// (LIM_REASONING) and a site-specific localprompt (./localprompt, falling back
// to $LIM_CONFIG_DIR/localprompt) when present -- so both land at the start of
// the system message, where chat templates that steer effort put that
// instruction -- then the current working directory (plus date/time, except in
// deterministic temperature-0 mode) appended, and -- when
// LIM_ESCAPE_CONTRACT=1 -- the reserved-token escape contract appended. The
// contract is always skipped
// when the base prompt file is empty (the no-prompt benchmark setup):
// appending it there would resurrect a system turn made of nothing but
// contract text.
// Returns true if a base prompt file was opened (possibly empty); returns
// false if none exists and leaves 'prompt' empty, so callers can keep a
// cached version or proceed with an empty prompt for unbiased benchmarking.
bool load_system_prompt_text(string& prompt) {
  bool found = false;
  prompt = read_prompt_file(&found);
  if (!found) return false;

  // Base content captured before assembly: the escape-contract skip rule
  // depends on the base file, not on the final text (which carries
  // localprompt/cwd/date even when the base file is empty).
  string base_prompt = prompt;

  // Prepend the effort sentence, then the site-specific localprompt (current
  // directory first, then LIM_CONFIG_DIR).  Only one localprompt is ever read,
  // so storing the sentence in either would lose it whenever the other wins --
  // prepending it here reaches every prompt.  The wording arrives from
  // LIM_REASONING, so nothing here hardcodes it.
  string prefix;
  if (!g_effort_text.empty()) prefix = g_effort_text + "\n\n";
  {
    string cwd_localprompt_path = "./localprompt";
    string config_localprompt_path = LIM_CONFIG_DIR + "/localprompt";
    ifstream localprompt_file(cwd_localprompt_path);
    if (!localprompt_file.is_open()) {
      localprompt_file.open(config_localprompt_path);
    }
    if (localprompt_file.is_open()) {
      stringstream buffer;
      buffer << localprompt_file.rdbuf();
      prefix += buffer.str() + "\n";
      localprompt_file.close();
    }
  }
  prompt = prefix + prompt;

  // Append cwd and date/time.  The cwd can change after startup (/cd,
  // restoring a save made elsewhere), but this prompt text is always
  // (re)built after such a change -- at startup, on /clear, on /cd, and
  // restored verbatim from the save file -- so the line always matches the
  // process cwd the file tools and exec_shell resolve against.  The
  // wall-clock timestamp is omitted in deterministic (temperature 0) mode:
  // it is the only session-varying piece of the prompt, and dropping it
  // makes greedy runs byte-reproducible.  (A fixed date can still be given
  // explicitly in the user prompt if needed.)
  char current_cwd[PATH_MAX];
  if (getcwd(current_cwd, sizeof(current_cwd)) != nullptr) {
    prompt += "\n\nRelative paths resolve against the current working directory " + string(current_cwd) + "\n";
  }

  if (!g_deterministic_mode) {
    time_t now = time(nullptr);
    struct tm tm_buf;
    if (localtime_r(&now, &tm_buf)) {
      char time_str[64];
      strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S %Z", &tm_buf);
      prompt += "Current date and time: " + string(time_str) + "\n";
    }
  }

  // Append the reserved-token escape contract (LIM_ESCAPE_CONTRACT=1,
  // default hidden -- the escape mechanism itself is always active in code;
  // this only controls whether the LLM sees the explicit rules).
  {
    const char* env = getenv("LIM_ESCAPE_CONTRACT");
    int include_contract = 0;
    if (env) include_contract = atoi(env);
    if (include_contract) {
      if (trim_chars(base_prompt, " \t\r\n").empty()) {
        diag("LIM_ESCAPE_CONTRACT set but the base prompt is empty: contract skipped.", "\033[1;33m");
      } else {
        prompt += "\n\n" + generate_turn_escape_contract();
      }
    }
  }
  return true;
}

string build_system_prompt_text(const string &content) {
  // Exactly the string build_system_prompt_tokens tokenizes: system turn
  // start + content + explicit turn end (when the template has one).  The BOS
  // is NOT part of the text -- it is added by common_tokenize(add_bos=true).
  string msg = g_model_tokens.system_turn_start.text + content;
  if (g_model_tokens.has_explicit_turn_end())
    msg += g_model_tokens.turn_end.text;
  return msg;
}

string build_system_turn_text(const string &content) {
  // The system turn exactly as the session feeds it: build_system_prompt_text,
  // or empty when no system turn is fed at all -- an empty prompt makes
  // callers skip build_system_prompt_tokens entirely (matching llama-cli
  // -sys ""), which the canonical conversation text represents as empty.
  return content.empty() ? "" : build_system_prompt_text(content);
}

vector<llama_token> build_system_prompt_tokens(llama_context *ctx, const string &content) {
  // Build full string then tokenize in one pass with add_bos=true.
  // Critical: some models (e.g., Qwen3.6) share BOS and <|im_start|> token IDs,
  // so manually prepending BOS would produce a duplicate. common_tokenize(add_bos=true)
  // handles this correctly by letting the tokenizer decide.
  return common_tokenize(ctx, build_system_prompt_text(content), true, true);
}

vector<llama_token> build_user_assistant_turn(llama_context *ctx, const string &user_content) {
  // Typed operator input is content, not model output: escape its reserved
  // tokens and tokenize the content with parse_special=false (the safe path)
  // so reserved tokens the operator typed (turn markers, tool-call tags) are not
  // interpreted structurally -- the same treatment tool results receive.
  string escaped = user_content;
  escape_parameter_tags(escaped);
  escape_turn_tags(escaped);
  return build_user_turn_safe(ctx, escaped, false);
}

// The tail that closes a user/tool turn and opens the assistant's reply: the
// explicit turn end (when the template has one) plus the assistant role
// header.  With reasoning suppressed (LIM_EFFORT=off) it also opens and closes
// the think block, mirroring the native template's generation prompt, so the
// model starts generation after a closed block instead of opening one of its
// own.  Every builder below must share this, or the token stream and the
// canonical text that benchmark modes 1/2 track would disagree.
static string turn_tail_text() {
  string tail;
  if (g_model_tokens.has_explicit_turn_end())
    tail += g_model_tokens.turn_end.text;
  tail += g_model_tokens.assistant_turn_start.text;
  if (g_thinking_suppressed)
    tail += g_model_tokens.think_start + g_model_tokens.think_end;
  return tail;
}

string build_user_assistant_turn_text(const string &user_content) {
  // Text form of build_user_assistant_turn: escape the content identically so
  // benchmark modes 1/2 (which re-tokenize this text with parse_special=true)
  // stay in lockstep with the mode-0 token stream.
  string escaped = user_content;
  escape_parameter_tags(escaped);
  escape_turn_tags(escaped);
  string msg = g_model_tokens.user_turn_start.text + escaped;
  msg += turn_tail_text();
  return msg;
}

string build_tool_result_turn_text(const string &tool_output) {
  string msg = g_model_tokens.user_turn_start.text + "[Tool Result]\n" + tool_output;
  msg += turn_tail_text();
  return msg;
}

vector<llama_token> build_user_turn_safe(llama_context *ctx, const string &content, bool with_tool_prefix) {
  // Structural markers are tokenized with parse_special=true (special token
  // IDs). The content uses parse_special=false so any <|...|> strings in
  // tool output that are NOT in the escape contract's reserved set are
  // tokenized as plain text. The reserved tokens themselves are escaped by
  // the caller (escape_turn_tags / escape_parameter_tags) per the contract's
  // "SYSTEM -> LLM" direction.
  vector<llama_token> tokens;

  string prefix = g_model_tokens.user_turn_start.text;
  if (with_tool_prefix) prefix += "[Tool Result]\n";
  auto p = common_tokenize(ctx, prefix, false, true);
  tokens.insert(tokens.end(), p.begin(), p.end());

  if (!content.empty()) {
    auto c = common_tokenize(ctx, content, false, false);
    tokens.insert(tokens.end(), c.begin(), c.end());
  }

  string suffix = turn_tail_text();
  auto s = common_tokenize(ctx, suffix, false, true);
  tokens.insert(tokens.end(), s.begin(), s.end());

  return tokens;
}

string build_tool_correction_message(const string &note) {
  // Carried notes already carry their own label ("Error: ", "System Error: ");
  // prefix only the bare sentences -- the native diagnosis and the fallback.
  const bool labeled = note.compare(0, 7, "Error: ") == 0 || note.compare(0, 14, "System Error: ") == 0;
  string msg = labeled ? note : string("System Error: Invalid tool call. ") + note;
  msg += "\n\nFollow these instructions strictly:\n\n";
  msg += read_prompt_file();
  return msg;
}

vector<llama_token> build_tool_result_turn(llama_context *ctx, const string &tool_output) {
  string escaped = tool_output;
  escape_parameter_tags(escaped);
  escape_turn_tags(escaped);
  return build_user_turn_safe(ctx, escaped, true);
}

// --- Decode Error Handling ---

bool handle_llama_decode_error(llama_context *ctx, common_batch& batch, const char* error_msg, bool should_break) {
  // Submit time only: the GPU wait lands wherever the next sync is (the
  // mirror's hidden read when MTP mirrors this batch, the sampler otherwise).
  int ret;
  {
    MtpScopeTimer t(batch.size() > 1 ? g_mtp_timings.main_k : g_mtp_timings.main_1);
    ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
  }
  if (ret < -1) {
    diag(error_msg, "\033[31m");
    return false;
  } else if (ret == -1) {
    // Not a resource failure: the batch itself is invalid -- e.g. a
    // starting position the KV cache already holds (an M-RoPE model
    // requires the batch to advance: X < Y).  A rejected batch is
    // dropped in batch init, before any row is written: the KV cache
    // and recurrent state are untouched.  The failure handlers roll
    // the bookkeeping back to the synced position, so the session
    // ejects to the prompt in an exactly-interrupted state -- a new
    // prompt, /save, or /undo all work.  /clear is only needed if
    // the error repeats (a desync the roll-back can't repair).  The
    // user-facing message states the desync interpretation; the
    // upstream detail is appended under LIM_DEBUG for any other
    // invalid-batch cause this message would mislabel.
    string msg = "Invalid input batch: KV position desync (internal error). The session continues from the last committed token; if the error repeats, type '/clear'.";
    if (is_debug) msg += " [" + std::string(error_msg) + "]";
    diag(msg, "\033[31m");
    return false;
  } else if (ret == 1 || ret == 2) {
    diag(ret == 1 ? error_msg : "Aborted", "\033[31m");
    // Context exhaustion (ret 1) desynchronizes the MTP mirror -- the batch
    // was truncated, so the mirror rows past the truncation point are gone.
    // An abort (ret 2) leaves the KV at the last complete row: the mirror is
    // still consistent up to there and can continue after /continue.
    if (ret == 1 && g_mtp && g_mtp->owns(ctx)) g_mtp->invalidate_kv_exhausted();
    if (should_break) return false;
    return true;
  }
  // MTP mirror hook: extend the draft mirror with this batch's rows (main
  // context only; the MTP context's own decodes never pass through here).
  if (g_mtp && g_mtp->owns(ctx)) {
    g_mtp->process(batch);
  }
  return true;
}

void sync_n_past(llama_context *ctx, int &n_past) {
  llama_pos max_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
  // An empty sequence means ZERO rows, so n_past must land at 0 -- not be
  // left alone.  A failure handler that queued-but-never-decoded tokens
  // (an interrupt before the first decode) would otherwise keep n_past
  // ahead of the empty KV: the next feed would start at a phantom position,
  // and the re-attach at the call sites would count tokens the KV never
  // held.
  n_past = (int)(max_pos >= 0 ? max_pos + 1 : 0);
}

// --- Log Callbacks ---

void dummy_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
  // Never swallow errors. ggml/llama report fatal conditions (e.g. the CUDA
  // error string from ggml_cuda_error) via GGML_LOG_ERROR immediately before
  // GGML_ABORT; dropping them turns a 10-second diagnosis into a 7GB core-dump
  // hunt. Only the final "file:line: msg" abort line would otherwise print
  // (ggml_abort() bypasses the logger). WARN/INFO/DEBUG/CONT stay suppressed in
  // normal mode -- LIM_DEBUG=1 installs custom_log_callback for the full feed.
  // One exception: model_load_quiet_guard replaces this callback around model
  // load attempts, whose expected OOM failures would otherwise print here.
  static bool in_error = false;
  if (level == GGML_LOG_LEVEL_ERROR) {
    cerr << text;
    cerr.flush();
    in_error = true;
    return;
  }
  if (level == GGML_LOG_LEVEL_CONT && in_error) {
    cerr << text;
    cerr.flush();
    return;
  }
  in_error = false;
}

void custom_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
  // Suppress DEBUG-level llama/ggml spam (e.g. "CUDA Graph id N reused" on every
  // decode) while keeping INFO and above. Set LIM_LLAMA_DEBUG_LOG=1 to show all.
  static const bool show_all = [](){
    const char* e = getenv("LIM_LLAMA_DEBUG_LOG");
    return e != nullptr && strlen(e) > 0 && strcmp(e, "0") != 0;
  }();
  // CONT lines continue the previous message: suppress them too if that
  // message was a suppressed DEBUG line.
  static bool in_suppressed_debug = false;
  if (!show_all) {
    if (level == GGML_LOG_LEVEL_DEBUG) { in_suppressed_debug = true; return; }
    if (level == GGML_LOG_LEVEL_CONT && in_suppressed_debug) return;
  }
  in_suppressed_debug = false;
  cerr << text;
}

void quiet_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
  (void) level;
  (void) text;
  (void) user_data;
}

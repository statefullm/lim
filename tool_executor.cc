#include "tool_executor.h"
#include "model.h"
#include "session_utils.h"
#include "output.h"
#include "signals.h"
#include "parsers.h"
#include "tokens.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <algorithm>

using namespace std;
using namespace Tokens;

// Forward declarations for functions defined in main.cc
extern void diag(const string& msg, const char* color);
extern bool is_debug;
extern ChatLog chat_log;
extern ofstream token_log;

// A rejected call at least this large is repaired through the correction cycle
// instead of an in-place re-issue: the rollback frees the malformed copy, which
// is worth more than the feed the cycle spends once the payload is any real size.
extern size_t correction_threshold;  // declared in main.cc, LIM_CORRECTION_THRESHOLD

// Strip thinking blocks that leaked around a tool call.  A parameter VALUE is
// content, not protocol: a think tag inside one is text the model was asked to
// write (a literal tag handed to write_file, a diff showing a removed comment),
// so only markers OUTSIDE a value are removed.  A value runs from its opening
// tag's close to the next PARAM_END.
//
// One left-to-right pass: every needle is located through a forward-only cursor,
// so no byte is examined twice -- O(len) in the call.
static void strip_leaked_think_blocks(string& tool_call) {
  const string& think_open  = g_model_tokens.think_start;
  const string& think_close = g_model_tokens.think_end;
  if (think_open.empty() || think_close.empty()) return;

  // Locate the next occurrence of 'needle' at or after 'from', never re-scanning
  // ground already covered.  string::npos means "exhausted" and sticks.
  size_t cur_param = 0, cur_think = 0, cur_tclose = 0;
  auto ahead = [&tool_call](size_t& cur, const string& needle, size_t from) {
    if (cur == string::npos) return string::npos;
    size_t p = tool_call.find(needle, max(cur, from));
    cur = (p == string::npos) ? string::npos : p + 1;
    return p;
  };

  string out;
  out.reserve(tool_call.size());
  size_t i = 0;
  bool in_value = false;
  // Copy through an opening tag's close and enter the value.  False when the
  // name never closes: nothing safe left to parse.
  auto open_param = [&](size_t opener) {
    size_t nc = tool_call.find(TAG_CLOSE, opener + strlen(PARAM_START));
    if (nc == string::npos) return false;
    out.append(tool_call, i, nc + 1 - i);
    i = nc + 1;
    in_value = true;
    return true;
  };

  while (i < tool_call.size()) {
    if (in_value) {
      // Content: copy the value verbatim through its closing tag.  find() is a
      // plain literal search that applies no escaping, so a PARAM_END written
      // inside a value ends it here and the rest reparses as protocol.
      size_t pe = tool_call.find(PARAM_END, i);
      if (pe == string::npos) {
        out.append(tool_call, i, string::npos);
        break;
      }
      out.append(tool_call, i, pe + strlen(PARAM_END) - i);
      i = pe + strlen(PARAM_END);
      in_value = false;
      continue;
    }

    size_t ps = ahead(cur_param, PARAM_START, i);
    size_t ts = ahead(cur_think, think_open, i);
    // open_param needs a real offset: given npos its search base wraps and the
    // copy runs backwards.  No opener left means a leaked marker rather than a
    // parameter, so fall through to the strip below.
    if (ts != string::npos && ps != string::npos && ps < ts) {
      if (open_param(ps)) continue;
      out.append(tool_call, i, string::npos);
      break;
    }
    if (ts == string::npos) {
      out.append(tool_call, i, string::npos);
      break;
    }

    // A leaked marker: drop it through its close.  The removal never reaches
    // past the next opener, so an unterminated marker -- or one whose partner
    // sits in a following value -- stops at the opener instead of eating the
    // parameter that comes after it.
    out.append(tool_call, i, ts - i);
    size_t te = ahead(cur_tclose, think_close, ts + think_open.size());
    if (te == string::npos) {
      i = tool_call.size();
    } else {
      size_t stop = te + think_close.size();
      i = (ps != string::npos && stop > ps) ? ps : stop;
    }
  }
  tool_call.swap(out);
}

ToolExecutor::Result ToolExecutor::execute(
  SessionState& state,
  string& generated_text,
  const string& full_generated,
  size_t tool_start,
  size_t tool_end,
  bool was_mid_tool_call,
  function<vector<llama_token>(string)> tokenize,
  function<bool(const vector<llama_token>&)> feed_tokens,
  llama_context* ctx,
  int& n_past,
  const llama_context_params& cparams,
  int& g_auto_continue_depth,
  int max_auto_continue
  ) {
  Result result;

  // When resuming from a mid-tool-call interrupt, prepend the saved partial text
  // so the extracted tool_call contains the complete call including FUNC_START.
  string full_gen = full_generated;
  if (!state.partial_tool_text.empty()) {
    full_gen = state.partial_tool_text + full_gen;
    state.partial_tool_text.clear();
    // tool_end was found within generated_text, but full_gen now has
    // state.partial_tool_text prepended. Adjust tool_end to be relative to full_gen.
    // Re-search for FUNC_END in full_gen starting from tool_start to get the correct offset.
    // On resume (tool_start==0), search from the actual FUNC_START position inside
    // state.partial_tool_text to avoid double-counting it (depth would go 1->2 and never return).
    size_t resume_search_from = was_mid_tool_call
      ? full_gen.find(FUNC_START)
      : tool_start;
    tool_end = find_tool_end_robust(full_gen, resume_search_from);
    if (tool_end != string::npos) {
      size_t exact_pos = full_gen.find(FUNC_END, resume_search_from);
      if (exact_pos == string::npos) {
        repair_malformed_tool_end(full_gen, tool_end);
        tool_end = full_gen.find(FUNC_END, resume_search_from);
      }
    }
  }

  string tool_call = full_gen.substr(tool_start, tool_end - tool_start + string(FUNC_END).length());

  string preamble = "";
  if (tool_start > 0) preamble = generated_text.substr(0, tool_start);

  vector<string> strip_tags_vec;
  // Strip full turn markers (user_start, assistant_start, turn_end).
  if (!g_model_tokens.user_turn_start.text.empty()) strip_tags_vec.push_back(g_model_tokens.user_turn_start.text);
  if (!g_model_tokens.assistant_turn_start.text.empty()) strip_tags_vec.push_back(g_model_tokens.assistant_turn_start.text);
  if (!g_model_tokens.turn_end.text.empty()) strip_tags_vec.push_back(g_model_tokens.turn_end.text);
  // Also strip individual base tokens (<|im_end|>, <|eot_id|>, etc.) that can
  // appear as spurious EOGs embedded inside tool-call tags and attributes.
  collect_base_turn_tokens(strip_tags_vec);
  // A turn token is a structural marker, never whitespace: some templates
  // (e.g. Mistral) use a bare space as the assistant-turn-start (the
  // generation prompt), and stripping " " would delete every space in the
  // command.  Drop whitespace-only tokens so only real markers are stripped.
  strip_tags_vec.erase(std::remove_if(strip_tags_vec.begin(), strip_tags_vec.end(),
    [](const string& t) { return trim_chars(t, " \t\r\n").empty(); }),
    strip_tags_vec.end());
  strip_tags(tool_call, strip_tags_vec);

  // Thinking that leaked around the call is removed; thinking inside a
  // parameter value is content and stays.
  strip_leaked_think_blocks(tool_call);


  ToolResult tool_out;
  bool abort_auto = false;

  // Execute the tool.
  tool_out = execute_tool_call(tool_call, state);

  // Handle validation errors reported by the struct.
  // Policy: STRUCTURALLY broken calls (unknown tool, or a schema violation
  // such as a missing PARAM_END causing param bleed) get a correction
  // attempt -- the main loop rolls back via the slot checkpoint (or, when
  // the slot is stale after a non-lockstep MTP FUNC_START, re-decodes the
  // suffix from the newest prompt checkpoint -- never a full-context
  // re-decode), feeds the system prompt, lets the LLM generate a fix, then
  // injects the good tool call cleanly.  Feeding the abort message and
  // ejecting to the prompt happens only when this call's correction attempt
  // is already spent, or when the correction itself fails (step 8b in the
  // main loop).
  // A MINOR validation error -- the call is recognized and structurally
  // well-formed but missing a required parameter -- first gets one quick
  // self-fix chance: execute_tool_call set a targeted error (tool name +
  // missing params + the tool's full required set) and it is fed back as
  // an ordinary tool result so the model re-issues the call complete.
  // There is no broken call to roll back, and a precise message avoids the
  // theory-spewing a vague "invalid tool call" invites.  Only when the
  // model's next tool call in this chain is AGAIN a minor validation
  // error does the call revert to the correction cycle above (or eject to
  // the prompt when that attempt is already spent).  A call at or above
  // LIM_CORRECTION_THRESHOLD skips the self-fix chance -- see `promoted` below.
  bool structural_failure = !tool_out.recognized || tool_out.malformed_schema;
  bool minor_failure = !structural_failure && !tool_out.params_valid;

  // A rejection whose payload clears LIM_CORRECTION_THRESHOLD joins the correction
  // cycle although its structure is sound.  Re-issuing the payload costs a full
  // regeneration on either path, so what decides is what the context keeps: the
  // short-cut banks the malformed call beside the corrected one -- two copies of
  // the file, and the broken shape left in place for the model to imitate -- while
  // the cycle rolls the bad copy back and injects a clean call.  Promotion also
  // needs room for the feed the cycle spends (diagnosis + base prompt): without it
  // handle_tool_correction could only eject, trading a recoverable rejection for a
  // dead turn.
  bool promoted = minor_failure && tool_call.size() >= correction_threshold &&
    n_past + (int)build_tool_result_turn(ctx, build_tool_correction_message(tool_out.content)).size() < (int)cparams.n_ctx;
  if (promoted) minor_failure = false;

  // Carry the diagnosis for the correction cycle: a structural or promoted
  // failure returns below without feeding a tool result, so this content is
  // otherwise never seen by the model -- it would get a generic guess instead of
  // what detection found.
  if ((structural_failure || promoted) && !tool_out.content.empty()) {
    state.tool_correction_note = tool_out.content;
  }

  if (structural_failure || promoted || minor_failure) {
    // A structural or promoted failure moves past any pending minor-error self-fix
    // chance (the model's reply was not a completed re-issue): clear the latch so
    // a later minor error in this chain gets a fresh chance.
    if (structural_failure || promoted) state.minor_tool_error_self_fix_used = false;

    if (is_debug) {
      // Show the raw tool call for diagnosis.
      diag("  Raw tool_call: " + tool_call, "\033[2;90m");
      diag("  Parsed tool name: \"" + tool_out.parsed_tool_name + "\"", "\033[2;90m");
      if (!tool_out.recognized) {
        diag("  Reason: Unknown tool name. Known tools: read_files, search_file, write_file, edit_file, exec_shell, web_search.", "\033[2;90m");
      }
    }

    if (minor_failure && !state.minor_tool_error_self_fix_used) {
      // One quick self-fix chance: do NOT correct -- fall through and
      // feed the targeted error below as an ordinary tool result so
      // the model re-issues the call complete.
      state.minor_tool_error_self_fix_used = true;
      // Say what was actually wrong: a broken delimiter is not a missing
      // parameter, and this line is the operator's only view of the rejection.
      diag("System: " + (tool_out.display.empty() ? string("invalid tool call") : tool_out.display) +
           "; giving the model one chance to re-issue the call.", "\033[1;33m");
    } else if (!state.correction_attempted_this_turn) {
      // Attempt tool-call correction: the main loop rolls back via the
      // slot checkpoint (or the prompt-anchor suffix re-decode when the
      // slot is stale after a non-lockstep MTP FUNC_START), feeds the
      // full system prompt, lets the LLM generate a fix, then injects
      // the good tool call cleanly.
      diag("System: Invalid tool call. Attempting correction.", "\033[1;33m");
      state.correction_attempted_this_turn = true;
      result.needs_correction = true;
    } else {
      // A correction was already attempted for this call: feed the
      // abort message and eject to the prompt.
      diag("System: Invalid tool call. Ejecting to prompt.", "\033[1;31m");
      abort_auto = true;
    }
  } else {
    // No validation error: the model moved on, so any pending
    // minor-error self-fix chance is resolved and a later minor error
    // in this chain starts with a fresh chance.
    state.minor_tool_error_self_fix_used = false;
    // A call that executed is proof the model is issuing them correctly again:
    // clear the auto-scold budget with it, so a later sloppiness in this chain is
    // pushed back on rather than absorbed by an old debt.
    state.auto_sloppy_used = false;
    if (stop_generation) {
      diag("Tool Interrupted by User", "\033[31m");
      stop_generation = 0;
      state.reincarnate_mode = false;
    }
  }

  // Feed the malformed-call abort message as a tool result (shared by the
  // mid-chain abort and the final no-continue abort paths).
  auto feed_abort = [&]() {
    string abort_msg = "System Error: You are generating malformed tool calls. Your tool-call schema is incorrect. Stop and carefully review the required format. Do NOT wrap tool calls in markdown code blocks or other formatting.";
    vector<llama_token> abort_tokens = build_tool_result_turn(ctx, abort_msg);
    // build_tool_result_turn wraps: user_start + "[Tool Result]\n" + msg + turn_end + "\n" + assistant_start
    if (n_past + (int)abort_tokens.size() < (int)cparams.n_ctx) {
      feed_tokens(abort_tokens);

      // Log abort tool result tokens to token_log when debug is enabled
      log_tokens("FEED TOOL_RESULT", abort_tokens, ctx);
    }
  };

  if (!abort_auto) {
    // If correction is needed, return immediately without feeding any tool
    // result tokens.  The main loop will handle the correction cycle: feed
    // the system prompt reminder, generate once, parse for a valid tool call,
    // then roll back and inject cleanly.
    if (result.needs_correction) {
      state.auto_continue = false;
      return result;
    }
    // Edge-newline corrections (high_attention) are fed as a plain user
    // turn -- the operator channel, which converges in ~1 retry vs 2-3 for
    // the [Tool Result] channel (toolCallAnalysis.md decision 4).
    bool operator_turn = tool_out.high_attention;

    if (is_debug) {
      console(operator_turn ? "\n\033[91m[Operator]\033[0m\n" : "\n\033[92m[Tool Result]\033[0m\n");
      string result_to_print = operator_turn ? tool_out.content : tool_out.display;
      // Strip terminal control characters from tool output (issue 9) so
      // injected content cannot emit ANSI/OSC sequences to the terminal.
      result_to_print = terminal_safe(result_to_print);
      static constexpr size_t STDOUT_TRUNCATE_LIMIT = 500;
      if (should_output_to_stdout() && result_to_print.length() > STDOUT_TRUNCATE_LIMIT) {
        size_t original_len = result_to_print.length();
        result_to_print = result_to_print.substr(0, STDOUT_TRUNCATE_LIMIT) + "\n  ... (truncated, " + std::to_string(original_len) + " chars total -- see browser for full output)\n";
      }
      size_t p = 0;
      while ((p = result_to_print.find('\n')) != string::npos) {
        string line = result_to_print.substr(0, p);
        result_to_print.erase(0, p + 1);
        console("  ", line.c_str(), "\n");
      }
      if (!result_to_print.empty()) console("  ", result_to_print.c_str(), "\n");
    }

    string display_for_browser = tool_out.display;

    if (!display_for_browser.empty()) {
      string safe_result = html_escape(display_for_browser);
      string result_html = "\n\n<div class='tool-result'><pre><code>" + safe_result + "</code></pre></div>\n\n";
      stream_html(result_html);
    }
    consoleFlush();

    // Log to chat_log with structured label.
    // Operator corrections are always logged -- including exec_shell, whose
    // normal results stream to chat_log in filesystem.cc and are skipped
    // here to avoid duplication (a rejected command streamed nothing).
    if (operator_turn) {
      if (!tool_out.content.empty()) {
        chat_log << "=== OPERATOR ===\n" << tool_out.content << "\n\n";
        chat_log.flush();
      }
    } else if (tool_out.parsed_tool_name != "exec_shell") {
      string logged = tool_out.content;
      // For web_search, log query + snippets but skip full page content
      if (logged.find("Search Results for:") == 0) {
        string filtered;
        size_t i = 0;
        while (i < logged.size()) {
          size_t page_content = logged.find("Page Content: ", i);
          if (page_content != string::npos && page_content + 14 < logged.size()) {
            filtered += logged.substr(i, page_content - i);
            size_t j = page_content + 14;
            bool past_blank = false;
            while (j < logged.size()) {
              if (logged[j] == '\n') {
                if (past_blank) break;
                past_blank = true;
              } else {
                past_blank = false;
              }
              j++;
            }
            filtered += "[Page Content omitted from log]\n";
            i = j;
          } else {
            filtered += logged.substr(i);
            break;
          }
        }
        logged = filtered;
      }
      if (!logged.empty()) {
        chat_log << "=== TOOL_RESULT ===\n" << logged << "\n\n";
        chat_log.flush();
      }
    }
    generated_text = "";

    // Build the feedback turn as a string, then tokenize in one pass.
    // Operator corrections skip the [Tool Result] prefix: a plain user turn
    // commands scolding-level attention (decision 4). build_user_assistant
    // _turn_text and build_tool_result_turn_text differ only by that prefix,
    // so the non-operator path is byte-identical to before.
    vector<llama_token> t_tokens;
    {
      // Escape reserved tokens per the contract (SYSTEM -> LLM direction),
      // then tokenize with parse_special=false on the content so any other
      // special tokens in tool output are plain text, not control tokens.
      string safe_content = tool_out.content;
      escape_parameter_tags(safe_content);
      escape_turn_tags(safe_content);
      t_tokens = build_user_turn_safe(ctx, safe_content, !operator_turn);
    }
    // If the result doesn't fit in the remaining context, replace it with a
    // compact error so the LLM can adapt (narrow the request, paginate, or
    // proceed without it) instead of ejecting to prompt.  Nothing has been fed
    // yet, so the KV cache is clean and no rollback is needed.  The full output
    // was already shown to the user in the browser/chat log above.
    if (n_past + (int)t_tokens.size() >= (int)cparams.n_ctx) {
      double pct = (double)n_past / cparams.n_ctx * 100.0;
      char buf[32];
      snprintf(buf, sizeof(buf), "%.1f%%", pct);
      diag("Tool result too large to fit in context (" + std::to_string(t_tokens.size()) + " tokens needed, " + std::to_string(cparams.n_ctx - n_past) + " available). Context usage: " + string(buf) + ". Reporting error to LLM.", "\033[1;33m");

      string too_large_content = "System Error: Tool output too large to fit in remaining context (" + std::to_string(t_tokens.size()) + " tokens needed, " + std::to_string(cparams.n_ctx - n_past) + " available). It was discarded. Request a smaller output (e.g., a line range, head/tail, or a narrower query) or proceed without it.";
      t_tokens = build_user_turn_safe(ctx, too_large_content, true);
    }
    if (!feed_tokens(t_tokens)) {
      abort_auto = true;
    } else {
      // Log tool result tokens to token_log when debug is enabled
      log_tokens(operator_turn ? "FEED OPERATOR" : "FEED TOOL_RESULT", t_tokens, ctx);

      g_auto_continue_depth++;
      if (g_auto_continue_depth > max_auto_continue) {
        diag("System: Max auto-continue depth reached (" + std::to_string(g_auto_continue_depth) + "/" + std::to_string(max_auto_continue) + "). LLM may be stuck in a loop. Ejecting to prompt.", "\033[1;31m");
        state.auto_continue = false;
      } else {
        diag_speed(n_past, cparams.n_ctx, state.last_t_count, state.last_elapsed, state.last_decode_time);
        state.auto_continue = true;
        result.should_auto_continue = true;
        return result;
      }
    }

    if (abort_auto) {
      state.auto_continue = false;
      generated_text = "";

      feed_abort();
    }
  } else {
    state.auto_continue = false;
    generated_text = "";

    feed_abort();
  }

  return result;
}

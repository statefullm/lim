#ifndef TOOLS_H
#define TOOLS_H

#include <string>
#include <vector>
#include <set>
#include <map>

extern const std::string PATH_NEWLINE_ERROR;
extern const std::string PATHS_NEWLINE_ERROR;

struct ToolResult {
  std::string content;          // Text sent to the LLM as feedback
  std::string display;          // Short summary shown in console/browser
  bool is_error = false;   // Whether the tool call failed
  bool is_expected_error = false;  // Whether failure is expected (e.g., edit mismatch)
  bool is_mutating = false;  // Whether the tool modifies files
  bool recognized = true;  // Whether the tool name was recognized
  bool params_valid = true;  // Whether required parameters are present
  bool malformed_schema = false;  // Structural issue in the tool-call schema (e.g., missing PARAM_END causing param bleed)
  bool path_inferred = false;  // Path was auto-inferred from preceding search_file (never counts as malformed)
  bool high_attention = false;  // Edge-newline correction: feed as a plain user turn (operator channel), not [Tool Result]
  std::string parsed_tool_name; // The tool name as extracted from the function tag (for diagnostics)
};

#include "session.h"

bool param_has_newline(const std::string& s);
ToolResult execute_tool_call(const std::string& tool_call, SessionState& state);
// Diagnosis for text written in the native protocol (an angle-bracketed
// parameter closer with no PARAM_START anywhere): the message body, or empty
// when the text is not that shape.  Shared by the executor and the correction
// cycle so both name the same defect.
std::string native_protocol_error(const std::string& text);
// Lightweight validation: check that a raw tool call matches the schema --
// a recognized name and all required params.
// Does NOT execute the tool; returns true only if the call is structurally valid.
bool validate_tool_call(const std::string& tool_call);


#endif // TOOLS_H

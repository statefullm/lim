# LIM Reasoning Modes

One mode per reasoning-effort level the model recognizes: `xhigh`, `high`,
`low`, `off`. `mode <level>` writes `localprompt` and exports the sampling
that goes with it; the login hook restores both from `localprompt` on disk.

The level names and the effort sentence match the Qwen 4 chat template, which
emits `Reasoning effort is set to <level>.` in a leading system turn and
accepts exactly those four levels.

| Mode     | Effort sentence                | Sampling env  | Use for                     |
|----------|--------------------------------|---------------|-----------------------------|
| `xhigh`  | `Reasoning effort is set to xhigh.`  | `xhigh.env`  | Hard problems, deep reasoning |
| `high`   | `Reasoning effort is set to high.`   | `high.env`   | Default; normal coding      |
| `low`    | `Reasoning effort is set to low.`    | `low.env`    | Simple tasks, fast answers  |
| `off`    | `Reasoning effort is set to off.`    | `off.env`    | No reasoning; direct answer |

`localprompt` is the single source of truth: its first line is the effort
sentence the model reads, and the hook derives the mode from it rather than
tracking the mode separately.

Assumes `LIM_CONFIG_DIR` is exported in `~/.bashrc` (default
`~/.config/lim`), **before** `~/.bashrc.d` is sourced: the hook derives the
mode at source time, so exporting it later leaves the hook reading the
default directory and silently restoring nothing. All files below go in
`$LIM_CONFIG_DIR` unless stated otherwise.

---

## 1. The two prompt pieces

**The effort sentence** -- generated, not stored. `mode <level>` writes
`Reasoning effort is set to <level>.` as the first line of `localprompt`.
There are no fragment files: the sentence follows the template exactly, so
keeping it in a file could only let the file drift from the level it names.

**`gpu`** -- your persistent rules, appended after the effort sentence. Content
and name are yours; this example includes an important GPU usage rule:

```
**CRITICAL RULE**
NEVER LAUNCH A TASK ON THE DISCRETE GPU, WHICH IS DEDICATED TO YOUR SESSION: ASK THE USER. NEVER KILL GPU processes!

Always follow the DRY principle when coding: avoid duplicate code.
Clean up dead code.
Keep your comments and commit messages concise.
Avoid past-issue narrative that only makes sense in the context of your session.
```

## 2. Per-mode env files

Each exports the mode's sampling plus `LIM_EFFORT`, which is how the binary
learns the level. Only `off` changes anything in the binary.

The two profiles are Qwen4's own recommended settings, which split on
thinking rather than on effort level: thinking mode for `xhigh`, `high`, and
`low`, and non-thinking mode for `off`. The card describes `low` as "fast
responses with minimal thinking", so it still thinks and keeps the thinking
profile. `top_k`, `min_p`, and `repetition_penalty` already match the
recommendation as LIM's defaults.

**`xhigh.env`**, **`high.env`**, **`low.env`** -- Qwen4's thinking mode:

```bash
export LIM_EFFORT=xhigh
export LIM_TEMPERATURE=1.0
export LIM_TOP_P=0.95
export LIM_PRESENCE_PENALTY=0.0
```

**`off.env`** -- Qwen4's non-thinking mode:

```bash
export LIM_EFFORT=off
export LIM_TEMPERATURE=0.7
export LIM_TOP_P=0.8
export LIM_PRESENCE_PENALTY=1.5
```

(Substitute the level name in `LIM_EFFORT` for each file.)

## 3. The `mode` command and login hook

Create the hook directory (if you don't have the `.bashrc.d` loop in
`~/.bashrc`, just add `. ~/.bashrc.d/lim` near the end of `.bashrc` instead):

```bash
mkdir -p ~/.bashrc.d
```

**`~/.bashrc.d/lim`**:

```bash
_LIM_MODES="xhigh high low off"

# The wording of the effort sentence, in one place.
_LIM_EFFORT_PREFIX="Reasoning effort is set to"

# The sentence for a level, as a plain string.  The hook compares whole lines
# against this rather than pattern-matching them, so the wording may contain
# any character -- nothing here is ever interpreted as a pattern.
_lim_effort_line() { printf '%s %s.\n' "$_LIM_EFFORT_PREFIX" "$1"; }

# The effort level named on localprompt's first line, or empty.
_lim_mode_from_prompt() {
    local line m
    IFS= read -r line < "$1" 2>/dev/null
    for m in $_LIM_MODES; do
        if [ "$line" = "$(_lim_effort_line "$m")" ]; then
            echo "$m"
            return 0
        fi
    done
    return 0
}

_lim_restore_mode() {
    local cfg="${LIM_CONFIG_DIR:-$HOME/.config/lim}"
    local lp="$cfg/localprompt"
    [ -f "$lp" ] || return 0

    local mode
    mode=$(_lim_mode_from_prompt "$lp")
    case " $_LIM_MODES " in
        *" $mode "*) ;;
        *) return 0 ;;
    esac

    [ -f "$cfg/$mode.env" ] || return 0
    . "$cfg/$mode.env"
    echo "Restoring $mode mode"
}

# Must run in the current shell to change this shell's environment, so it is
# a function rather than an executable script.
mode() {
    local cfg="${LIM_CONFIG_DIR:-$HOME/.config/lim}"
    local level="${1:-}"

    case " $_LIM_MODES " in
        *" $level "*) ;;
        *)
            echo "usage: mode {$_LIM_MODES}" >&2
            local current
            current=$(_lim_mode_from_prompt "$cfg/localprompt" 2>/dev/null)
            echo "current: ${current:-none}" >&2
            return 1
            ;;
    esac

    { _lim_effort_line "$level"; cat "$cfg/gpu"; } > "$cfg/localprompt"
    . "$cfg/$level.env"
    echo "$level mode"
}

# Only in real interactive sessions. LIM's exec_shell sources .bashrc on
# every command to inject the env, so without this guard the hook would run
# (and print) inside every LLM tool call. VS Code terminals
# (TERM_PROGRAM=vscode) are re-exec'd shells whose original shell already
# restored the mode: skip to avoid a duplicate banner.
if [ -t 1 ] && [ "${TERM_PROGRAM:-}" != "vscode" ]; then
    _lim_restore_mode
fi
```

The hook only sources the mode's `.env`; it never writes `localprompt`. Hand
edits are preserved and simply steer the next restore.

## Usage

Switch modes:

```bash
mode high
coder                            # your launch alias
```

`LIM_EFFORT` takes effect at process start, so change the mode and relaunch.

## The `off` mode

`off` does two things. It writes the effort sentence, like every other level,
and -- because `LIM_EFFORT=off` -- the binary appends an opened-and-closed
think block to the assistant prefill, so the model starts generation after a
closed block instead of opening one of its own. That mirrors what the native
template does in its generation prompt.

Save files record token sequences, so a session saved with reasoning on and
restored with `off` would mix the two layouts: switch modes before starting a
session rather than mid-conversation.

---

## Caveat

If you hand-edit the effort line in `localprompt`, the sampling env will not
follow until the next login (or until you source the matching `.env`). The
mode is derived from that line, so keep it exactly
`Reasoning effort is set to <level>.`

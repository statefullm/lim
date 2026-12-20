# LIM Reasoning Modes

Qwen 4 recognizes four reasoning-effort levels: `xhigh`, `high`, `low`, and
`off`. Set `LIM_EFFORT` to one of them; the launcher derives `LIM_REASONING`,
the sentence LIM prepends to the system prompt, so the wording is yours to
reword. At `off` LIM also closes the think block in the assistant prefill, so
the model starts generation after a closed one.

| Level | Use for |
|---|---|
| `xhigh` | Hard problems, deep reasoning |
| `high` | Default; normal coding |
| `low` | Simple tasks, fast answers |
| `off` | No reasoning, direct answer |

## Usage

Set `LIM_EFFORT` in `~/.bashrc` (Setup below) and launch through `_lim`, so a
new level applies at the next launch. Any individual sampling variable can
still be overridden for one run, for example `LIM_TEMPERATURE=0.7 coder`.

Switch levels before launching rather than mid-conversation: save files record
the tokens already in context.

## Sampling

The level also names the file holding its sampling defaults,
`$LIM_CONFIG_DIR/<level>.env`. The profiles are Qwen 4's own recommended ones,
which split on thinking rather than on effort level. Every value
there is a default -- a variable you have already exported overrides.

## Setup

Add these lines to `~/.bashrc`, after `LIM_CONFIG_DIR` is exported:

```bash
export LIM_EFFORT=high

# Run lim with the current effort level's sentence and sampling defaults, and
# report the level.  The subshell keeps the defaults out of this session, so
# each launch resolves them afresh from $LIM_EFFORT and any variable you
# exported still wins.
_lim() {
    ( export LIM_REASONING="Reasoning effort is set to $LIM_EFFORT."
      . "$LIM_CONFIG_DIR/$LIM_EFFORT.env"
      echo "Reasoning effort: $LIM_EFFORT"
      lim "$@" )
}
```

Launch through `_lim`, as the aliases do, so a level's defaults reach LIM
without leaking into your session:

```bash
alias coder="LIM_CTX=320000 _lim ~/models/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"
```

Running `lim` directly reads no level file; it uses whatever your
environment already exports.

Create one file per level in `$LIM_CONFIG_DIR`. **`xhigh.env`** and
**`high.env`**, both with a repetition penalty for long reasoning chains:

```bash
export LIM_TEMPERATURE="${LIM_TEMPERATURE:-1.0}"
export LIM_TOP_P="${LIM_TOP_P:-0.95}"
export LIM_PRESENCE_PENALTY="${LIM_PRESENCE_PENALTY:-0.0}"
export LIM_REPETITION_PENALTY="${LIM_REPETITION_PENALTY:-1.05}"
```

**`low.env`** is the same minus the repetition penalty:

```bash
export LIM_TEMPERATURE="${LIM_TEMPERATURE:-1.0}"
export LIM_TOP_P="${LIM_TOP_P:-0.95}"
export LIM_PRESENCE_PENALTY="${LIM_PRESENCE_PENALTY:-0.0}"
```

**`off.env`**:

```bash
export LIM_TEMPERATURE="${LIM_TEMPERATURE:-0.7}"
export LIM_TOP_P="${LIM_TOP_P:-0.8}"
export LIM_PRESENCE_PENALTY="${LIM_PRESENCE_PENALTY:-1.5}"
```

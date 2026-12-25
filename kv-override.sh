#!/bin/bash
# kv-override.sh - list a GGUF's scalar metadata and build the --override-kv string
#
# llama.cpp reads hyperparameters from the GGUF metadata; --override-kv replaces
# one at load time, no retraining/re-convert. Example: Qwen4-35B-A3B routes 8 of
# 256 experts (expert_used_count), Inkling reuses its layers loop.count times.
# Values must keep their type (int/float/bool/str); array keys cannot be overridden.
#
# Usage:
#   kv-override.sh <model.gguf | alias>                  interactive pick (fzf --multi)
#   kv-override.sh <model> key=value [key=value ...]    direct, prints the override
#   kv-override.sh <model> --list                       list overridable keys
#
# Output (stdout):  --override-kv key=int:16,key2=float:1.5
# Paste it into the model line (field 3 of llm_models.txt) or pass it to llama-server.
# llama.cpp keeps the first value it sees for a key: keep one --override-kv per key.
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

usage() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

# --- resolve the model path (file or alias from $BASE_DIR/config/llm_models.txt) ---
resolve_model() {
    local arg="$1"
    if [ -f "$arg" ]; then printf '%s' "$arg"; return 0; fi
    local cfg="${HOME}/mykysw/config/llm_models.txt"
    if [ -f "$cfg" ]; then
        local line
        line=$(awk -F'|' -v a="$arg" '$1 == a { print $2; exit }' "$cfg")
        [ -z "$line" ] && line=$(awk -F'|' -v a="$arg" 'tolower($1) ~ tolower(a) { print $2; exit }' "$cfg")
        if [ -n "$line" ] && [ -f "$line" ]; then printf '%s' "$line"; return 0; fi
    fi
    echo "kv-override: no such model file or alias: $arg" >&2
    return 1
}

# --- locate gguf-py (bundled with the llama.cpp checkout) ---
find_gguf_py() {
    local c
    for c in "${GGUF_PY:-}" \
             "${HOME}/mykysw/llama.cpp-mainline/gguf-py" \
             $(ls -d "${HOME}"/mykysw/llama.cpp-*/gguf-py 2>/dev/null) \
             "${LLAMA_DIR:-/nonexistent}/gguf-py"; do
        [ -n "$c" ] && [ -d "$c/gguf" ] && { printf '%s' "$c"; return 0; }
    done
    python3 -c 'import gguf' 2>/dev/null && { printf '%s' ""; return 0; }
    return 1
}

case "${1:-}" in ""|-h|--help) usage 0 ;; esac
MODEL=$(resolve_model "$1") || exit 1
[ -n "${MODEL:-}" ] || usage 1
shift
GGUF_PY=$(find_gguf_py) || { echo "kv-override: gguf-py not found (set GGUF_PY or pip install gguf)" >&2; exit 1; }

# The python side prints   key<TAB>type<TAB>value  lines (type: int|float|bool|str).
# Mode "list" -> all values; "type KEY" -> one line "type<TAB>value" for a key.
py_meta() {
    python3 - "$GGUF_PY" "$MODEL" "$@" <<'PY'
import sys
gguf_py, model, mode = sys.argv[1], sys.argv[2], sys.argv[3]
if gguf_py:
    sys.path.insert(0, gguf_py)
from gguf import GGUFReader, GGUFValueType

r = GGUFReader(model)
SCALAR = {GGUFValueType.INT8, GGUFValueType.INT16, GGUFValueType.INT32, GGUFValueType.INT64,
          GGUFValueType.UINT8, GGUFValueType.UINT16, GGUFValueType.UINT32, GGUFValueType.UINT64,
          GGUFValueType.FLOAT32, GGUFValueType.FLOAT64, GGUFValueType.BOOL, GGUFValueType.STRING}

def otype(t):
    if t in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64): return "float"
    if t == GGUFValueType.BOOL: return "bool"
    if t == GGUFValueType.STRING: return "str"
    return "int"

def fmt(v, t, raw=None):
    if t == "float": return format(float(v), ".7g" if raw == GGUFValueType.FLOAT32 else ".10g")
    if t == "bool": return "true" if bool(v) else "false"
    return str(v)

skip_prefix = ("tokenizer.", "GGUF.", "quantize.")

def rows():
    arch = None
    f = r.fields.get("general.architecture")
    if f is not None:
        try: arch = str(f.contents())
        except Exception: arch = None
    out = []
    for k, fld in r.fields.items():
        if k.startswith(skip_prefix): continue
        t0 = fld.types[0] if fld.types else None
        if t0 not in SCALAR: continue
        try: v = fld.contents()
        except Exception: continue
        out.append((k, otype(t0), fmt(v, otype(t0), t0)))
    # model keys first (arch.* first), general.* last
    out.sort(key=lambda x: (x[0].startswith("general."), not (arch and x[0].startswith(arch + ".")), x[0]))
    return out

if mode == "list":
    for k, t, v in rows():
        print(f"{k}\t{t}\t{v}")
elif mode == "type":
    key = sys.argv[4]
    for k, t, v in rows():
        if k == key:
            print(f"{t}\t{v}")
            break
    else:
        sys.exit(1)
PY
}

# --- direct mode: key=value args -> build the string ---
if [ $# -gt 0 ] && [ "$1" != "--list" ]; then
    parts=()
    for kv in "$@"; do
        case "$kv" in
            *=*) ;;
            *) echo "kv-override: expected key=value, got '$kv'" >&2; exit 1 ;;
        esac
        key="${kv%%=*}"; val="${kv#*=}"
        meta=$(py_meta type "$key") || { echo "kv-override: '$key' is not a scalar metadata key of $(basename "$MODEL") (try --list)" >&2; exit 1; }
        t="${meta%%$'\t'*}"; cur="${meta#*$'\t'}"
        case "$t" in
            int)   [[ "$val" =~ ^-?[0-9]+$ ]] || { echo "kv-override: $key expects int, got '$val'" >&2; exit 1; } ;;
            float) [[ "$val" =~ ^-?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || { echo "kv-override: $key expects float, got '$val'" >&2; exit 1; } ;;
            bool)  case "${val,,}" in true|false|1|0|on|off|yes|no) val=$(case "${val,,}" in true|1|on|yes) echo true;; *) echo false;; esac) ;; *) echo "kv-override: $key expects bool, got '$val'" >&2; exit 1 ;; esac ;;
            str)   case "$val" in *,*) echo "kv-override: str values cannot contain ',' (--override-kv is comma separated)" >&2; exit 1 ;; esac ;;
        esac
        [ "$val" = "$cur" ] && echo "kv-override: $key unchanged ($cur)" >&2
        parts+=("${key}=${t}:${val}")
    done
    printf '%s\n' "--override-kv $(IFS=,; echo "${parts[*]}")"
    exit 0
fi

# --- list or interactive pick ---
mapfile -t lines < <(py_meta list)
[ "${#lines[@]}" -gt 0 ] || { echo "kv-override: no scalar metadata keys in $(basename "$MODEL")" >&2; exit 1; }

if [ "${1:-}" = "--list" ]; then
    printf '%s\n' "${lines[@]}" | awk -F'\t' '{ printf "%-52s %-6s %s\n", $1, $2, $3 }'
    exit 0
fi

# interactive: fzf --multi on "key  type  value" rows, then ask a new value per key
menu=$(printf '%s\n' "${lines[@]}" | awk -F'\t' '{ printf "%-52s %-6s %s\n", $1, $2, $3 }')
if command -v fzf >/dev/null 2>&1; then
    sel=$(printf '%s\n' "$menu" | fzf --multi --prompt="override key(s) (TAB marks) > " --header="$(basename "$MODEL") - ${#lines[@]} scalar keys - TAB select, ENTER confirm") || exit 0
else
    printf '%s\n' "$menu" >&2
    echo "kv-override: pick key number(s), space separated:" >&2
    read -r -a idx
    sel=""
    n=1
    while IFS= read -r l; do
        for i in "${idx[@]}"; do [ "$i" = "$n" ] && sel+="$l"$'\n'; done
        n=$((n + 1))
    done <<< "$menu"
fi
[ -n "$sel" ] || exit 0

parts=()
while IFS= read -r row <&3; do
    [ -n "$row" ] || continue
    key=$(awk '{print $1}' <<< "$row")
    t=$(printf '%s\n' "${lines[@]}" | awk -F'\t' -v k="$key" '$1 == k { print $2; exit }')
    cur=$(printf '%s\n' "${lines[@]}" | awk -F'\t' -v k="$key" '$1 == k { print $3; exit }')
    printf 'new value for %s (%s) [%s]: ' "$key" "$t" "$cur" >&2
    read -r val
    val="${val:-$cur}"
    case "$t" in
        int)   [[ "$val" =~ ^-?[0-9]+$ ]] || { echo "kv-override: skip $key (int expected)" >&2; continue; } ;;
        float) [[ "$val" =~ ^-?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || { echo "kv-override: skip $key (float expected)" >&2; continue; } ;;
        bool)  case "${val,,}" in true|false|1|0|on|off|yes|no) val=$(case "${val,,}" in true|1|on|yes) echo true;; *) echo false;; esac) ;; *) echo "kv-override: skip $key (bool expected)" >&2; continue ;; esac ;;
        str)   case "$val" in *,*) echo "kv-override: skip $key (str cannot contain ',')" >&2; continue ;; esac ;;
    esac
    [ "$val" = "$cur" ] && { echo "kv-override: $key unchanged" >&2; continue; }
    parts+=("${key}=${t}:${val}")
done 3<<< "$sel"

[ "${#parts[@]}" -gt 0 ] || { echo "kv-override: nothing changed" >&2; exit 1; }
printf '%s\n' "--override-kv $(IFS=,; echo "${parts[*]}")"

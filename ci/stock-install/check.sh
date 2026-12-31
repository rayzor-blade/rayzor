#!/usr/bin/env bash
# A release binary on its own, with no haxe-std anywhere above it or above the
# working directory, must still run a program that builds a Map.
# usage: check.sh PATH_TO_RAYZOR
set -euo pipefail

binary=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/bin" "$scratch/work" "$scratch/home"
cp "$binary" "$scratch/bin/rayzor"
cat > "$scratch/work/Main.hx" <<'HX'
class Main {
  static function main() {
    var m = new Map<String, Int>();
    m.set("a", 2);
    m.set("b", 3);
    trace(m.exists("a"), m.exists("z"), m.get("a") + m.get("b"));
  }
}
HX

cd "$scratch/work"
for pass in first second; do
  out=$(env -u RAYZOR_STD_PATH HOME="$scratch/home" USERPROFILE="$scratch/home" \
    "$scratch/bin/rayzor" run --no-cache Main.hx 2>&1) || { echo "$pass run failed:"; echo "$out"; exit 1; }
  case "$out" in
    *"true,false,5"*) ;;
    *) echo "$pass run printed the wrong thing:"; echo "$out"; exit 1 ;;
  esac
done
echo "stock install ok"

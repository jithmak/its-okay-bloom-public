#!/bin/bash
# Sends scripts/ae_look.jsx to After Effects 2026 (open, with an empty project) and saves OUT/look.aep.
#   scripts/ae_look.sh FIRST_PICTURE OUT_FOLDER FRAMES SKIP
# After Effects cannot answer with text, so its notes are read back from the saved project.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$2"; J="$2/look.jsx"; rm -f "$2/look.aep"
sed -e "s#@SRC@#$1#;s#@OUT@#$2#;s#@FRAMES@#$3#;s#@SKIP@#$4#" "$HERE/ae_look.jsx" > "$J"
osascript - "$J" >/dev/null <<'S'
on run a
  set t to read (POSIX file (item 1 of a)) as «class utf8»
  with timeout of 90 seconds
    tell application "Adobe After Effects 2026" to DoScript t
  end timeout
end run
S
python3 - "$2/look.aep" <<'P'
import re, sys
print(re.search(rb"LOGSTART(.*?)LOGEND", open(sys.argv[1], "rb").read(), re.S).group(1).decode(errors="replace"))
P

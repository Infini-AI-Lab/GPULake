#!/bin/bash
# Publish a casting run's library as the current cast library for film runs:
#   publish_library.sh NAME   -> ~/astra-native/library/NAME (hard-linked copy of runs/NAME/work/library, read-only)
#                                and ~/astra-native/library/current -> NAME
# Film runs started afterwards mount library/current at /library (read-only); running films keep theirs.
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd); NAME=$1
SRC=$HERE/runs/$NAME/work/library; DST=$HERE/library/$NAME
[ -f $SRC/manifest.json ] || { echo "no $SRC/manifest.json"; exit 1; }
python3 -c "import json,sys; json.load(open(sys.argv[1]))" $SRC/manifest.json
mkdir -p $HERE/library
[ -e $DST ] && { echo "$DST exists"; exit 1; }
cp -al $SRC $DST            # hard links: no extra disk
chmod -R a-w $DST
ln -sfn $NAME $HERE/library/current
echo "published $DST ($(du -sh $DST | cut -f1)); library/current -> $NAME"

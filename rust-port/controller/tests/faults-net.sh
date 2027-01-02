#!/bin/sh
# faults-net.sh FOLDER   beside the container of faults.mjs, in its network, with NET_ADMIN. Runs the scripts that faults.mjs puts into FOLDER.
ip link set lo mtu 1500 # with loopback's 64 KiB packets, TCP's first windows hold two of them
touch "$1/up"
while :; do
  for f in "$1"/*.req; do
    [ -e "$f" ] || continue
    sh -e "$f" > "$f.out" 2>&1 && mv "$f" "$f.done" || mv "$f" "$f.failed"
  done
  sleep 0.05
done

#!/usr/bin/env bash
# Lab only. Shape loopback inside a container's OWN network namespace, then run
# a command. Never run this on a host. Needs NET_ADMIN and --network none.
# RTT in ms, UP and DOWN in Mb/s (coordinator to remote site, and back).
set -euo pipefail
[[ -f /.dockerenv && "$(ls /sys/class/net)" == lo ]] || { echo 'isolated container only' >&2; exit 1; }
port=${MOENET_LAB_PORT:?Set MOENET_LAB_PORT to the simulator port}
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" -le 65535 ]] || { echo 'Invalid lab port' >&2; exit 1; }
half=$(awk "BEGIN{print ${RTT:-42}/2}")
ip link set lo mtu 1500
tc qdisc add dev lo root handle 1: prio bands 4 priomap 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3
tc qdisc add dev lo parent 1:1 handle 10: netem delay ${half}ms rate ${UP:-265}mbit limit 100000
tc qdisc add dev lo parent 1:2 handle 20: netem delay ${half}ms rate ${DOWN:-265}mbit limit 100000
tc filter add dev lo parent 1: protocol ip u32 match ip dport $port 0xffff flowid 1:1
tc filter add dev lo parent 1: protocol ip u32 match ip sport $port 0xffff flowid 1:2
exec "$@"

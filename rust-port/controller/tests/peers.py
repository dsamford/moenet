#!/usr/bin/env python3
"""Direct links with the real program: workers in homes behind simulated routers, and a coordinator on a simulated internet.

  a - natA [- cgA] - inet - [cgB -] natB - b        c, the coordinator, also on inet

21 ms one way between any two of a, b and c, 265 Mbit/s up from each home. It changes network settings, so it only runs
inside a container without a network:

  docker run --rm --network none --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \\
    --security-opt systempaths=unconfined -v PROGRAM:/net:ro -v THIS_FOLDER:/t:ro IMAGE python3 -B /t/peers.py /net [CASE ...]

The image needs python3, iproute2, nftables and ethtool."""
import hashlib, os, re, signal, subprocess, sys, tempfile, time

assert os.path.exists('/.dockerenv') and set(os.listdir('/sys/class/net')) <= {'lo'}, 'isolated container only'
NET, ROOT = sys.argv[1], tempfile.mkdtemp()
# How a router maps a port: keep (the same), shift (another, the same for all destinations), random (new per destination).
# What it does with unexpected packets: drop, reset, or in (forwards port 7000 to the worker, as its owner chose).
TYPES = {'ordinary': [('keep', 'drop')], 'resetting': [('keep', 'reset')], 'remapped': [('shift', 'drop')], 'symmetric': [('random', 'drop')],
         'provider': [('keep', 'drop'), ('shift', 'drop')], 'forwarded': [('random', 'in')], 'ipv6': [('keep', 'drop')]}

def sh(c, **k): return subprocess.run(c, shell=True, check=True, **k)
def ns(n, c, **k): return sh(f'ip netns exec {n} {c}', **k)

def link(a, b, net, six):
    sh(f'ip link add {a}0 netns {a} type veth peer name i{a} netns {b}')
    for n, d, i in ((b, 'i' + a, 1), (a, a + '0', 2)):
        ns(n, f'ip addr add {net}.{i}/24 dev {d}')
        if six: ns(n, f'ip -6 addr add {six}::{i}/64 dev {d} nodad')
        ns(n, f'ip link set {d} up')
        ns(n, f'ethtool -K {d} tso off gso off gro off', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ns(a, f'ip route add default via {net}.1')
    if six: ns(a, f'ip -6 route add default via {six}::1')

def router(n, dev, mapping, unexpected, inside):
    t = ''
    table = ', '.join(f'{p} : {p + 20000}' for p in range(20000, 32000))
    post = {'keep': '', 'random': '', 'shift': f'oif {dev} tcp sport 20000-31999 masquerade to :tcp sport map {{ {table} }}\n'}[mapping]
    post += f'oif {dev} masquerade' + (' fully-random' if mapping == 'random' else '')
    t += f'table ip n {{ chain c_post {{ type nat hook postrouting priority 100;\n{post}\n}}\n'
    if unexpected == 'in': t += f'chain c_pre {{ type nat hook prerouting priority -100; iif {dev} tcp dport 7000 dnat to {inside}\n}}\n'
    t += '}\n'
    drop = {'drop': 'drop', 'in': 'tcp dport != 7000 drop', 'reset': 'meta l4proto tcp reject with tcp reset'}[unexpected]
    t += f'table inet f {{ chain c_fwd {{ type filter hook forward priority 0;\niif {dev} ct state new {drop}\n}}\n'
    t += f'chain c_in {{ type filter hook input priority 0; meta l4proto {{ 1, 58 }} accept\niif {dev} ct state new {drop.replace("tcp dport != 7000 ", "")}\n}}\n}}\n'
    ns(n, 'nft -f -', input=t.encode())

def world(ta, tb, one_home=False, third=False):
    sh('ip -all netns del; true', stderr=subprocess.DEVNULL)
    homes = (('A', ta, '198.51.100', 1),) + (() if one_home else (('B', tb, '192.0.2', 2),))
    for n in ['inet', 'c', 'a', 'b'] + ['nat' + h[0] for h in homes] + ['cg' + h[0] for h in homes if len(TYPES[h[1]]) > 1]:
        sh(f'ip netns add {n}'); ns(n, 'ip link set lo up')
        ns(n, 'sh -c "echo 1 > /proc/sys/net/ipv4/ip_forward; echo 1 > /proc/sys/net/ipv6/conf/all/forwarding"')
    link('c', 'inet', '203.0.113', '2001:db8:c')
    ns('inet', 'tc qdisc add dev ic root netem delay 21ms limit 100000')
    for x, t, public, i in homes:
        hops, nat, w = TYPES[t], 'nat' + x, x.lower()
        six = lambda s: s if t == 'ipv6' else None
        outer = nat
        if len(hops) > 1:
            outer = 'cg' + x
            link(outer, 'inet', public, None); link(nat, outer, f'100.64.{i}', None)
        else: link(nat, 'inet', public, six(f'2001:db8:{i}'))
        link(w, nat, f'192.168.{i}', six(f'2001:db8:{i}2'))
        if t == 'ipv6': ns('inet', f'ip -6 route add 2001:db8:{i}2::/64 via 2001:db8:{i}::2')
        router(nat, nat + '0', *hops[0], f'192.168.{i}.2')
        if len(hops) > 1: router(outer, outer + '0', *hops[1], '')
        ns(outer, f'tc qdisc add dev {outer}0 root tbf rate 265mbit burst 32kb limit 1500000')
        ns('inet', f'tc qdisc add dev i{outer} root netem delay 21ms limit 100000')
    if one_home: link('b', 'natA', '192.168.2', None)
    if third:
        sh('ip netns add d'); ns('d', 'ip link set lo up'); link('d', 'inet', '198.51.101', None)
        ns('inet', 'tc qdisc add dev id root netem delay 21ms limit 100000')
    if 'ipv6' in (ta, tb):
        # IPv6 without IPv4 between the homes, and neighbour discovery first.
        ns('inet', 'nft -f -', input=b'table ip f { chain x { type filter hook forward priority 0;\nip saddr 198.51.100.0/24 ip daddr 192.0.2.0/24 drop\nip saddr 192.0.2.0/24 ip daddr 198.51.100.0/24 drop\n}\n}\n')
        for w in 'ab': ns(w, 'ping -6 -c 2 -i 0.2 -W 3 2001:db8:c::2', stdout=subprocess.DEVNULL)

class Program:
    def __init__(self, where, name, *args):
        self.file = f'{ROOT}/{name}.log'
        self.p = subprocess.Popen(['ip', 'netns', 'exec', where, NET, *args], stdout=subprocess.DEVNULL, stderr=open(self.file, 'w'))
        running.append(self)
    def log(self): return open(self.file).read()
    def line(self, text, seconds=20, count=1):
        end = time.time() + seconds
        while time.time() < end:
            found = re.findall('(?m)^' + re.escape(text) + '(.*)$', self.log())
            if len(found) >= count: return found[count - 1]
            assert self.p.poll() is None, 'ended: ' + self.log()
            time.sleep(.02)
        raise AssertionError(f'missing {text!r} in {self.log()}')
    def stop(self, how=signal.SIGTERM):
        if self.p.poll() is None: self.p.send_signal(how)
        self.p.wait(20)

running, codes = [], {}
def tell(*args, **k): return ns('c', ' '.join([NET, *args[:1], '--state', f'{ROOT}/c', *args[1:]]), capture_output=True, text=True, **k).stdout.strip()

def enrol(w):
    pin = server.line('moenet_pin,')
    tell('enrol')
    j = Program(w, f'join-{w}', 'join', '--state', f'{ROOT}/{w}', '--server', '203.0.113.2:7443', '--pin', pin, '--name', w)
    codes[w] = j.line('moenet_code,')[:32]
    server.line('moenet_pending,' + codes[w])
    tell('approve', '--worker', codes[w]); assert j.p.wait(20) == 0, j.log()

def start_server():
    global server
    server = Program('c', 'serve', 'serve', '--state', f'{ROOT}/c', '--listen', '203.0.113.2:7443')
    server.line('moenet_listening,')

def start(ta, tb, options=(('--direct', 'internet'),) * 2, one_home=False, third=False):
    global server, workers
    for p in running: p.stop(signal.SIGKILL)
    running.clear()
    world(ta, tb, one_home, third); names = 'abd' if third else 'ab'
    start_server()
    for w in names:
        if w not in codes: enrol(w)
    sha = hashlib.sha256(open('/bin/true', 'rb').read()).hexdigest()
    workers = {w: Program(w, f'work-{w}', 'work', '--state', f'{ROOT}/{w}', '--exe', '/bin/true', '--exe-sha256', sha,
                          '--plan', '/bin/true', '--plan-sha256', sha, *o) for w, o in zip(names, options)}
    for w in names: server.line('moenet_connected,' + codes[w])
    time.sleep(.5)  # the connections for notes

ADDRESSES = ['198.51.100.', '192.0.2.', '192.168.', '100.64.', '198.51.101.', '2001:db8:1', '2001:db8:2']
def silent():
    """No worker writes any home's address, and the coordinator none beside its usual lines."""
    for p in running:
        text = p.log()
        if p is server: text = '\n'.join(l for l in text.splitlines() if not l.startswith(('moenet_closed', 'moenet_pending')))
        assert not any(a in text for a in ADDRESSES), text
        assert 'panicked' not in text, text

def direct(): return tell('direct', '--workers', f'{codes["a"]},{codes["b"]}')
def fingerprints():
    """Each owner sees the lasting fingerprint that the other one sees as the own."""
    for w, o in ('ab', 'ba'):
        own = re.findall('moenet_own_fingerprint,([0-9a-f]{64})\n', workers[w].log())
        seen = re.findall('moenet_neighbour,([0-9a-f]{64})', workers[o].log())
        assert len(own) == 1 and seen == own and own[0][:32] == codes[w], (own, seen)

def check(out, want):
    print('   ', out.split(' ', 2)[2], flush=True)
    assert (' direct, ' in out and 'test failed' not in out) == (want is True), out + ''.join(w.log() for w in workers.values())
    if want is not True: assert want in out, out
    silent()

def pairs(ta, tb, want):
    def case():
        start(ta, tb); check(direct(), want); fingerprints()
    return case

def one_home():
    start('ordinary', None, (('--direct', 'home'),) * 2, True); check(direct(), True)
def one_home_not_allowed():
    start('ordinary', None, (('--direct', 'home'), ('--direct', 'internet')), True); check(direct(), 'through the coordinator')
def named():
    start('symmetric', 'forwarded', (('--direct', 'internet'), ('--direct', 'internet', '--direct-address', '192.0.2.2:7000'))); check(direct(), True)
    start('forwarded', 'symmetric', (('--direct', 'internet', '--direct-address', '198.51.100.2:7000'), ('--direct', 'internet'))); check(direct(), True)
def private_name():
    """An owner can't send a neighbour into the neighbour's own network."""
    start('symmetric', 'symmetric', (('--direct', 'internet'), ('--direct', 'internet', '--direct-address', '192.168.1.1:7000')))
    ns('natA', 'nft -f -', input=b'table ip w { chain c_i { type filter hook input priority -5;\ntcp dport 7000 counter\n}\n}\n')
    check(direct(), 'through the coordinator')
    assert 'packets 0 ' in ns('natA', 'nft list table ip w', capture_output=True, text=True).stdout

WATCH = b'table ip w { chain c_f { type filter hook forward priority -5;\nip saddr 198.51.100.0/24 ip daddr 192.0.2.0/24 counter\nip saddr 192.0.2.0/24 ip daddr 198.51.100.0/24 counter\n}\n}\n'
def only_both():
    """Without the yes of both owners, no packet goes from one home to the other."""
    for o in (((), ('--direct', 'internet')), (('--direct', 'no'), ('--direct', 'no'))):
        start('ordinary', 'ordinary', o)
        ns('inet', 'nft -f -', input=WATCH)
        check(direct(), "owner hasn't allowed it")
        assert ns('inet', 'nft list table ip w', capture_output=True, text=True).stdout.count('packets 0 ') == 2

def missed():
    """The homes can't reach each other during the first meeting. The second finds new ports."""
    start('ordinary', 'remapped')
    ns('inet', 'nft -f -', input=WATCH.replace(b'counter', b'counter drop').replace(b'table ip w', b'table ip m'))
    p = subprocess.Popen(f'sleep 5; ip netns exec inet nft delete table ip m', shell=True)
    check(direct(), True); p.wait()

def again():
    """Several sessions in a row with the same programs."""
    start('ordinary', 'ordinary')
    for _ in range(3): check(direct(), True)

def three():
    """The worker in the middle has two links."""
    start('ordinary', 'provider', (('--direct', 'internet'),) * 3, third=True)
    lines = tell('direct', '--workers', f'{codes["a"]},{codes["d"]},{codes["b"]}').splitlines()
    assert len(lines) == 2, lines
    for l in lines: check(l, True)

def held(session='5' * 32, test=False, wait=True):
    """Starts a session by hand, so that its link stays."""
    code = f"""
import json, socket, struct, time
c = json.load(open('{ROOT}/c/enrolment-2/control.json'))
def call(body):
    s = socket.socket(socket.AF_UNIX); p = c['pipe']; s.connect('\\0' + p[1:] if p.startswith('@') else p)
    b = json.dumps(dict(token=c['token'], command='module', module='peers', body=body)).encode()
    s.sendall(struct.pack('>I', len(b)) + b)
    f = s.makefile('rb'); return json.loads(f.read(struct.unpack('>I', f.read(4))[0]))
print(call(dict(do='start', session='{session}', chain={[codes['a'], codes['b']]}, test={test})))
if not {wait}: raise SystemExit
for _ in range(300):
    r = call(dict(do='status', session='{session}'))['value']
    if r['done']: break
    time.sleep(.1)
print(r)"""
    out = ns('c', 'python3 -', input=code, capture_output=True, text=True).stdout
    assert not wait or "'direct'" in out, out

def sockets(w, other):
    return sum(other in l for l in ns(w, 'ss -Htn state established', capture_output=True, text=True).stdout.splitlines())
def until(f, seconds=5):
    end = time.time() + seconds
    while not f():
        assert time.time() < end, 'too late'
        time.sleep(.05)

def revoked():
    start('ordinary', 'ordinary'); held()
    assert sockets('a', '192.0.2.') == 1 and sockets('b', '198.51.100.') == 1
    time.sleep(7)  # longer than two signs of life
    assert sockets('a', '192.0.2.') == 1
    tell('revoke', '--worker', codes.pop('b'))
    until(lambda: sockets('a', '192.0.2.') == 0)
    silent()
    sh(f'rm -rf {ROOT}/b')

def coordinator_stops():
    start('ordinary', 'ordinary'); held()
    tell('stop')
    until(lambda: sockets('a', '192.0.2.') + sockets('b', '198.51.100.') == 0)
    silent()

def neighbour_dies():
    """The other side notices it, and a test later only names the relay."""
    start('ordinary', 'ordinary'); held()
    workers['b'].stop(signal.SIGKILL)
    until(lambda: sockets('a', '192.0.2.') == 0)
    tell('stop'); server.p.wait(20)
    start_server(); server.line('moenet_connected,' + codes['a'], 90); time.sleep(3)
    check(direct(), 'through the coordinator')
    silent()

def busy():
    """A test never ends the links of a session, but replaces a test that was stopped halfway."""
    start('ordinary', 'ordinary'); held()
    try: direct(); raise AssertionError('allowed')
    except subprocess.CalledProcessError as e: assert 'in a session now' in e.stderr, e.stderr
    assert sockets('a', '192.0.2.') == 1
    start('ordinary', 'ordinary'); held(test=True, wait=False); time.sleep(.5)
    check(direct(), True)

CASES = {f'{a}-{b}': pairs(a, b, want) for a, b, want in [
    ('ordinary', 'ordinary', True), ('ordinary', 'resetting', True), ('resetting', 'resetting', True), ('ordinary', 'remapped', True),
    ('remapped', 'remapped', True), ('ordinary', 'provider', True), ('provider', 'provider', True), ('ipv6', 'ipv6', True),
    ('ordinary', 'symmetric', "routers don't"), ('symmetric', 'symmetric', "routers don't")]}
CASES.update({f.__name__: f for f in (one_home, one_home_not_allowed, named, private_name, only_both, missed, again, three, revoked, coordinator_stops, neighbour_dies, busy)})
failed = 0
for name in sys.argv[2:] or CASES:
    t = time.time(); print(name, flush=True)
    try: CASES[name](); print(f'    ok, {time.time() - t:.0f} s', flush=True)
    except Exception as e: failed += 1; print('    FAILED', type(e).__name__, str(e)[:3000], getattr(e, 'stderr', ''), flush=True)
for p in running: p.stop(signal.SIGKILL)
sys.exit(failed and f'{failed} failed')

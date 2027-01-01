// The Objective-C runtime and the parts of Metal that accelerator/src/metal.rs
// calls, for Linux on x86-64. For tests only. The driver runs unchanged. The
// kernels are compiled as C++ with msl.hpp and run on CPU threads, with an
// unreadable page behind (or, with APPLE_EMULATED_SIDE=start, in front of)
// every buffer, and behind every threadgroup array.
//
// Command buffers run late: only when something waits for them or asks for
// their state. So a missing wait shows as wrong data. Nothing here says
// anything about Apple's compiler, memory order or speed.
//
// Settings, all optional:
//   APPLE_EMULATED_FAMILY   9 or 10 (default 10)
//   APPLE_EMULATED_MACOS    26.4.0
//   APPLE_EMULATED_MEMORY   GiB of memory, default 64. Three quarters are the working set
//   APPLE_EMULATED_TILE16   refuse tensor operations of 8 rows
//   APPLE_EMULATED_NO_TENSORS  refuse every program with tensor operations
//   APPLE_EMULATED_SIDE     start: the unreadable page is in front
//   APPLE_EMULATED_FAIL     the number of the command buffer that fails, from 1
//   APPLE_EMULATED_THREADS  CPU threads, default 4
//   APPLE_EMULATED_CACHE    folder for compiled kernels
//   APPLE_EMULATED_BATTERY  not on mains power
//   APPLE_EMULATED_EDIT     OLD=>NEW, changes the first OLD in the kernels: for
//                           planted errors, to see that the tests find them
//   APPLE_EMULATED_POWER    a file with the word battery, low or hot, which may change
//   APPLE_EMULATED_NO_RESIDENCY  refuse residency sets
//   APPLE_EMULATED_TRACE    print every launch
#define MN_RUNTIME
#include "msl.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

static const char *setting(const char *name, const char *otherwise) {
    const char *s = std::getenv(name);
    return s && *s ? s : otherwise;
}

// ---- threads of a group as fibers of one CPU thread

extern "C" void apple_switch(void **from, void *to);
__asm__(".text\n.type apple_switch,@function\napple_switch:\n"
        "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\n"
        "mov %rsp,(%rdi)\nmov %rsi,%rsp\n"
        "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n.size apple_switch,.-apple_switch\n");

namespace emulated {
constexpr uint32_t WAVE = 32, LANES = 1024;
constexpr size_t STACK = 256 << 10, PAGE = 4096;
enum State { READY, BARRIER, ACROSS, ENDED };
typedef void (*Kernel)(const Call &);

static void fatal(const char *why) { std::perror(why); std::abort(); }
static void *pages(size_t bytes) {
    void *p = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) fatal("mmap");
    return p;
}
// Memory that ends at an unreadable page.
static unsigned char *fenced(size_t bytes) {
    const size_t body = (bytes + 15) / 16 * 16, whole = (body + PAGE - 1) / PAGE * PAGE;
    auto *p = (unsigned char *) pages(whole + PAGE);
    if (mprotect(p, whole, PROT_READ | PROT_WRITE)) fatal("mprotect");
    return p + whole - body;
}

struct Group {  // one per CPU thread
    struct Array { unsigned char *at; uint64_t turn; };
    void *home = nullptr, *at[LANES];
    State state[LANES];
    uint32_t line[LANES] = {}, lane = 0, lanes = 0;
    unsigned char said[LANES][SAID], heard[LANES][SAID];
    Kernel body = nullptr;
    const char *name = "no kernel";
    Call call{};
    uint64_t turn = 0;
    size_t used = 0;
    std::map<std::pair<uint32_t, size_t>, Array> arrays;
    unsigned char *stacks = (unsigned char *) mmap(nullptr, size_t(LANES) * STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    Group() { for (size_t i = 0; i < LANES; i++) mprotect(stacks + i * STACK, PAGE, PROT_NONE); }
};
static Group &group() {
    static thread_local Group *g = new Group;
    return *g;
}

void stop(const char *why) {
    const Group &g = group();
    std::fprintf(stderr, "emulated Metal: %s [%s, group %u of %u, thread %u of %u]\n", why, g.name, g.call.group.x, g.call.groups.x, g.lane, g.lanes);
    std::fflush(nullptr);
    std::abort();
}
static void crashed(int) { stop("memory outside the buffers was touched"); }

__attribute__((noinline)) static void leave(State s, uint32_t line) {
    Group &g = group();
    const uint32_t me = g.lane;
    g.state[me] = s;
    g.line[me] = line;
    apple_switch(&g.at[me], g.home);
}
uint32_t lane() { return group().lane; }
void barrier(Site s) { leave(BARRIER, s.line()); }
const unsigned char *gather(const void *value, size_t bytes, Site s) {
    Group &g = group();
    const uint32_t me = g.lane;
    if (bytes > SAID) stop("too large a value for a SIMD operation");
    std::memcpy(g.said[me], value, bytes);
    leave(ACROSS, s.line());
    return g.heard[me / WAVE * WAVE];
}
void *shared(uint32_t id, size_t bytes) {
    Group &g = group();
    auto [i, fresh] = g.arrays.try_emplace({id, bytes});
    if (fresh) i->second = {fenced(bytes), 0};
    if (i->second.turn != g.turn) {  // every group starts with garbage
        i->second.turn = g.turn;
        std::memset(i->second.at, 0x7f, bytes);
        g.used += (bytes + 15) / 16 * 16;
        if (g.used > 32768) stop("more than 32 KB of threadgroup memory");
    }
    return i->second.at;
}
static void enter() {
    Group &g = group();
    Call c = g.call;
    c.lane = {g.lane, 0, 0};
    g.body(c);
    leave(ENDED, 0);
    std::abort();
}
static void run_group(Group &g) {
    ++g.turn;
    g.used = 0;
    const uint32_t n = g.lanes;
    for (uint32_t i = 0; i < n; i++) {
        void **top = (void **) (g.stacks + size_t(i + 1) * STACK - 64);
        *--top = nullptr;
        *--top = (void *) &enter;
        for (int r = 0; r < 6; r++) *--top = nullptr;
        g.at[i] = top;
        g.state[i] = READY;
        g.line[i] = 0;
    }
    // Every other group runs its threads backwards, to find missing barriers.
    const bool back = g.call.group.x & 1;
    for (;;) {
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t i = back ? n - 1 - k : k;
            if (g.state[i] != READY) continue;
            g.lane = i;
            apple_switch(&g.home, g.at[i]);
        }
        bool again = false;
        for (uint32_t w = 0; w < n; w += WAVE) {
            uint32_t across = 0;
            for (uint32_t i = w; i < w + WAVE; i++) across += g.state[i] == ACROSS;
            if (!across) continue;
            g.lane = w;
            if (across != WAVE) stop("not every thread of a SIMD group reached the same SIMD operation");
            for (uint32_t i = w; i < w + WAVE; i++) {
                if (g.line[i] != g.line[w]) stop("the threads of a SIMD group are at different SIMD operations");
                g.state[i] = READY;
            }
            std::memcpy(g.heard[w], g.said[w], WAVE * SAID);
            again = true;
        }
        if (again) continue;
        uint32_t ended = 0;
        for (uint32_t i = 0; i < n; i++) ended += g.state[i] == ENDED;
        if (ended == n) return;
        if (ended) stop("not every thread reached a barrier");
        for (uint32_t i = 0; i < n; i++) {
            if (g.line[i] != g.line[0]) stop("the threads of a group are at different barriers");
            g.state[i] = READY;
        }
    }
}

// ---- launches on a few CPU threads
struct Workers {
    std::mutex lock;
    std::condition_variable begin, done;
    const std::function<void()> *work = nullptr;
    uint64_t turn = 0;
    uint32_t busy = 0, size;
    explicit Workers(uint32_t n) : size(n) {
        for (uint32_t i = 0; i < n; i++) std::thread([this] {
            for (uint64_t seen = 0;;) {
                std::unique_lock<std::mutex> l(lock);
                begin.wait(l, [&] { return turn != seen; });
                seen = turn;
                const auto *f = work;
                l.unlock();
                (*f)();
                l.lock();
                if (!--busy) done.notify_one();
            }
        }).detach();
    }
    void run(const std::function<void()> &f) {
        {
            std::lock_guard<std::mutex> l(lock);
            work = &f;
            busy = size;
            turn++;
        }
        begin.notify_all();
        f();
        std::unique_lock<std::mutex> l(lock);
        done.wait(l, [&] { return !busy; });
    }
};
static void launch(const char *name, Kernel f, const Call &call) {  // one at a time, the caller holds the lock
    const uint32_t groups = call.groups.x, threads = call.threads.x;
    if (!groups || !threads || threads > LANES || threads % WAVE || call.groups.y != 1 || call.groups.z != 1 || call.threads.y != 1 || call.threads.z != 1)
        stop("a grid that no driver of ours makes");
    std::atomic<uint32_t> next{0};
    const std::function<void()> work = [&] {
        Group &g = group();
        g.body = f;
        g.name = name;
        g.call = call;
        g.lanes = threads;
        for (uint32_t i; (i = next++) < groups;) {
            g.call.group = {i, 0, 0};
            run_group(g);
        }
    };
    static Workers *workers = new Workers(uint32_t(std::max(1, std::atoi(setting("APPLE_EMULATED_THREADS", "4")))) - 1);
    if (uint64_t(groups) * threads <= 1024) work();
    else workers->run(work);
}
}
using emulated::stop;

// ---- objects
struct Size { size_t x, y, z; };
struct Version { long major, minor, patch; };
struct Object {
    const char *kind;
    long refs = 1;
    explicit Object(const char *k) : kind(k) {}
    virtual ~Object() = default;
    virtual void gone() {}  // frees what it holds. The object itself stays, to recognise later use
};
typedef Object *Id;
typedef const char *Sel;
static std::recursive_mutex lock;  // for everything below

static Id retain(Id o) {
    if (o) ++o->refs;
    return o;
}
static void release(Id o) {
    if (!o) return;
    if (o->refs <= 0) {
        std::fprintf(stderr, "emulated Metal: %s released too often\n", o->kind);
        std::abort();
    }
    if (!--o->refs) o->gone();
}
static thread_local std::vector<std::vector<Id>> pools;
static Id autorelease(Id o) {
    if (pools.empty()) {
        std::fprintf(stderr, "emulated Metal: %s made without an autorelease pool\n", o->kind);
        std::abort();
    }
    pools.back().push_back(o);
    return o;
}
struct Pool : Object {
    size_t depth;
    Pool() : Object("Pool") { pools.emplace_back(); depth = pools.size(); }
};
struct String : Object { std::string text; explicit String(std::string t) : Object("String"), text(std::move(t)) {} };
struct Error : Object { std::string text; explicit Error(std::string t) : Object("Error"), text(std::move(t)) {} };
struct Options : Object { bool fast = true; size_t language = 0; Options() : Object("Options") {} };
struct Library : Object { void *so = nullptr; Library() : Object("Library") {} };
struct Function : Object { std::string name; emulated::Kernel f = nullptr; Function() : Object("Function") {} };
struct Pipeline : Object { std::string name; emulated::Kernel f = nullptr; Pipeline() : Object("Pipeline") {} };

static size_t allocated = 0;
struct Buffer : Object {
    // `own` is the CPU's view of all of it. `view` is the kernels' view of
    // what lies between the driver's guard bytes, with unreadable pages.
    // Only the small buffer of the keep-awake thread has no guard bytes.
    size_t length, fence, whole = 0, start = 0;
    unsigned char *own = nullptr, *view = nullptr;
    explicit Buffer(size_t n) : Object("Buffer"), length(n), fence(n > 512 ? 256 : 0) {
        using emulated::PAGE;
        static const bool front = !std::strcmp(setting("APPLE_EMULATED_SIDE", "end"), "start");
        const size_t body = (n - 2 * fence + 15) / 16 * 16, span = (body + PAGE - 1) / PAGE * PAGE;
        start = PAGE + (front ? 0 : span - body);
        whole = span + 2 * PAGE;
        const int fd = memfd_create("apple", MFD_CLOEXEC);
        if (fd < 0 || ftruncate(fd, long(whole))) emulated::fatal("memfd");
        own = (unsigned char *) mmap(nullptr, whole, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        view = (unsigned char *) emulated::pages(whole);
        if (own == MAP_FAILED || mmap(view + PAGE, span, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, long(PAGE)) == MAP_FAILED) emulated::fatal("mmap");
        close(fd);
        if (n < 64 << 20) std::memset(own, 0x7f, whole);  // Metal doesn't promise zeros
        allocated += length;
    }
    void gone() override {
        munmap(own, whole);
        munmap(view, whole);
        allocated -= length;
    }
    void *contents() { return own + start - fence; }
    void *bound(size_t offset) {
        if (offset != fence) stop("a buffer bound without its guard bytes");
        return view + start;
    }
};

struct Launch {
    Pipeline *pipeline;
    Buffer *buffer[31];
    size_t offset[31];
    std::vector<unsigned char> bytes[31];
    Size groups, threads;
};
struct Command;
// Calls into one residency set must not overlap.
struct Residency : Object {
    std::map<Id, bool> all;  // value: committed
    std::atomic<int> inside{0};
    bool asked = false, ended = false;
    Residency() : Object("Residency") {}
    void gone() override { for (auto &[o, _] : all) release(o); }
};
struct Alone {
    Residency *r;
    explicit Alone(Residency *s) : r(s) {
        if (r->inside++) stop("two threads in one residency set");
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    ~Alone() { --r->inside; }
};
struct Queue : Object {
    size_t limit;
    std::vector<Residency *> sets;
    std::deque<Command *> open;
    explicit Queue(size_t n) : Object("Queue"), limit(n) {}
    void gone() override {
        if (!open.empty()) stop("a queue was closed with work in flight");
        if (!sets.empty()) stop("a queue was closed with a residency set");
    }
};
struct Command : Object {
    Queue *queue;
    size_t state = 0;  // MTLCommandBufferStatus: 0 not enqueued, 2 committed, 4 completed, 5 error
    bool encoding = false;
    std::vector<std::vector<Launch>> encoders;
    std::vector<bool> beside;
    std::vector<Id> held;
    Id error = nullptr;
    explicit Command(Queue *q) : Object("Command"), queue(q) {}
    void hold(Id o) { held.push_back(retain(o)); }
    void drop() {
        for (Id o : held) release(o);
        held.clear();
        encoders.clear();
    }
    void gone() override {
        if (state < 2) queue->open.erase(std::remove(queue->open.begin(), queue->open.end(), this), queue->open.end());
        drop();
        release(error);
    }
};
struct Encoder : Object {
    Command *command;
    bool ended = false;
    Launch now{};
    explicit Encoder(Command *c) : Object("Encoder"), command(c) {}
    void gone() override { if (!ended) stop("an encoder was freed before endEncoding"); }
};

static void execute(Command *c) {
    static long number = 0;
    static const long bad = std::atol(setting("APPLE_EMULATED_FAIL", "0"));
    static const bool trace = std::getenv("APPLE_EMULATED_TRACE");
    static unsigned char *constants = emulated::fenced(emulated::PAGE);
    c->state = 4;
    if (++number == bad) {
        c->state = 5;
        c->error = new Error("a planted failure");
        c->drop();
        return;
    }
    for (size_t e = 0; e < c->encoders.size(); ++e) {
        auto &list = c->encoders[e];
        if (c->beside[e]) std::reverse(list.begin(), list.end());  // no order is promised
        for (auto &l : list) {
            emulated::Call call{};
            for (int i = 0; i < 31; ++i) {
                if (l.buffer[i]) call.buffer[i] = l.buffer[i]->bound(l.offset[i]);
                if (const size_t n = l.bytes[i].size()) {  // ends at an unreadable page too
                    if (n > 4096) stop("setBytes takes at most 4 KB");
                    std::memcpy(constants + 4096 - n, l.bytes[i].data(), n);
                    call.buffer[i] = constants + 4096 - n;
                }
            }
            call.groups = {uint32_t(l.groups.x), uint32_t(l.groups.y), uint32_t(l.groups.z)};
            call.threads = {uint32_t(l.threads.x), uint32_t(l.threads.y), uint32_t(l.threads.z)};
            if (trace) std::fprintf(stderr, "emulated launch %s %zu x %zu\n", l.pipeline->name.c_str(), l.groups.x, l.threads.x);
            emulated::launch(l.pipeline->name.c_str(), l.pipeline->f, call);
        }
    }
    c->drop();
}
// Runs everything up to and including this one, oldest first.
static void reach(Command *c) {
    while (c->state < 4) {
        if (c->state != 2) stop("waiting for a command buffer that was never committed");
        Command *first = c->queue->open.front();
        if (first->state != 2) stop("an earlier command buffer was never committed");
        execute(first);
        c->queue->open.pop_front();
        release(first);
    }
}

// ---- kernels: Metal source to C++ to a shared library
static std::string trim(const std::string &s) {
    const auto a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
    return a == s.npos ? "" : s.substr(a, b - a + 1);
}
static std::vector<std::string> parts(const std::string &s) {
    std::vector<std::string> out(1);
    int depth = 0;
    for (char c : s) {
        depth += c == '(' || c == '[' || c == '{' ? 1 : c == ')' || c == ']' || c == '}' ? -1 : 0;
        if (c == ',' && !depth) out.emplace_back();
        else out.back() += c;
    }
    return out;
}
static bool letter(char c) { return std::isalnum((unsigned char) c) || c == '_'; }
static size_t word(const std::string &s, const char *w, size_t from) {
    const size_t n = std::strlen(w);
    for (size_t at = from; (at = s.find(w, at)) != s.npos; at += n)
        if ((!at || !letter(s[at - 1])) && !letter(s[at + n])) return at;
    return s.npos;
}
// The argument of a kernel, from its attribute
static std::string argument(const std::string &plain, const std::string &attribute, const std::string &kernel) {
    static const std::map<std::string, std::string> numbers = {
        {"thread_index_in_threadgroup", "c.lane.x"}, {"thread_index_in_simdgroup", "(c.lane.x % 32u)"},
        {"simdgroup_index_in_threadgroup", "(c.lane.x / 32u)"}, {"simdgroups_per_threadgroup", "(c.threads.x / 32u)"},
        {"thread_position_in_grid", "(c.group.x * c.threads.x + c.lane.x)"}, {"threads_per_simdgroup", "32u"}, {"thread_execution_width", "32u"}};
    static const std::map<std::string, std::string> places = {
        {"thread_position_in_threadgroup", "c.lane"}, {"threadgroup_position_in_grid", "c.group"},
        {"threads_per_threadgroup", "c.threads"}, {"threadgroups_per_grid", "c.groups"}};
    size_t type = plain.size();
    while (type && letter(plain[type - 1])) --type;
    const std::string cast = "(" + plain.substr(0, type) + ")";
    if (attribute.rfind("buffer(", 0) == 0) return cast + "c.buffer[" + std::to_string(std::atoi(attribute.c_str() + 7)) + "]";
    if (numbers.count(attribute)) return cast + numbers.at(attribute);
    if (places.count(attribute)) return plain.find("uint3") != plain.npos ? "uint3(" + places.at(attribute) + ")" : cast + places.at(attribute) + ".x";
    throw std::runtime_error("unknown attribute " + attribute + " in " + kernel);
}
static std::string rewrite(const std::string &s, bool spaces) {
    std::string out, table;
    size_t at = 0;
    uint32_t arrays = 0;
    for (;;) {
        const size_t k = word(s, "kernel", at), t = word(s, "threadgroup", at), next = std::min(k, t);
        if (next == s.npos) break;
        out += s.substr(at, next - at);
        if (next == k) {  // kernel void NAME(arguments)
            const size_t open = s.find('(', k);
            size_t close = open;
            for (int depth = 0; close < s.size(); ++close) {
                depth += s[close] == '(' ? 1 : s[close] == ')' ? -1 : 0;
                if (!depth) break;
            }
            const std::string head = trim(s.substr(k + 6, open - k - 6)), name = head.substr(head.find_last_of(" \t\n") + 1);
            std::string list, call;
            for (const auto &arg : parts(s.substr(open + 1, close - open - 1))) {
                const size_t a = arg.find("[["), b = arg.find("]]");
                if (a == arg.npos || b == arg.npos) throw std::runtime_error("a kernel argument without an attribute in " + name);
                const std::string plain = trim(arg.substr(0, a)), comma = list.empty() ? "" : ", ";
                call += comma + argument(plain, trim(arg.substr(a + 2, b - a - 2)), name);
                list += comma + plain;
            }
            out += "static void " + name + "(" + list + ")";
            if (!spaces) table += "extern \"C\" void run_" + name + "(const emulated::Call &c) { " + name + "(" + call + "); }\n";
            at = close + 1;
            continue;
        }
        size_t before = t;
        while (before && std::isspace((unsigned char) s[before - 1])) --before;
        const size_t end = s.find(';', t);
        const std::string rest = s.substr(t + 11, end - t - 11);
        const char last = before ? s[before - 1] : ';';
        const size_t first = rest.find_first_of("*([=");
        at = t + 11;
        if ((last != ';' && last != '{' && last != '}') || (first != rest.npos && rest[first] == '*')) {
            out += "threadgroup";
            continue;
        }
        if (spaces) {
            out += "static threadgroup";
            continue;
        }
        // Variables of the whole group: threadgroup TYPE a[N], b[M];
        const auto names = parts(rest);
        const std::string head = trim(names[0]);
        size_t split = std::min(head.find('['), head.size());
        while (split && std::isspace((unsigned char) head[split - 1])) --split;
        while (split && letter(head[split - 1])) --split;
        for (size_t i = 0; i < names.size(); ++i, ++arrays) {
            const std::string v = i ? trim(names[i]) : head.substr(split), id = std::to_string(arrays), kind = "emulated_type_" + id;
            const size_t b = v.find('[');
            out += "typedef " + trim(head.substr(0, split)) + " " + kind + (b == v.npos ? "" : v.substr(b)) + "; " + kind + " &" + trim(v.substr(0, b)) + " = *(" + kind + " *)emulated::shared(" + id + "u, sizeof(" + kind + "));";
        }
        at = end + 1;
    }
    return out + s.substr(at) + "\n" + table;
}
static std::string slurp(const std::string &path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
static void save(const std::string &path, const std::string &text) { std::ofstream(path) << text; }

static void *compile(const std::string &source, const Options &o) {
    const std::string language = o.language >= 4u << 16 ? "400" : "310", folder = setting("APPLE_EMULATED_CACHE", "/tmp/apple-emulated");
    mkdir(folder.c_str(), 0700);
    std::stringstream key;
    key << std::hex << std::hash<std::string>()(language + "\1" APPLE_BUILD "\1" + source) << "-" << source.size();
    static std::atomic<int> turn{0};  // two threads may compile the same program
    const std::string stem = folder + "/" + key.str(), so = stem + ".so", own = stem + "." + std::to_string(getpid()) + "-" + std::to_string(turn++);
    if (access(so.c_str(), R_OK)) {
        save(own + ".in.c", std::regex_replace(source, std::regex("#include[ \t]*<[^\n]*"), ""));
        const std::string cxx = setting("APPLE_EMULATED_CXX", "clang++");
        const std::string flags = " -std=c++20 -Wall -Werror -Wno-unused-function -Wno-unused-variable -Wno-unknown-pragmas -Wno-pass-failed -Wno-unknown-attributes"
                                  " -Wno-duplicate-decl-specifier -Wno-ignored-attributes -include " APPLE_MSL " ";
        auto run = [&](const std::string &command) {
            if (std::system((command + " 2>" + own + ".log").c_str())) throw std::runtime_error(slurp(own + ".log").substr(0, 4000));
        };
        run(cxx + " -E -P -x c++ -D__METAL_VERSION__=" + language + " " + own + ".in.c -o " + own + ".ii.c");
        const std::string plain = slurp(own + ".ii.c");
        // With real address spaces a pointer into the wrong memory is an error.
        save(own + ".spaces.cpp", rewrite(plain, true));
        run(cxx + flags + "-DMN_SPACES -fsyntax-only " + own + ".spaces.cpp");
        save(own + ".cpp", rewrite(plain, false));
        run(cxx + flags + "-O2 -march=x86-64-v3 -ffp-contract=off -fPIC -shared " + own + ".cpp -o " + own + ".so");
        std::rename((own + ".cpp").c_str(), (stem + ".cpp").c_str());
        std::rename((own + ".so").c_str(), so.c_str());
        for (const char *end : {".in.c", ".ii.c", ".spaces.cpp", ".log"}) std::remove((own + end).c_str());
    }
    void *lib = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    return lib;
}

// ---- methods, by kind of object and selector
static size_t memory() {
    static const size_t m = std::strtoul(setting("APPLE_EMULATED_MEMORY", "64"), nullptr, 10) << 30;
    return m;
}
static std::unordered_map<std::string, void *> &methods() {
    static std::unordered_map<std::string, void *> m;
    return m;
}
struct Method { Method(const char *name, void *f) { methods()[name] = f; } };
#define JOIN2(a, b) a##b
#define JOIN(a, b) JOIN2(a, b)
// ON(KIND, "selector", RESULT, arguments after self) { body }
#define ON(kind, selector, result, ...) ON_(JOIN(method_, __LINE__), kind, selector, result __VA_OPT__(,) __VA_ARGS__)
#define ON_(f, type, selector, result, ...) \
    static result f(type *self, Sel __VA_OPT__(,) __VA_ARGS__); \
    static Method JOIN(f, _entry)(#type " " selector, (void *) &f); \
    static result f([[maybe_unused]] type *self, Sel __VA_OPT__(,) __VA_ARGS__)
#define HELD std::lock_guard<std::recursive_mutex> held(lock)

struct Device : Object { Device() : Object("Device") {} };
struct Array : Object {
    std::vector<Id> all;
    Array() : Object("Array") {}
    void gone() override { for (Id o : all) release(o); }
};
struct Process : Object { Process() : Object("Process") {} };
struct Class : Object { std::string name; explicit Class(std::string n) : Object("Class"), name(std::move(n)) {} };

ON(Object, "release", void) { HELD; release(self); }
ON(Object, "retain", Id) { HELD; return retain(self); }
ON(Object, "autorelease", Id) { HELD; return autorelease(self); }
ON(Class, "new", Id) {
    HELD;
    if (self->name == "NSAutoreleasePool") return new Pool;
    if (self->name == "MTLCompileOptions") return new Options;
    if (self->name == "MTLResidencySetDescriptor") return new Object("ResidencyDescriptor");
    std::fprintf(stderr, "emulated Metal: no [%s new]\n", self->name.c_str());
    std::abort();
}
ON(Class, "processInfo", Id) { static Process p; return &p; }
ON(Class, "stringWithUTF8String:", Id, const char *s) { HELD; return autorelease(new String(s)); }
ON(Pool, "drain", void) {
    HELD;
    if (self->depth != pools.size()) stop("autorelease pools drained in the wrong order");
    const auto all = std::move(pools.back());
    pools.pop_back();
    for (Id o : all) release(o);
    release(self);
}
ON(String, "UTF8String", const char *) { return self->text.c_str(); }
ON(Error, "code", long) { return 1; }
ON(Error, "localizedDescription", Id) { HELD; return autorelease(new String(self->text)); }
ON(Array, "count", size_t) { return self->all.size(); }
ON(Array, "objectAtIndex:", Id, size_t i) { return self->all.at(i); }
ON(Process, "isOperatingSystemAtLeastVersion:", bool, Version v) {
    Version h{};
    std::sscanf(setting("APPLE_EMULATED_MACOS", "26.4.0"), "%ld.%ld.%ld", &h.major, &h.minor, &h.patch);
    return std::tie(h.major, h.minor, h.patch) >= std::tie(v.major, v.minor, v.patch);
}
// Changes while running: the file APPLE_EMULATED_POWER holds battery, low or hot.
static bool power(const char *what) {
    std::ifstream f(setting("APPLE_EMULATED_POWER", "/nonexistent"));
    std::string s;
    return f >> s && s == what;
}
ON(Process, "isLowPowerModeEnabled", bool) { return power("low"); }
ON(Process, "thermalState", long) { return power("hot") ? 2 : 0; }
ON(Options, "setFastMathEnabled:", void, bool on) { self->fast = on; }
ON(Options, "setLanguageVersion:", void, size_t v) { self->language = v; }

ON(Device, "name", Id) { HELD; return autorelease(new String("Emulated Apple GPU")); }
ON(Device, "hasUnifiedMemory", bool) { return true; }
ON(Device, "supportsFamily:", bool, size_t f) { return f >= 1001 && f <= 1000 + std::strtoul(setting("APPLE_EMULATED_FAMILY", "10"), nullptr, 10); }
ON(Device, "maxBufferLength", size_t) { return memory() / 2; }
ON(Device, "recommendedMaxWorkingSetSize", size_t) { return memory() / 4 * 3; }
ON(Device, "currentAllocatedSize", size_t) { HELD; return allocated; }
ON(Device, "newCommandQueue", Id) { HELD; return new Queue(64); }
ON(Device, "newCommandQueueWithMaxCommandBufferCount:", Id, size_t n) { HELD; return new Queue(n); }
ON(Device, "newBufferWithLength:options:", Id, size_t n, size_t options) {
    HELD;
    if (options) stop("only shared, tracked buffers are emulated");
    return n && n <= memory() / 2 ? new Buffer(n) : nullptr;
}
API void *_NSConcreteStackBlock[32] = {};
// Runs the handler later and on another thread, as Metal does.
struct Block {
    void *isa;
    int flags, reserved;
    void (*call)(Block *, Id library, Id error);
    size_t *size;
};
ON(Device, "newLibraryWithSource:options:completionHandler:", void, String *source, Options *options, Block *block) {
    HELD;
    if (block->isa != (void *) _NSConcreteStackBlock || block->flags || block->size[1] < sizeof(Block)) stop("not a plain stack block");
    auto *copy = (Block *) std::malloc(block->size[1]);
    std::memcpy(copy, block, block->size[1]);
    std::memset((void *) block, 0x7f, block->size[1]);  // it dies with its function
    std::thread([text = source->text, o = *options, copy]() mutable {
        void *so = nullptr;
        std::string why;
        const auto has = [&](const char *s) { return text.find(s) != std::string::npos; };
        try {
            if (o.fast) throw std::runtime_error("fast math isn't emulated");
            if (has("#define MOENET_APPLE_MATRIX 10\n")) {
                if (o.language < 4u << 16) throw std::runtime_error("tensors need Metal 4");
                if (std::getenv("APPLE_EMULATED_NO_TENSORS")) throw std::runtime_error("tensors refused by the test");
                if (std::getenv("APPLE_EMULATED_TILE16") && has("#define MOENET_MPP_ROWS 8\n")) throw std::runtime_error("8 rows refused by the test");
            }
            const std::string edit = setting("APPLE_EMULATED_EDIT", "");
            if (const size_t arrow = edit.find("=>"); arrow != edit.npos && !has("moenet_count")) {
                const size_t at = text.find(edit.substr(0, arrow));
                if (at == text.npos) stop("APPLE_EMULATED_EDIT isn't in the kernels");
                text.replace(at, arrow, edit.substr(arrow + 2));
            }
            so = compile(text, o);
        } catch (const std::exception &e) { why = e.what(); }
        Library *l = nullptr;
        Error *e = nullptr;
        {
            HELD;
            if (so) { l = new Library; l->so = so; }
            else e = new Error(why);
        }
        copy->call(copy, l, e);
        HELD;
        release(l);
        release(e);
        std::free(copy);
    }).detach();
}
ON(Library, "newFunctionWithName:", Id, String *name) {
    HELD;
    void *f = dlsym(self->so, ("run_" + name->text).c_str());
    if (!f) return nullptr;
    auto *o = new Function;
    o->name = name->text;
    o->f = (emulated::Kernel) f;
    return o;
}
ON(Device, "newComputePipelineStateWithFunction:error:", Id, Function *f, Id *) {
    HELD;
    auto *p = new Pipeline;
    p->name = f->name;
    p->f = f->f;
    return p;
}
ON(Pipeline, "threadExecutionWidth", size_t) { return 32; }
ON(Pipeline, "maxTotalThreadsPerThreadgroup", size_t) { return 1024; }
ON(Buffer, "contents", void *) { return self->contents(); }
ON(Buffer, "length", size_t) { return self->length; }

ON(Device, "newResidencySetWithDescriptor:error:", Id, Id, Id *error) {
    HELD;
    if (std::getenv("APPLE_EMULATED_NO_RESIDENCY")) { *error = autorelease(new Error("refused by the test")); return nullptr; }
    return new Residency;
}
ON(Residency, "addAllocation:", void, Id b) { Alone one(self); HELD; if (self->all.emplace(b, false).second) retain(b); }
ON(Residency, "commit", void) { Alone one(self); HELD; for (auto &e : self->all) e.second = true; }
ON(Residency, "requestResidency", void) {
    Alone one(self);
    HELD;
    if (self->ended) stop("residency asked for after its end");
    for (auto &e : self->all)
        if (!e.second) stop("residency asked for before the set's commit");
    self->asked = true;
}
ON(Residency, "endResidency", void) { Alone one(self); HELD; self->ended = true; }
ON(Queue, "addResidencySet:", void, Residency *s) { HELD; self->sets.push_back(s); retain(s); }
ON(Queue, "removeResidencySet:", void, Residency *s) {
    HELD;
    auto i = std::find(self->sets.begin(), self->sets.end(), s);
    if (i == self->sets.end()) stop("a residency set that the queue doesn't have");
    self->sets.erase(i);
    release(s);
}
ON(Queue, "commandBuffer", Id) {
    HELD;
    while (self->open.size() >= self->limit) reach(self->open.front());  // a real queue blocks here
    auto *c = new Command(self);
    self->open.push_back(c);
    return autorelease(c);
}
static Id encoder(Command *c, bool beside) {
    if (c->state || c->encoding) stop("an encoder on a command buffer that takes none now");
    c->encoding = true;
    c->encoders.emplace_back();
    c->beside.push_back(beside);
    return autorelease(new Encoder(c));
}
ON(Command, "computeCommandEncoder", Id) { HELD; return encoder(self, false); }
ON(Command, "computeCommandEncoderWithDispatchType:", Id, size_t type) { HELD; return encoder(self, type == 1); }
ON(Command, "commit", void) {
    HELD;
    if (self->state || self->encoding) stop("a command buffer committed twice, or with an open encoder");
    for (auto *set : self->queue->sets) for (auto &list : self->encoders) for (auto &l : list) for (auto *b : l.buffer)
        if (b && (!set->all.count(b) || !set->all[b] || !set->asked)) stop("a buffer was not made resident before its command buffer");
    self->state = 2;
    retain(self);  // by the queue, until it has run
}
ON(Command, "waitUntilCompleted", void) { HELD; reach(self); }
ON(Command, "status", size_t) {
    HELD;
    const size_t s = self->state;
    // Asking moves the GPU on by one command buffer, so that polling ends.
    if (s == 2 && self->queue->open.front()->state == 2) reach(self->queue->open.front());
    return s;
}
ON(Command, "error", Id) { return self->error; }

ON(Encoder, "setComputePipelineState:", void, Pipeline *p) { HELD; self->now.pipeline = p; self->command->hold(p); }
ON(Encoder, "setBuffer:offset:atIndex:", void, Buffer *b, size_t offset, size_t i) {
    HELD;
    self->now.buffer[i] = b;
    self->now.offset[i] = offset;
    self->now.bytes[i].clear();
    self->command->hold(b);
}
ON(Encoder, "setBytes:length:atIndex:", void, const unsigned char *p, size_t n, size_t i) {
    HELD;
    self->now.buffer[i] = nullptr;
    self->now.bytes[i].assign(p, p + n);
}
ON(Encoder, "dispatchThreadgroups:threadsPerThreadgroup:", void, Size groups, Size threads) {
    HELD;
    if (self->ended || !self->now.pipeline) stop("a launch without an open encoder or a pipeline");
    self->now.groups = groups;
    self->now.threads = threads;
    self->command->encoders.back().push_back(self->now);
}
ON(Encoder, "endEncoding", void) {
    HELD;
    if (self->ended) stop("endEncoding twice");
    self->ended = true;
    self->command->encoding = false;
}

// ---- the runtime's own functions
API const char *sel_registerName(const char *s) {
    HELD;
    static std::map<std::string, std::unique_ptr<std::string>> all;
    auto &p = all[s];
    if (!p) p = std::make_unique<std::string>(s);
    return p->c_str();
}
API Id objc_getClass(const char *s) {
    HELD;
    static std::map<std::string, Class *> all;
    Class *&c = all[s];
    if (!c) c = new Class(s);
    return c;
}
API Id MTLCopyAllDevices() {
    HELD;
    static Device *d = nullptr;
    if (!d) {
        d = new Device;
        struct sigaction a{};
        a.sa_handler = emulated::crashed;
        sigaction(SIGBUS, &a, nullptr);
        sigaction(SIGSEGV, &a, nullptr);
        std::fprintf(stderr, "EMULATED Metal on the CPU. For tests only.\n");
    }
    auto *a = new Array;
    a->all.push_back(retain(d));
    return a;
}
// ---- power source
API Id IOPSCopyPowerSourcesInfo() { HELD; return new Object("PowerInfo"); }
API Id IOPSGetProvidingPowerSourceType(Id) {
    HELD;
    static String mains("AC Power"), battery("Battery Power");
    return std::getenv("APPLE_EMULATED_BATTERY") || power("battery") ? &battery : &mains;
}
API void CFRelease(Id o) { HELD; release(o); }
// ---- memory figures of macOS: a quarter is in use
API uint32_t mach_host_self() { return 1; }
API int host_page_size(uint32_t, size_t *size) { *size = 16384; return 0; }
API int host_statistics64(uint32_t, int kind, uint32_t *out, uint32_t *words) {
    if (kind != 4) return 1;  // HOST_VM_INFO64
    std::memset(out, 0, *words * 4);
    out[0] = uint32_t(memory() / 16384 / 4 * 3);  // free_count
    return 0;
}
API int sysctlbyname(const char *name, void *out, size_t *n, void *, size_t) {
    if (std::strcmp(name, "hw.memsize") || *n != 8) return -1;
    const uint64_t m = memory();
    std::memcpy(out, &m, 8);
    return 0;
}
extern "C" __attribute__((used, visibility("hidden"))) void *apple_find(Id o, Sel s) {
    HELD;
    if (o->refs <= 0) {
        std::fprintf(stderr, "emulated Metal: [%s %s] after its release\n", o->kind, s);
        std::abort();
    }
    static std::map<std::pair<const char *, Sel>, void *> cache;
    void *&f = cache[{o->kind, s}];
    if (!f) {
        auto i = methods().find(std::string(o->kind) + " " + s);
        if (i == methods().end()) i = methods().find(std::string("Object ") + s);
        if (i == methods().end()) {
            std::fprintf(stderr, "emulated Metal: no [%s %s] yet\n", o->kind, s);
            std::abort();
        }
        f = i->second;
    }
    return f;
}
// Every call has the exact C signature of its method, so the arguments stay
// where they are. nil answers zero.
__asm__(".text\n.globl objc_msgSend\n.type objc_msgSend,@function\nobjc_msgSend:\n"
        "test %rdi,%rdi\nje 1f\n"
        "push %rbp\nmov %rsp,%rbp\nsub $128,%rsp\n"
        "mov %rdi,(%rsp)\nmov %rsi,8(%rsp)\nmov %rdx,16(%rsp)\nmov %rcx,24(%rsp)\nmov %r8,32(%rsp)\nmov %r9,40(%rsp)\n"
        "movsd %xmm0,48(%rsp)\nmovsd %xmm1,56(%rsp)\nmovsd %xmm2,64(%rsp)\nmovsd %xmm3,72(%rsp)\n"
        "call apple_find\nmov %rax,%r11\n"
        "mov (%rsp),%rdi\nmov 8(%rsp),%rsi\nmov 16(%rsp),%rdx\nmov 24(%rsp),%rcx\nmov 32(%rsp),%r8\nmov 40(%rsp),%r9\n"
        "movsd 48(%rsp),%xmm0\nmovsd 56(%rsp),%xmm1\nmovsd 64(%rsp),%xmm2\nmovsd 72(%rsp),%xmm3\n"
        "leave\njmp *%r11\n"
        "1: xor %eax,%eax\nxor %edx,%edx\nret\n.size objc_msgSend,.-objc_msgSend\n");

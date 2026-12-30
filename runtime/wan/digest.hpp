// SHA-256 of whole score rows. Output rows are copied and hashed in order on one
// thread, so a round doesn't wait for them. Every hash is still computed.
std::string score_digest(const float *scores,int n) {
    unsigned char digest[32];
    auto data=reinterpret_cast<PUCHAR>(const_cast<float *>(scores));
    require(BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,data,ULONG(n*sizeof(float)),
                       digest,sizeof(digest))>=0,"target logit hash failed");
    std::ostringstream text;
    text<<std::hex<<std::setfill('0');
    for(auto v:digest) text<<std::setw(2)<<unsigned(v);
    return text.str();
}

class Digests {
    using Row=std::vector<float>;
    static constexpr size_t limit=16; // rows of about 1 MB
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Row> waiting;
    std::vector<Row> spare;
    std::vector<std::string> done;
    size_t added=0;
    double spent=0;
    bool stop=false,failed=false,terminal=false;
    std::thread worker;

    void work() {
        std::unique_lock<std::mutex> held(lock);
        try {
            consume(held);
        } catch(...) {
            // Publishing a digest or recycling its row can itself run out of
            // memory. Latch the error while still holding the queue lock so
            // take() cannot accept a partially published batch. This thread
            // cannot serve another request, even after the failure is read.
            if(!held.owns_lock()) held.lock();
            terminal=true;
            changed.notify_all();
        }
    }
    void consume(std::unique_lock<std::mutex> &held) {
        for(;;) {
            changed.wait(held,[&]{return stop||!waiting.empty();});
            if(stop) return;
            Row row=std::move(waiting.front());
            waiting.pop_front();
            held.unlock();
            const auto start=Clock::now();
            std::string text;
            try {text=score_digest(row.data(),int(row.size()));} catch(...) {}
            const double took=ms(start);
            held.lock();
            failed=failed||text.size()!=64;
            done.push_back(std::move(text));
            spare.push_back(std::move(row));
            spent+=took;
            changed.notify_all();
        }
    }
public:
    ~Digests() {
        {std::lock_guard<std::mutex> held(lock); stop=true;}
        changed.notify_all();
        if(worker.joinable()) worker.join();
    }
    // Waits only when the thread is a whole queue behind.
    void add(const float *scores,int n) {
        std::unique_lock<std::mutex> held(lock);
        if(!worker.joinable()) worker=std::thread([this]{work();});
        changed.wait(held,[&]{return terminal||failed||waiting.size()<limit;});
        require(!terminal,"target logit hash worker stopped");
        require(!failed,"target logit hash failed");
        Row row;
        if(!spare.empty()) {row=std::move(spare.back()); spare.pop_back();}
        held.unlock();
        row.assign(scores,scores+n);
        held.lock();
        require(!terminal,"target logit hash worker stopped");
        waiting.push_back(std::move(row));
        ++added;
        changed.notify_all();
    }
    // All digests since the last call, in the order of add(), and their time.
    std::vector<std::string> take(double &total) {
        std::unique_lock<std::mutex> held(lock);
        changed.wait(held,[&]{return terminal||done.size()==added;});
        require(!terminal,"target logit hash worker stopped");
        const bool bad=failed;
        auto all=std::move(done);
        done.clear();
        added=0; failed=false; total=spent; spent=0;
        require(!bad,"target logit hash failed");
        return all;
    }
};

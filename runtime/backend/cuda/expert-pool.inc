// Optional mnb_pool_v1 entry points. This is part of moenet_cuda.cu so the
// helper uses exactly the same packed products and quantization as the owner.
struct mnb_pool {
    mnb_segment s; // only expert scratch and projections, no state or router
    std::map<int32_t, std::vector<uint32_t>> selected;
    memory input, indices, output; // pinned
    mnc::pool_marks marks;
    bool busy = false, failed = false;
    ~mnb_pool() {
        // Also drain a partial start() before releasing the pinned buffers.
        if (s.dev) cudaStreamSynchronize(s.dev->stream);
    }

    void create(mnb_device *dev, const mnb_pool_desc &desc) {
        s.dev = dev;
        s.submission = dev->stream;
        s.d.latent = desc.latent;
        s.d.expert_width = desc.expert_width;
        s.d.relu_clamp = desc.relu_clamp;
        s.d.max_rows = desc.max_jobs;
        s.d.experts_used = 1; // one expanded row per job
        const uint64_t j = desc.max_jobs, bytes = j * desc.latent * 4;
        s.latent = s.vectors(j, desc.latent);
        s.expert = s.vectors(j, desc.expert_width);
        s.epart = s.device(bytes);
        s.ids = s.device(j * 4);
        s.order = s.device(j * 4);
        s.groups = s.device(j * sizeof(expert_group));
        s.n_groups = s.device(4);
        input = memory(bytes, s.host, true);
        indices = memory(j * 4, s.host, true);
        output = memory(bytes, s.host, true);
        marks.enable();
    }

    void load(const mnb_tensor &t, const uint32_t *ids, uint32_t count) {
        need(!busy && !failed && t.struct_size >= sizeof(t) && t.name && t.data && ids &&
             count && count <= t.m && t.m == 512 && t.block >= 0, "invalid CUDA expert tensor");
        const bool up = std::strcmp(t.name, "ffn_up_exps.weight") == 0;
        need(mnc::expert_projection(t.name) && t.type == MNB_MXFP4 &&
             t.k == (up ? s.d.latent : s.d.expert_width) && t.n == (up ? s.d.expert_width : s.d.latent) &&
             t.bytes == mnb::row_bytes(t.type, t.k) * t.n * t.m, "unsupported CUDA expert tensor");
        bool seen[512]{};
        for (uint32_t i = 0; i < count; ++i) {
            need(ids[i] < t.m && !seen[ids[i]], "invalid CUDA expert ID");
            seen[ids[i]] = true;
        }
        auto &list = selected[t.block];
        if (list.empty()) {
            s.L.emplace_back();
            s.L.back().l.block = t.block;
            list.assign(ids, ids + count);
        } else {
            need(list.size() == count && std::equal(list.begin(), list.end(), ids), "CUDA expert projection IDs differ");
        }
        auto &l = s.at(t.block);
        need(!l.w.count(t.name), "CUDA expert tensor loaded twice");
        // Smaller tiles bound even transient helper workspace during load.
        // Keep the two staging buffers in the pool memory accounting.
        failed = true;
        s.load_matrix(l, t, &list, 1u << 20);
        cu(cudaStreamSynchronize(s.q_()), "CUDA helper upload");
        failed = false;
    }

    void start(int32_t block, const mnb_pool_job *requests, uint32_t count, const float *rows) {
        need(!busy && !failed && requests && rows && count && count <= s.d.max_rows, "invalid CUDA expert batch");
        auto &l = s.at(block);
        const auto &up = l.w.at("ffn_up_exps.weight");
        need(up.m == l.w.at("ffn_down_exps.weight").m, "missing CUDA expert projection");
        const int width = int(s.d.latent);
        for (uint32_t i = 0; i < count; ++i) {
            need(requests[i].slot < up.m && requests[i].row < pool_rows, "invalid CUDA expert job");
            indices.as<int32_t>()[i] = int32_t(requests[i].slot);
            std::copy_n(rows + size_t(requests[i].row) * width, width, input.as<float>() + size_t(i) * width);
        }
        const size_t bytes = size_t(count) * width * 4;
        const auto stream = s.q_();
        failed = true;
        marks.record(0, stream);
        cu(cudaMemcpyAsync(s.ids.as(), indices.as(), size_t(count) * 4, cudaMemcpyHostToDevice, stream), "CUDA helper IDs");
        cu(cudaMemcpyAsync(s.latent.x.as(), input.as(), bytes, cudaMemcpyHostToDevice, stream), "CUDA helper input");
        marks.record(1, stream);
        route_args a{};
        a.ids = s.ids.as<int>(); a.order = s.order.as<int>();
        a.groups = s.groups.as<expert_group>(); a.n_groups = s.n_groups.as<int>();
        a.rows = int(count); a.used = 1; a.width = 8;
        group_kernel<<<1, 512, count * 8, stream>>>(a);
        cu(cudaGetLastError(), "CUDA helper grouping");
        s.local_products(l, int(count), width);
        marks.record(2, stream);
        cu(cudaMemcpyAsync(output.as(), s.epart.as(), bytes, cudaMemcpyDeviceToHost, stream), "CUDA helper output");
        marks.record(3, stream);
        busy = true;
        failed = false;
    }

    void finish(const float **products, mnb_pool_times *times) {
        need(busy && !failed && products, "no CUDA expert batch");
        failed = true;
        cu(cudaStreamSynchronize(s.q_()), "CUDA helper completion");
        if (times) {
            *times = {};
            if (marks.at[0]) *times = {marks.interval(0), marks.interval(1), marks.interval(2)};
        }
        *products = output.as<float>();
        busy = false;
        failed = false;
    }
};

namespace {
// A CUDA owner can call another CUDA card's helper from its own submission
// thread. Restore the caller's current device on both normal and error exits.
template<class F> int on_helper(mnb_device *dev, F f) {
    return guard(dev, [&] {
        need(dev, "no CUDA helper");
        int current = 0;
        cu(cudaGetDevice(&current), "CUDA helper current device");
        cu(cudaSetDevice(dev->index), "CUDA helper device");
        try { f(); }
        catch (...) { cudaSetDevice(current); throw; }
        cu(cudaSetDevice(current), "restore CUDA owner");
    });
}
} // namespace

extern "C" {
MNB_EXPORT int mnb_place_experts_v1(mnb_segment *s, int32_t block, const int32_t *slots, const mnb_helpers *h) {
    return on(s, [&] { s->bind_experts(block, slots, h); });
}
MNB_EXPORT int mnb_place_times_v1(mnb_segment *s, mnb_place_times *t, uint32_t count) {
    return on(s, [&] {
        need(s->ready && t && count == std::count_if(s->L.begin(), s->L.end(),
            [](const auto &l) { return bool(l.placement); }), "invalid CUDA expert timing query");
        for (auto &l : s->L) if (l.placement) {
            const auto &p = *l.placement;
            need(p.marks.at[0] && p.rows, "CUDA expert times unavailable");
            *t++ = {l.l.block, p.rows, p.marks.interval(0), p.marks.interval(1), p.marks.interval(2)};
        }
    });
}
MNB_EXPORT int mnb_pool_create_v1(mnb_device *dev, const mnb_pool_desc *desc, mnb_pool **pool) {
    return on_helper(dev, [&] {
        need(pool, "no CUDA pool output");
        *pool = nullptr;
        need(desc && desc->struct_size >= sizeof(*desc) && !dev->fp4 &&
             mnc::pool_geometry(desc->latent, desc->expert_width) &&
             desc->max_jobs && desc->max_jobs <= pool_jobs, "unsupported CUDA expert pool");
        auto p = std::make_unique<mnb_pool>();
        p->create(dev, *desc);
        *pool = p.release();
    });
}
MNB_EXPORT void mnb_pool_destroy_v1(mnb_pool *p) {
    if (!p) return;
    int current = 0;
    const bool known = cudaGetDevice(&current) == cudaSuccess;
    cudaSetDevice(p->s.dev->index);
    delete p;
    if (known) cudaSetDevice(current);
}
MNB_EXPORT int mnb_pool_tensor_v1(mnb_pool *p, const mnb_tensor *t, const uint32_t *ids, uint32_t count) {
    return on_helper(p ? p->s.dev : nullptr, [&] {
        need(t, "no CUDA expert tensor");
        p->load(*t, ids, count);
    });
}
MNB_EXPORT int mnb_pool_start_v1(mnb_pool *p, int32_t block, const mnb_pool_job *jobs, uint32_t count, const float *latent) {
    return on_helper(p ? p->s.dev : nullptr, [&] { p->start(block, jobs, count, latent); });
}
MNB_EXPORT int mnb_pool_finish_v1(mnb_pool *p, const float **products, mnb_pool_times *times) {
    return on_helper(p ? p->s.dev : nullptr, [&] { p->finish(products, times); });
}
MNB_EXPORT int mnb_pool_memory_v1(mnb_pool *p, mnb_memory *m) {
    return on_helper(p ? p->s.dev : nullptr, [&] {
        need(m && m->struct_size >= sizeof(*m), "invalid CUDA pool memory query");
        m->weights = p->s.weights; m->state = 0; m->scratch = p->s.scratch; m->host = p->s.host;
    });
}
} // extern "C"

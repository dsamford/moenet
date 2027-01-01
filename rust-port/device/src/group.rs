// Wide prompts use stable counting sort. The three kernels run in queue
// order on the same device, including when the owner delegates experts.
// Each 128-job chunk owns one histogram row. Two adjacent workgroups
// cover the 512 expert bins. No atomics or device-to-host count read.
fn group_histogram() {
    let bin: u32 = group() * 256 + id();
    // A padded gfx1201 grid may include a few idle groups.
    if bin >= param(17) - param(16) {
        return;
    }
    let expert: u32 = bin % 512;
    let first: u32 = (bin / 512) * 128;
    let mut i: u32 = first;
    let mut count: u32 = 0;
    while i < first + 128 && i < param(13) {
        if bits(param(9) + i) == expert {
            count += 1;
        }
        i += 1;
    }
    store(param(16) + bin, count);
    // Clear even the unused suffix of the conservative grid.
    if bin < param(18) {
        store(param(14) + bin * 10 + 1, 0);
    }
}

// One workgroup. Replace counts with exclusive job ranks per expert.
// All integers in shared memory are <= 40960, exactly represented in f32.
fn group_prefix() {
    let mut e: u32 = id();
    while e < 512 {
        let mut at: u32 = param(16) + e;
        let mut total: u32 = 0;
        while at < param(17) {
            let n: u32 = bits(at);
            store(at, total);
            total += n;
            at += 512;
        }
        store(param(17) + 512 + e, total);
        share(e, ((total + 7) / 8) as f32);
        e += 256;
    }
    barrier();
    let mut offset: u32 = 0;
    let mut i: u32 = 0;
    while i < id() {
        offset += shared(i) as u32;
        i += 1;
    }
    store(param(17) + id(), offset);
    while i < id() + 256 {
        offset += shared(i) as u32;
        i += 1;
    }
    store(param(17) + id() + 256, offset);
}

fn group_scatter() {
    let job: u32 = group() * 256 + id();
    if job >= param(13) {
        return;
    }
    let expert: u32 = bits(param(9) + job);
    if expert >= 512 {
        return;
    }
    let mut rank: u32 = bits(param(16) + (job / 128) * 512 + expert);
    let mut i: u32 = (job / 128) * 128;
    while i < job {
        if bits(param(9) + i) == expert {
            rank += 1;
        }
        i += 1;
    }
    let record: u32 = param(14) + (bits(param(17) + expert) + rank / 8) * 10;
    if rank % 8 == 0 {
        let mut live: u32 = bits(param(17) + 512 + expert) - rank;
        if live > 8 {
            live = 8;
        }
        store(record, expert);
        store(record + 1, live);
    }
    store(record + 2 + rank % 8, job);
}

// Each slot with rank 0 (mod 8) owns a record [logical bank ID,
// count, job indexes ...]. All short paths use the same stable order.
fn group_record() -> u32 {
    let job: u32 = id();
    let jobs: u32 = param(13);
    if job >= jobs {
        return 0;
    }
    let ids: u32 = param(9);
    let record: u32 = param(14) + job * 10;
    let expert: u32 = bits(ids + job);
    let mut rank: u32 = 0;
    let mut i: u32 = 0;
    while i < job {
        if bits(ids + i) == expert {
            rank += 1;
        }
        i += 1;
    }
    if (rank & 7) != 0 {
        store(record + 1, 0);
        return 0;
    }
    store(record, expert);
    let mut count: u32 = 0;
    while i < jobs {
        if bits(ids + i) == expert {
            store(record + 2 + count, i);
            count += 1;
            if count == 8 {
                break;
            }
        }
        i += 1;
    }
    store(record + 1, count);
    return count;
}

fn matrix_group() {
    group_record();
}

// Short expert-up tiles have a whole number of eight-block pack groups.
// The extra 256-thread group reads only the routed IDs and writes records.
// No pack group touches those buffers. The branch is uniform across the
// workgroup so pack_codes_group can use collective shuffles and barriers.
fn group_pack() {
    if group() == param(3) / 8 {
        group_record();
    } else {
        pack_codes_group();
    }
}

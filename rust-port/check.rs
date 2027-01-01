//! Offline driver. The checks here exercise the actual proof-erased functions.
//! Only the verus! regions carry machine-checked specifications.
mod admission;
mod attention_bounds;
mod attention_reuse_bounds;
mod recurrence_bounds;
mod border_bounds;
mod vocab_bounds;
mod amd_vocab_bounds;
mod fusion_bounds;
mod ggml_bounds;
mod device_bounds;
mod gpu_bounds;
mod cuda_matrix_bounds;
mod cuda_overlap;
mod large_product_bounds;
mod dma_bounds;
mod hip_peer_bounds;
mod hip_fence_bounds;
mod remote_bounds;
mod remote_frame_bounds;
mod enrolment_bounds;
mod session_bounds;
mod class_bounds;
mod peer_bounds;
mod share_bounds;
mod report_bounds;
mod transport_bounds;
mod exchange_bounds;
mod upload_bounds;
mod matrix_bounds;
mod isa_bounds;
mod matrix_partition;
mod experts;
mod bpe;
mod iqdot;
#[path = "src/iqsign_kernel.rs"]
mod iqsign_kernel;
mod kdot;
mod pipeline;
mod prefill_bounds;
mod quant;
mod resident;
mod router;
mod trace_tile;
use experts::{exact_set, fits_pair, matrix, split_row, suffix_boundary_512};
use pipeline::{matched, owner, valid_cuts, Cursor, Window};

fn check_views() {
    // Use a wider independent calculation for both the payload end and
    // matrix product. Include partial matrices and complete, truncated and
    // overlong tensors at the target's signed and unsigned address limits.
    let limit = isize::MAX as u64;
    let edges = [
        0, 1, 2, 3, 17, 34, 3_342_336, 11_698_176, u32::MAX as u64,
        1u64 << 32, limit - 1, limit, limit + 1, usize::MAX as u64, u64::MAX,
    ];
    for offset in edges {
        for len in edges {
            for total in edges {
                let end = u128::from(offset) + u128::from(len);
                let whole = len > 0 && end <= u128::from(total.min(limit));
                assert_eq!(
                    resident::view(offset, len, total),
                    whole.then(|| (offset as usize, end as usize))
                );
                for width in edges {
                    for index in edges {
                        let relative = u128::from(index) * u128::from(width);
                        let valid = whole && width != 0 && len.is_multiple_of(width)
                            && relative < u128::from(len);
                        assert_eq!(
                            resident::matrix(offset, len, index, width, total),
                            valid.then(|| {
                                let start = u128::from(offset) + relative;
                                (start as usize, (start + u128::from(width)) as usize)
                            })
                        );
                    }
                }
            }
        }
    }
    // Cross a 32-bit boundary in the final slot of a 512-way bank.
    let width = 11_698_176u64;
    let bytes = width * 512;
    let end = bytes + 32;
    assert_eq!(
        resident::matrix(32, bytes, 511, width, end),
        (end <= limit).then(|| ((end - width) as usize, end as usize))
    );
    assert_eq!(resident::matrix(32, bytes, 512, width, end), None);
    assert_eq!(resident::matrix(32, bytes, 0, width, end - 1), None);
}

fn check_page_windows() {
    // Count absolute page indices with widened arithmetic independently
    // of the verified routine's relative skip and available byte counts.
    let max = isize::MAX as u64;
    let edges = [
        0, 1, 2, 3, 4095, 4096, 4097, 8191, 8192, 8193, 65536, 11_698_176,
        max - 1, max, max + 1, u64::MAX,
    ];
    for offset in edges {
        for len in edges {
            let start = u128::from(offset);
            let end = start + u128::from(len);
            for total in edges {
                for remaining in edges {
                    for page in edges {
                        let expected = if page == 0 || page > remaining || len == 0
                            || end > u128::from(total.min(max)) {
                            None
                        } else {
                            let p = u128::from(page);
                            let first = start / p;
                            let limit = first + u128::from(remaining) / p;
                            let last = end.min(limit * p);
                            let charge = (last.div_ceil(p) - first) * p;
                            Some((offset as usize, last as usize, charge as u64))
                        };
                        assert_eq!(resident::page_window(offset, len, total, remaining, page), expected);
                    }
                }
            }
        }
    }
    // Page-charge transitions with an unaligned expert and a partial page at EOF.
    assert_eq!(resident::page_window(4095, 2, 4097, 8191, 4096), Some((4095, 4096, 4096)));
    assert_eq!(resident::page_window(4095, 2, 4097, 8192, 4096), Some((4095, 4097, 8192)));
    assert_eq!(resident::page_window(4095, 2, 4096, 4096, 4096), None);
}

fn check_wave_pairs() {
    // Count the feasible widths by multiplication, independent of division.
    for pair in [0, 1u64, 3, 4096, 3_342_336, 11_698_176, 1 << 62, u64::MAX] {
        for count in 0..=32 {
            for n in 0..=count {
                let bytes = pair.saturating_mul(n as u64);
                for cache in [bytes.saturating_sub(1), bytes, bytes.saturating_add(1)] {
                    let width = (1..=count).rev().find(|&w| {
                        pair > 0 && (w == 1 || u128::from(pair) * w as u128 <= u128::from(cache))
                    });
                    assert_eq!(resident::wave_pairs(pair, cache, count), width.unwrap_or(0));
                }
            }
        }
    }
    let max = usize::MAX;
    assert_eq!(resident::wave_pairs(1, u64::MAX, max), max);
    assert_eq!(resident::wave_pairs(1, max as u64 - 1, max), max - 1);
    assert_eq!(resident::wave_pairs(u64::MAX, u64::MAX, max), 1);
}

fn check_partitions() {
    for (cuts, groups) in [
        (&[9, 18, 28][..], 28),
        (&[7, 17, 28], 28),
        (&[3, 5, 12, 24, 36], 36),
        (&[1, 2, 3, 4], 4),
        (&[u32::MAX], u32::MAX),
    ] {
        assert!(valid_cuts(cuts, groups));
        for g in (0..groups.min(64)).chain([groups - 1]) {
            assert_eq!(
                owner(cuts, groups, g),
                cuts.partition_point(|end| *end <= g)
            );
        }
    }
    for bad in [&[][..], &[0, 28], &[7, 7, 28], &[28, 14, 28], &[27], &[29]] {
        assert!(!valid_cuts(bad, 28));
    }
}

fn check_frontiers() {
    let mut c = Cursor {
        seq: 0,
        last: 0,
        end: 0,
    };
    for i in 0..4096 {
        assert!(c.admit(i + 1, 16 * i, 16, false, 1048576, 16, 7));
    }
    assert!(!c.admit(4097, 65536, 4, false, 1048576, 16, 7));
    assert!(!c.admit(4097, 65528, 4, false, 1048576, 16, 7));
    assert!(c.admit(4097, 65536, 4, true, 1048576, 16, 7));
    assert!(!c.admit(4097, 65537, 4, true, 1048576, 16, 7));
    assert!(!c.admit(4098, 65536, 4, true, 1048576, 16, 7));
    assert!(c.admit(4098, 65537, 4, true, 1048576, 16, 7));
    c.seq = u32::MAX;
    assert!(!c.admit(0, 65541, 1, true, 1048576, 16, 7));

    let mut w = Window {
        base: 2047,
        end: 2047,
        top: 2047,
        capacity: 4096,
        depth: 7,
    };
    assert!(!w.rewind(2046));
    assert!(w.append(2047, 8) && w.rewind(2050) && w.rewind(2048));
    assert!(!w.rewind(2047));
    assert!(w.append(2048, 1));
    assert!(!w.rewind(2047)); // top still 2055
    assert!(!w.append(2049, u32::MAX));
    assert_eq!((w.end, w.top), (2049, 2055));
    for width in 0..=7 {
        let draft: Vec<u32> = (0..width as u32).collect();
        for keep in 0..=width {
            let mut target = draft.clone();
            target.push(777);
            target[keep] = 999;
            let n = matched(&draft, &target);
            assert_eq!((n, target[n]), (keep, 999));
        }
    }
}

// Exhaust every ordered native set and ternary score vector for five
// experts. Sort independently by descending score, then lower ID.
fn check_sets() {
    for mut pattern in 0..3u32.pow(5) {
        let scores: [u32; 5] = std::array::from_fn(|_| {
            let v = pattern % 3;
            pattern /= 3;
            v
        });
        let mut reference = [0u32, 1, 2, 3, 4];
        reference.sort_by_key(|&i| (std::cmp::Reverse(scores[i as usize]), i));
        for mask in 1u32..32 {
            let ids: Vec<u32> = (0..5).filter(|i| mask & (1 << i) != 0).collect();
            let k = ids.len();
            let expected = reference[..k].iter().all(|id| ids.contains(id));
            assert_eq!(exact_set(&scores, &ids, k as u32), expected);
        }
    }
    for bad in [&[0, 0][..], &[1, 0], &[0, 3], &[0], &[]] {
        assert!(!exact_set(&[5, 4, 1], bad, 2));
    }
}

use router::key;

fn check_experiment() {
    let ipc = 16u64 << 20;
    let margin = 512u64 << 20;
    for bytes in [3_342_336u64, 11_698_176] {
        let full = bytes * 512;
        let transfer = bytes * 256;
        let cap = transfer + ipc + margin;
        assert!(fits_pair(full, 0, cap, cap, full, transfer, ipc, margin));
        assert!(!fits_pair(
            full,
            0,
            cap - 1,
            cap,
            full,
            transfer,
            ipc,
            margin
        ));
        assert!(!fits_pair(
            full,
            0,
            cap,
            cap - 1,
            full,
            transfer,
            ipc,
            margin
        ));
        assert!(!fits_pair(
            full,
            0,
            cap,
            cap,
            transfer - 1,
            transfer,
            ipc,
            margin
        ));
        assert!(!fits_pair(
            full,
            u64::MAX,
            cap,
            u64::MAX,
            full,
            transfer,
            ipc,
            margin
        ));
    }
    // Equal counts do not identify an explicit set. Compose a bijection
    // with stage cuts in packed-slot space for a non-contiguous plan.
    let packed = [0, 2, 5, 6, 1, 7, 3, 4];
    let slots = [0, 4, 1, 6, 7, 2, 3, 5];
    let cuts = [4, 6, 8];
    assert!(experts::valid_pool(&packed, &slots, 8) && valid_cuts(&cuts, 8));
    assert_eq!(slots.map(|s| owner(&cuts, 8, s)), [0, 1, 0, 2, 2, 0, 0, 1]);
    for i in 0..8 {
        let mut bad = packed;
        bad[i] = bad[(i + 1) % 8];
        assert!(!experts::valid_pool(&bad, &slots, 8));
        bad[i] = u32::MAX;
        assert!(!experts::valid_pool(&bad, &slots, 8));
    }
    assert!(!experts::valid_pool(&packed, &slots[..7], 8));
    assert!(!experts::valid_pool(&packed, &[0, 1, 2, 3, 4, 5, 6, 7], 8));
    assert_eq!(key(0.0), key(-0.0));
    assert!(key(-2.0) < key(-1.0) && key(-1.0) < key(0.0));
    let mut scores = [key(0.0); 512];
    let mut ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    assert!(exact_set(&scores, &ids, 10));
    scores[10] = key(0.0000001);
    assert!(!exact_set(&scores, &ids, 10));
    ids[9] = 10;
    assert!(exact_set(&scores, &ids, 10));
    ids[9] = 511; // wrong even if the kth margin is tiny
    assert!(!exact_set(&scores, &ids, 10));
    for moved in 0..=513 {
        let boundary = suffix_boundary_512(moved);
        assert_eq!(boundary.is_some(), (1..=15).any(|n| n * 32 == moved));
        if let Some(first) = boundary {
            for row in [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                [502, 503, 504, 505, 506, 507, 508, 509, 510, 511],
                [0, 1, 2, 3, first - 1, first, 508, 509, 510, 511],
            ] {
                let cut = split_row(&row, 10, 512, first).unwrap();
                let mut restored = [None; 10];
                // Helper finishes first. Preserve original per-slot products.
                for range in [cut..10, 0..cut] {
                    for j in range {
                        let (peer, local) = matrix(row[j], first, 512);
                        assert_eq!(peer, j >= cut);
                        assert!(restored[j]
                            .replace(local + if peer { first } else { 0 })
                            .is_none());
                    }
                }
                assert_eq!(restored.map(Option::unwrap), row);
            }
        }
    }
}

fn check_admission() {
    for used in 0..=513 {
        for n in 0..=513 {
            assert_eq!(admission::moved(used,n), (n>0 && used+n<=480).then_some(used+n));
            assert_eq!(admission::advance(used,n,36),(n>0 && used+n<=36).then_some(used+n));
        }
    }
    let bounds=[0,1,2,16<<20,512<<20,u64::MAX-1,u64::MAX];
    for b in bounds { for out in bounds { for inp in bounds {
        assert_eq!(admission::retained(b,out,inp),b.min(out.max(inp)));
        assert_eq!(admission::after_unload(b,out,inp),b.saturating_add(out).min(inp));
        for ipc in bounds {
        assert_eq!(admission::allocation(out,b,inp,ipc),out<=b && inp>0 && b as u128+inp as u128<=ipc as u128+out as u128);
        for reserve in bounds { for cap in bounds {
            let cost=b as i128-out as i128+inp as i128+ipc as i128;
            let ok=out<=b && cost+reserve as i128<=cap as i128;
            assert_eq!(admission::usage(b,out,inp,ipc,reserve,cap),ok.then_some(cost as u64));
        }}
    }}}}
}

fn check_bank_uploads(edges:&[usize]) {
    use upload_bounds::bank_advance;
    for &bytes in edges {
        for &written in edges {
            for &offset in edges {
                for &len in edges {
                    let end = offset as u128 + len as u128;
                    let valid = bytes > 0 && len > 0 && written == offset && end <= bytes as u128;
                    assert_eq!(bank_advance(bytes,written,offset,len),valid.then_some(end as usize));
                }
            }
        }
    }
    // Every partition of banks up to ten bytes. Before each extension
    // the cursor points at a stale byte. Only the final write makes
    // the entire bank eligible for publication.
    let mut chains = 0;
    for bytes in 1..=10usize {
        for cuts in 0..1usize<<(bytes-1) {
            let mut written = 0;
            let mut initialized = vec![false;bytes];
            for end in 1..=bytes {
                if end < bytes && cuts & (1<<(end-1)) == 0 { continue; }
                let len = end-written;
                assert_eq!(bank_advance(bytes,written,written+1,len),None);
                let next = bank_advance(bytes,written,written,len).unwrap();
                assert_eq!(next,end);
                assert!(!initialized[written]);
                for byte in &mut initialized[written..next] {
                    assert!(!*byte);
                    *byte = true;
                }
                assert_eq!(bank_advance(bytes,next,written,len),None);
                written = next;
                assert_eq!(written == bytes,initialized.iter().all(|&b|b));
            }
            assert_eq!(written,bytes);
            assert_eq!(bank_advance(bytes,written,written,1),None);
            chains += 1;
        }
    }
    println!("Passed {} bank upload bounds and {chains} contiguous upload sequences.",edges.len().pow(4));
}

fn check_uploads() {
    use upload_bounds::{pack_chunk, pack_tiles};
    // Compare the remainder-based scheduler against division in a
    // wider type, including the largest addressable offsets and lengths.
    let edges = [0,1,2,3,135,136,137,272,544,4096,8192,1<<20,1<<25,
                 u32::MAX as usize,usize::MAX-1,usize::MAX];
    check_bank_uploads(&edges);
    for group in edges {
        for available in edges {
            for bytes in edges {
                for pos in edges {
                    let valid = group != 0 && bytes > pos && available >= group
                        && bytes.is_multiple_of(group) && pos.is_multiple_of(group);
                    let expected = valid.then(|| {
                        let limit = available.min(bytes-pos) as u128;
                        (limit / group as u128 * group as u128) as usize
                    });
                    assert_eq!(pack_chunk(group,available,bytes,pos),expected);
                    let fits = matches!(group,136|272|544) && bytes != 0
                        && bytes.is_multiple_of(group) && pos.is_multiple_of(group)
                        && available <= u32::MAX as usize
                        && (pos as u128 + bytes as u128) <= available as u128;
                    assert_eq!(pack_tiles(group,pos,bytes,available),
                        fits.then(|| ((pos/group) as u32,(bytes/group) as u32)));
                }
            }
        }
    }
    let mut chunks = 0;
    for (k,n) in [(768,4096),(4096,768),(1536,7168),(7168,1536),(3072,24),(5632,120)] {
        for bytes in [17usize,34] {
            let rows = if n%16 == 0 {16} else {8};
            let tile = rows * bytes;
            let group = tile * (k/32);
            let single = group * (n/rows);
            let matrices = (u32::MAX as usize / single).min(512);
            let bank = single * matrices;
            for cap in [group,group+1,8<<20,32<<20] {
                let mut pos = 0;
                let mut next = 0;
                while pos < bank {
                    let len = pack_chunk(group,cap,bank,pos).unwrap();
                    let (base,count) = pack_tiles(tile,pos,len,bank).unwrap();
                    assert_eq!(base,next);
                    assert!(0 < len && len <= cap && len%group == 0);
                    assert!(pos+len == bank || len+group > cap);
                    next += count;
                    pos += len;
                    chunks += 1;
                }
                assert_eq!(next as usize*tile,bank);
                assert_eq!(pack_chunk(group,cap,bank,pos),None);
            }
        }
    }
    // Forward stores, checked independently of the inverse in packed_byte.
    // A byte touched twice is as much a layout error as a byte left stale.
    let mut covered = 0;
    for halves in [1usize,2] {
        for scale_bytes in [1usize,2] {
            let codes = 128 * halves * scale_bytes;
            let mut written = vec![0u8; 136 * halves * scale_bytes];
            for lane in 0..32 {
                for hi in 0..halves {
                    for upper in 0..scale_bytes {
                        let word = lane * halves * scale_bytes + hi + upper * halves;
                        for b in &mut written[4*word..4*word+4] { *b += 1; }
                    }
                    if lane % 4 == 0 {
                        let at = codes + (lane/4 + hi*8) * scale_bytes;
                        for b in &mut written[at..at+scale_bytes] { *b += 1; }
                    }
                }
            }
            assert!(written.iter().all(|&n| n == 1));
            covered += written.len();
        }
    }
    println!("Passed 65,536 chunk and tile boundary combinations, {chunks} planned chunks and {covered} packed bytes.");
}

fn check_exchange() {
    use exchange_bounds::{draft_window, packet_span};
    for n in 0usize..=1025 {
        let cap = [16usize,64,128,256,512].into_iter().find(|&w| w>=n).unwrap_or(512);
        assert_eq!(exchange_bounds::cuda_prompt_cap(n),cap);
    }
    for room in [0u64,1,1<<33,u64::MAX] {
        for draft in [0u64,1,1<<32,u64::MAX] {
            for target in [0u64,1,1<<32,u64::MAX] {
                assert_eq!(exchange_bounds::shared_target_room(room,draft,target),
                    u128::from(target)+u128::from(draft)<=u128::from(room));
            }
        }
    }
    for limit in [16u32,64,128,256,511,512,513,1024] {
        for rows in [0u32,1,15,16,17,255,256,257,511,512,513,u32::MAX] {
            for pos in [0u32,3576,3577,3584,4095,4096,u32::MAX] {
                let valid = matches!(limit,16|64|128|256|512) && rows>0 && rows<=limit;
                let end = u64::from(pos)+u64::from(rows);
                assert_eq!(exchange_bounds::draft_commit(pos,rows,7,4096,limit),
                    (valid && end+7<=4096).then_some(end as u32));
                assert_eq!(exchange_bounds::dflash_commit(pos,rows,7,4096,limit),
                    (valid && end+8<=4096).then_some(end as u32));
                assert_eq!(exchange_bounds::commit_cut(rows),rows-rows%16);
            }
        }
    }
    // Recompute the bounds with wider integers, including invalid edges.
    for jobs in [0u32,1,2,10,160,5120,40959,40960,40961,u32::MAX] {
        for active in [0,1,2,10,159,160,40960,jobs.saturating_sub(1),jobs,jobs.saturating_add(1),u32::MAX] {
            for width in [0,1,32,767,768,1535,1536,1537,u32::MAX] {
                let bytes = |n:u32| (u64::from(n)*u64::from(width)*4) as usize;
                let ok = (1..=40960).contains(&jobs) && (1..=jobs).contains(&active)
                    && (1..=1536).contains(&width);
                assert_eq!(packet_span(jobs,active,width),ok.then(|| (bytes(jobs),bytes(active))));
            }
        }
    }
    // Interleaved ownership with repeated experts. Pack and scatter in
    // reverse owner order. Byte patterns include NaNs and signed zero.
    for width in [32u32,768,1536] {
        let jobs = 160u32;
        let stride = width as usize * 4;
        let (full,_) = packet_span(jobs,jobs,width).unwrap();
        let input:Vec<u8> = (0..jobs*width).flat_map(|i| match i%7 {
            0 => 0x7fc00001u32,
            1 => 0x80000000u32,
            _ => i,
        }.to_le_bytes()).collect();
        let mut output = vec![0xff; full];
        for owner in (0..3).rev() {
            let slots:Vec<_> = (0..jobs as usize).filter(|i| (i*7%19)%3==owner).collect();
            let (_,packed) = packet_span(jobs,slots.len() as u32,width).unwrap();
            let mut packet = vec![0; packed];
            for (dst,&job) in packet.chunks_exact_mut(stride).zip(&slots) {
                dst.copy_from_slice(&input[job*stride..(job+1)*stride]);
            }
            for (src,&job) in packet.chunks_exact(stride).zip(&slots) {
                output[job*stride..(job+1)*stride].copy_from_slice(src);
            }
        }
        assert_eq!(output,input);
    }
    for pos in (0u32..=4097).chain([u32::MAX-1,u32::MAX]) {
        for rows in (0u32..=17).chain([u32::MAX]) {
            for depth in (0u32..=8).chain([u32::MAX]) {
                let end = u64::from(pos) + u64::from(rows);
                let ok = (1..=16).contains(&rows) && depth < 8 && end+u64::from(depth)<=4096;
                assert_eq!(draft_window(pos,rows,depth,4096),ok.then_some(end as u32));
            }
        }
    }
    for capacity in [4095,4096,131072,1<<20,(1<<20)+1,u32::MAX] {
        let pos=capacity-23;
        assert_eq!(draft_window(pos,16,7,capacity),(4096..=1048576).contains(&capacity).then_some(pos+16));
        assert_eq!(draft_window(pos+1,16,7,capacity),None);
    }
    println!("Passed expert packet spans, byte-preserving scatter and MTP window checks.");
}

fn check_dma() {
    use dma_bounds::{dma_chunk, dma_range, COUNT, HOST_BYTES, SLOT};
    assert_eq!((SLOT, COUNT, HOST_BYTES), (8 << 20, 2, 16 << 20));
    // Independent wider arithmetic. Include a transfer whose last byte is
    // exactly u64::MAX, a zero-byte transfer and a valid start with bad end.
    let sizes = [
        0, 1, 2, 32 << 10, 128 << 10, SLOT - 1, SLOT, SLOT + 1,
        HOST_BYTES - 1, HOST_BYTES, HOST_BYTES + 1, 4 * SLOT, 4 * SLOT + 127,
        isize::MAX as usize, usize::MAX,
    ];
    let bases = [0, 0x1234, u64::MAX - SLOT as u64, u64::MAX - 1, u64::MAX];
    let limit = u128::from(u64::MAX);
    for base in bases {
        for cap in sizes {
            for off in sizes {
                for n in sizes {
                    let start = u128::from(base) + off as u128;
                    let ok = off as u128 + n as u128 <= cap as u128
                        && start <= limit && start + n as u128 <= limit + 1;
                    assert_eq!(dma_range(base, cap, off, n), ok.then_some(start as u64));
                }
            }
        }
        for n in sizes {
            let count = n.div_ceil(SLOT);
            for i in [0, 1, 2, count.saturating_sub(1), count, usize::MAX] {
                for first in [0, 1, 2, usize::MAX] {
                    let off = i as u128 * SLOT as u128;
                    let expected = if first < 2 && off < n as u128
                        && base as u128 + n as u128 <= limit + 1 {
                        Some((
                            (base as u128 + off) as u64,
                            if (i & 1) == first { 0 } else { SLOT },
                            (n - off as usize).min(SLOT),
                        ))
                    } else {
                        None
                    };
                    assert_eq!(dma_chunk(base, n, first, i), expected);
                }
            }
        }
    }
    // Traverse adjacent writes, carrying the cursor across zero, short,
    // exact and partial final chunks. No large scratch allocation needed.
    for initial in 0..COUNT {
        let mut next = initial;
        let mut previous = [None; COUNT];
        let mut submitted = 0usize;
        for n in sizes.into_iter().filter(|&n| n <= 5*SLOT) {
            let first = next;
            let mut copied = 0;
            for i in 0..n.div_ceil(SLOT) {
                let (dst, host, len) = dma_chunk(0x1234, n, first, i).unwrap();
                assert_eq!((dst, host), (0x1234 + copied as u64, next*SLOT));
                assert_eq!(previous[next], submitted.checked_sub(2));
                assert!(host + len <= HOST_BYTES && len > 0 && len <= SLOT);
                previous[next] = Some(submitted);
                copied += len;
                submitted += 1;
                next = 1 - next;
            }
            assert_eq!(copied, n);
        }
    }
    println!("Passed CUDA upload byte ranges, chunk tails and two-slot reuse across transfers.");
}

fn check_cuda_bundle() {
    use cuda_matrix_bounds::{bundle, router_writer};
    let gpu = include_str!("device/bundle.rs").split_whitespace().collect::<String>();
    assert!(gpu.contains("piece!(8);piece!(12);piece!(16);piece!(20);piece!(24);piece!(28);"));
    assert!(gpu.contains("letrow=batch*16+part*2;"));
    assert!(gpu.contains("write(out,lower);write(out+8*stride,upper);"));
    assert!(gpu.contains("letc=c+8*blocks*8;lets=s+8*blocks;"));
    let mut cells = 0;
    for (h,a) in [(24,4096),(40,8192)] {
        let recurrent = [h*128,h*384,h*192,h*64,h,h*3];
        assert_eq!(recurrent.iter().sum::<u32>(),h*772);
        let attention = [a,256,256,128];
        let partial = [8, 16, 24, 64, 72, 120];
        for ns in [&recurrent[..],&attention,&partial] {
            let mut rank = 0;
            for (i,&n) in ns.iter().enumerate() {
                for t in 0..n.div_ceil(64) {
                    assert_eq!(bundle(ns,rank),Some((i,t)));
                    rank += 1;
                }
            }
            assert_eq!(bundle(ns,rank),None);
            assert_eq!(bundle(ns,u32::MAX),None);
            for rows in (1..=16u32).chain([17,32,127,128,129,256,512,1024,2048,4095,4096]) {
                let grid = ns.iter().map(|&n|matrix_bounds::matrix_grid(n,rows,0,64,128).unwrap())
                    .sum::<u32>();
                assert_eq!(grid,rank*rows.div_ceil(8));
                let k=if h==24 {3072} else {5632};
                let paired=vocab_bounds::mixer16(rows,k,grid);
                assert_eq!(paired,(rows%16==0).then_some(rank*(rows/16)));
                if let Some(groups)=paired {
                    assert_eq!((groups-1)/rank,(rows-1)/16);
                    assert_eq!((groups-1)%rank,(grid-1)%rank);
                }
                if rows>32 {
                    // Check first and last groups at prompt scale without
                    // allocating an entire output matrix for each case.
                    assert_eq!(bundle(ns,(grid-1)%rank),Some((ns.len()-1,(ns[ns.len()-1]-1)/64)));
                    assert_eq!((grid-1)/rank,(rows-1)/8);
                    continue;
                }
                let width=ns.iter().sum::<u32>();
                let mut written=vec![false;(rows*width) as usize];
                for block in 0..grid {
                    let (i,tile)=bundle(ns,block%rank).unwrap();
                    let n=ns[i];
                    let off=ns[..i].iter().sum::<u32>();
                    let (base,stride)=if ns.len()==4 {(rows*off,n)} else {(off,width)};
                    for tid in 0..128 {
                        let start=tile*64+tid/32*16;
                        if start>=n {continue;}
                        let col=start+tid%32/4;
                        assert!(col<n);
                        let row=block/rank*8+tid%4*2;
                        if let Some(groups)=paired {
                            // Invert the paired grid for each original CTA.
                            // Verify the descriptor, tile and writer row before
                            // the ordinary output stride and uniqueness checks.
                            let half=block/rank%2;
                            let group=block/rank/2*rank+block%rank;
                            assert!(group<groups);
                            assert_eq!(bundle(ns,group%rank),Some((i,tile)));
                            assert_eq!(row,group/rank*16+tid%4*2+half*8);
                            assert!(row+1<rows);
                        }
                        for r in [row,row+1].into_iter().filter(|&r|r<rows) {
                            for c in [col,col+8].into_iter().filter(|&c|c<n) {
                                let index=(base+r*stride+c) as usize;
                                assert!(!written[index]);
                                written[index]=true;
                            }
                        }
                    }
                }
                assert!(written.iter().all(|&x|x));
                cells+=written.len();
            }
        }
    }
    for rows in (4..=16u32).chain([17,127,128,129,4095,4096]) {
        for group in 0..rows.div_ceil(4)*128 {
            for warp in 0..4 {
                for local in 0..4 {
                    let row=group/128*4+local;
                    let col=group%128*4+warp;
                    assert_eq!(router_writer(rows,row,col),
                        (row<rows).then_some((group,warp*32,local)));
                }
            }
        }
    }
    assert_eq!(router_writer(3,0,0),None);
    assert_eq!(router_writer(4097,0,0),None);
    assert_eq!(router_writer(4,0,512),None);
    println!("Passed {cells} mixer cells with interleaved and separate output strides, and CUDA router grids.");
}

fn check_cuda_pack() {
    use cuda_matrix_bounds::{all_finite, combine, pack_writer, packed, selectors, suppliers};
    // Tie the mirror to the device expression before accepting the tests.
    let gpu=include_str!("device/matrix.rs").split_whitespace().collect::<String>();
    let model=include_str!("cuda_matrix_bounds.rs").split_whitespace().collect::<String>();
    let assignment=|text:&str,marker:&str| {
        text.split_once(marker).unwrap().1.split([';','}']).next().unwrap().to_owned()
    };
    for field in ["letlo=", "lethi="] {
        assert_eq!(assignment(&gpu,field),assignment(&model,field));
    }
    assert!(gpu.contains(&assignment(&model,"letresult=")));
    assert!(gpu.contains("in(reg32)0x0302_0100u32,in(reg32)0x0c08_0604u32,"));
    assert!(gpu.contains("in(reg32)s,in(reg32)(s^0x8888)"));
    let subtraction="((pos|0x8080_8080)-neg)^0x8080_8080";
    assert!(gpu.contains(subtraction) && model.contains(subtraction));
    assert!(all_finite(&[]));
    for exponent in 0..=255 {
        for sign in [0,1<<31] {
            for mantissa in [0,1,0x400000,0x7fffff] {
                let input=[0x80000000, sign | exponent<<23 | mantissa, 0x7f7fffff];
                assert_eq!(all_finite(&input),input.into_iter().all(|v|f32::from_bits(v).is_finite()));
            }
        }
    }
    for count in 0..=33 {
        for tile in 0..=count {
            for lane in 0..32 {
                let writer = pack_writer(count,tile,lane);
                if tile == count {
                    assert!(writer.is_none());
                } else {
                    let (g,t) = writer.unwrap();
                    assert_eq!((g*8+(t>>5), t&31),(tile,lane));
                }
            }
        }
    }
    assert_eq!(pack_writer(1,0,32),None);
    assert_eq!(pack_writer(u32::MAX,u32::MAX-1,31),Some((536870911,223)));
    for mx in [false,true] {
        let mut seen=std::collections::BTreeSet::new();
        for lane in 0..32 {
            for frag in 0..4 {
                let (row,job) = gpu_bounds::mma_coord(lane,frag).unwrap();
                for k in 0..32 {
                    let (al,ar,bl,br) = suppliers(lane,frag,k).unwrap();
                    let (byte,half,scale)=packed(mx,row,k).unwrap();
                    assert_eq!((bl/4,(bl%4+br*4)*4+k%4),(job,k));
                    if mx {
                        let nibble=(al*2+ar%2)*8+ar/2*4+k%4;
                        assert_eq!((byte*2+half,scale),(nibble,256+row));
                    } else {
                        assert_eq!((byte,half,scale),((al*4+ar)*4+k%4,0,512+2*row));
                    }
                    if job==0 { assert!(seen.insert((byte,half))); }
                }
            }
        }
        assert_eq!(seen.len(),512);
        assert!(packed(mx,16,0).is_none() && packed(mx,0,32).is_none());
        let mut narrow=std::collections::BTreeSet::new();
        for row in 0..8 {
            for k in 0..32 {
                let (byte,half,scale)=cuda_matrix_bounds::compact(mx,row,k).unwrap();
                let (full,side,_)=packed(mx,row,k).unwrap();
                if mx {
                    assert_eq!(byte,full/8*4+full%4);
                } else {
                    assert_eq!(byte/4,(full/16)*2+k/16);
                }
                assert_eq!(half,side);
                assert_eq!(scale,(128+row)*if mx {1} else {2});
                assert!(narrow.insert((byte,half)));
            }
        }
        assert_eq!(narrow.len(),256);
    }
    assert!(suppliers(0,0,32).is_none());
    // Model generic PRMT. Selectors 8..15 request sign extension of a
    // nonnegative table byte and therefore give zero. Check every quartet
    // of signed nibbles, in each half independently.
    fn permute(s:u32)->u32 {
        let table = [0,1,2,3,4,6,8,12,0,0,0,0,0,0,0,0];
        u32::from_le_bytes(std::array::from_fn(|j|table[((s>>(j*4))&15) as usize]))
    }
    for low in 0..=65535u32 {
        let high = low ^ 0xaaaa;
        let raw=u32::from_le_bytes(std::array::from_fn(|j| {
            (((low>>(4*j))&15) | (((high>>(4*j))&15)<<4)) as u8
        }));
        let pair=selectors(raw);
        assert_eq!(pair,low | (high<<16));
        for (s,v) in [(pair,raw),(pair>>16,raw>>4)] {
            assert_eq!(combine(permute(s),permute(s^0x8888)),device_bounds::proj_mx(v));
        }
    }
    println!("Passed CUDA pack geometry, 8192 MMA operands, 65536 selector pairs and finite masks.");
}

fn check_mma_groups() {
    use gpu_bounds::{group_span, mma_coord, mma_fragment};
    let mut written = [[false; 8]; 16];
    for lane in 0..32 {
        for frag in 0..4 {
            let (row,col) = mma_coord(lane,frag).unwrap();
            assert_eq!(mma_fragment(row,col),Some((lane,frag)));
            let cell = &mut written[row as usize][col as usize];
            assert!(!*cell);
            *cell = true;
        }
    }
    assert!(written.iter().flatten().all(|&seen| seen));
    for tail in 1..=8 {
        for row in 0..16 {
            for col in 0..tail {
                let (lane,frag) = mma_fragment(row,col).unwrap();
                assert_eq!(mma_coord(lane,frag),Some((row,col)));
            }
        }
    }
    for bad in [32,u32::MAX] {
        assert_eq!(mma_coord(bad,0),None);
        assert_eq!(mma_coord(0,bad),None);
        assert_eq!(mma_fragment(bad,0),None);
        assert_eq!(mma_fragment(0,bad),None);
    }
    assert_eq!(mma_coord(0,4),None);
    assert_eq!(mma_fragment(16,0),None);
    assert_eq!(mma_fragment(0,8),None);

    // Cover every admitted run and each adjacent one-past failure.
    for total in 0..=160 {
        for start in 0..=total {
            let available = total-start;
            assert_eq!(group_span(start,0,total),None);
            assert_eq!(group_span(start,available+1,total),None);
            for remaining in 1..=available {
                assert_eq!(group_span(start,remaining,total),Some(remaining.min(8)));
            }
        }
        assert_eq!(group_span(total+1,1,total),None);
    }
    assert_eq!(group_span(0,1,161),None);
    assert_eq!(group_span(usize::MAX,1,160),None);
    assert_eq!(group_span(1,usize::MAX,160),None);
    assert_eq!(group_span(1,1,usize::MAX),None);
}

fn check_trace_tiles() {
    use trace_tile::next;
    for width in 1..=16 {
        // All remaining lengths in both current families' 4096-token window.
        for pos in 0..4096 {
            let rows = width.min(4096-pos);
            assert_eq!(next(pos,4096,width,4096),Some((pos+rows,rows*262144)));
        }
        for total in [1,7,8,15,16,17,31,32,63,127,128,129,255,256,257,4095,4096,65537] {
            let mut pos = 0;
            let mut bytes = 0u64;
            for start in (0..total).step_by(width) {
                assert_eq!(pos,start);
                let (end,values) = next(pos,total,width,total).unwrap();
                assert_eq!(end,total.min(start+width));
                bytes += 4*values as u64;
                assert_eq!(bytes,end as u64*1048576);
                pos=end;
            }
            assert_eq!(pos,total);
            assert_eq!(next(pos,total,width,total),None);
            assert_eq!(next(0,total,width,total-1),None);
        }
    }
    for bad in [0,17,usize::MAX] {
        assert_eq!(next(0,1,bad,4096),None);
    }
    assert_eq!(next(0,0,1,4096),None);
    assert_eq!(next(usize::MAX-1,usize::MAX,16,usize::MAX),Some((usize::MAX,262144)));
}

fn check_device_bounds() {
    for total in [1usize, 17, 2047, 2048, 2049, 2561, 4096, 4115, 131072, usize::MAX] {
        for window in [0usize, 1, 2048, usize::MAX] {
            for at in [0, total.saturating_sub(window), total - 1, total] {
                for n in [0, 1, 512, total - at, usize::MAX] {
                    let got = device_bounds::draft_tile(at,n,total,window);
                    assert_eq!(got.is_some(), n > 0 && n <= total - at);
                    if let Some(v) = got {
                        let end = at + n;
                        let keep = window != 0 && end > total.saturating_sub(window);
                        assert_eq!(v.capture, keep);
                        assert_eq!(v.enter, keep && window <= total - at);
                        assert_eq!(v.feed, end < total && (window == 0 || keep));
                    }
                }
            }
        }
    }
    for free in [0, (8u64<<30)-1, 8<<30, (8<<30)+4095, (8<<30)+4096, 64<<30, u64::MAX] {
        for commit in [0, 8<<30, (8<<30)+8191, 16<<30, u64::MAX] {
            for limit in [0, 4095, 4096, 49152<<20, u64::MAX] {
                for page in [0,1,4096,65536,u64::MAX] {
                    let room = free.min(commit).saturating_sub(8<<30).min(limit);
                    assert_eq!(device_bounds::pin_budget(free,commit,limit,page),
                        room.checked_div(page).unwrap_or(0)*page);
                }
            }
        }
    }
    use device_bounds::{bank_chunk, history, proj_mx, reserve};
    // Word offsets include alignment slack. The oracle uses u128 to catch
    // even a maliciously large length that would wrap a u64 addition.
    for i in 0..64 {
        for cursor in [i, u32::MAX - i] {
            for words in [0u64, 1, 15, 16, 17, 32, 63, u32::MAX as u64, u64::MAX] {
                let start = u128::from(cursor).div_ceil(16) * 16;
                let end = start + u128::from(words);
                let expected = (words > 0 && end <= u32::MAX as u128)
                    .then_some((start as u32, end as u32));
                assert_eq!(reserve(cursor, words), expected);
            }
        }
    }
    for rows in (0..=17).chain([127,128,129,256,1024,4095,4096,4097,u32::MAX]) {
        for rollback in 0..=64 {
            let shape = history(rows, rollback);
            assert_eq!(shape.is_some(), (1..=4096).contains(&rows) && rollback < 64);
            if let Some((slots, cols)) = shape {
                assert_eq!(slots, rollback + 1);
                assert_eq!(cols, rollback + rows + 4);
                // Cross each boundary and compare the surviving prefix.
                for pos in [0, 1, slots - 1, cols - 1, 65536] {
                    for age in 1..=rollback {
                        assert_ne!(pos % slots, (pos + age) % slots);
                    }
                    for age in 1..=rollback + rows + 3 {
                        assert_ne!(pos % cols, (pos + age) % cols);
                    }
                }
            }
        }
    }
    for bytes in [0u64, 1, 4, 17, 34, 3342336, 11698176, 23396352, 4294967292, 1<<32, u64::MAX] {
        for limit in [0, 1, bytes.saturating_sub(1), bytes, 1<<30, 1<<32, u64::MAX] {
            for remaining in [0, 1, 2, 511, 512, u32::MAX] {
                let fit = limit.min(4294967292).checked_div(bytes).unwrap_or(0);
                let count = fit.min(u64::from(remaining));
                let expected = (count > 0 && bytes.is_multiple_of(4))
                    .then(|| (count as u32, (bytes * count) as u32));
                assert_eq!(bank_chunk(bytes, remaining, limit), expected);
            }
        }
    }
    // Detect source drift between the proof mirror and the independent
    // device program before interpreting the bit-vector theorem as evidence.
    fn normalized(src: &str) -> String {
        src.lines().map(|l| l.split("//").next().unwrap()).collect::<String>()
            .split_whitespace().collect()
    }
    fn rhs<'a>(src: &'a str, marker: &str) -> &'a str {
        src.split_once(marker).unwrap().1.split_once(';').unwrap().0
    }
    let device = normalized(include_str!("device/src/projection.rs"));
    let mirror = normalized(include_str!("device_bounds.rs"));
    let gpu = device.split_once("fnproj_mx(v:u32)").unwrap().1;
    let cpu = mirror.split_once("fnproj_mx(v:u32)").unwrap().1;
    for field in ["lo", "mid", "high", "sign", "positive"] {
        let marker = format!("let{field}:u32=");
        assert_eq!(rhs(gpu, &marker), rhs(cpu, &marker));
    }
    assert_eq!(rhs(gpu, "return"), rhs(cpu, "letresult:u32="));
    let codes: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    for n in 0u32..=65535 {
        let lanes: [u8; 4] = std::array::from_fn(|i| ((n >> (4 * i)) & 15) as u8);
        let expect = u32::from_le_bytes(lanes.map(|v| codes[v as usize] as u8));
        let lo = u32::from_le_bytes(lanes);
        assert_eq!(proj_mx(lo), expect);
        assert_eq!(proj_mx(lo | 0xf0f0_f0f0), expect);
    }
}

fn check_rnn_prepare() {
    let mut writes=0;
    for heads in [12usize,24,40] {
        for rows in [17usize,255,256,257,2048,4095,4096] {
            let stride=heads*704;
            let groups=rows*heads/2;
            assert_eq!(groups*8,rows*4*heads);
            // Enumerate physical normalization stores for representative
            // rows including the first and last launch boundaries.
            for row in [0,rows/2,rows-1] {
                let mut seen=vec![false;stride];
                for group in row*heads/2..(row+1)*heads/2 {
                    assert!(group<groups);
                    for tid in 0..256 {
                        let vector=group*8+tid/32;
                        let base=(vector/(heads*4))*stride+(vector%(heads*4))*128+tid%32;
                        for reg in 0..4 {
                            let word=base+reg*32-row*stride;
                            assert!(!seen[word]);
                            seen[word]=true;
                            writes+=1;
                        }
                    }
                }
                // rnn_update consumes three update keys in order, then
                // the query. Its three 64-channel value banks are intact.
                for step in 0..4 {
                    let bank=(step+1)%4;
                    for head in 0..heads {
                        let first=bank*heads*128+head*128;
                        assert!(seen[first..first+128].iter().all(|&x|x));
                        if step<3 {
                            let first=heads*512+step*heads*64+head*64;
                            assert!(seen[first..first+64].iter().all(|&x|!x));
                        }
                    }
                }
            }
        }
    }
    println!("Passed {writes} recurrent normalization stores with disjoint value banks.");
}

fn check_attention() {
    use attention_bounds::attention_window;
    for heads in [24u32,40] {
        for rows in 1..=4096 {
            let prep=recurrence_bounds::prepare_grid(rows,heads).unwrap();
            let scan=recurrence_bounds::recurrence_grid(rows,heads).unwrap();
            assert_eq!(prep*512,rows*heads*704);
            assert_eq!(scan*2,heads*64);
        }
        assert_eq!(recurrence_bounds::prepare_grid(4097,heads),None);
        assert_eq!(recurrence_bounds::recurrence_grid(0,heads),None);
    }
    let mut windows=0;
    let mut scores=0;
    let mut values=0;
    for heads in [8u32,16,32] {
        for rows in 1..=4096 {
            for pos in [0,4096-rows] {
                let mut covered=0;
                for start in (0..rows).step_by(256) {
                    assert_eq!(start,covered);
                    let (count,end,parts)=attention_window(pos,rows,start,heads).unwrap();
                    assert_eq!(count,(rows-start).min(256));
                    covered+=count;
                    assert_eq!(end,pos+covered);
                    assert_eq!(parts,end.min(2048).div_ceil(64));
                    let reuse=attention_reuse_bounds::attention_reuse_grid(count,heads,end.min(2048));
                    // The generic window supports eight heads, the CUDA reuse
                    // dispatch deliberately leaves that shape on the original path.
                    if heads==8 {
                        assert_eq!(reuse,None);
                    } else {
                        let (score,value)=reuse.unwrap();
                        assert_eq!(value*4,count*heads);
                        assert_eq!(score,value*parts);
                    }
                    windows+=1;
                }
                assert_eq!(covered,rows);
                assert_eq!(attention_window(pos,rows,rows,heads),None);
            }
        }
        // Compare physical stores in the first and last causal rows of
        // a tile with independent row-major score and gather addresses.
        for (pos,rows,start) in [(0,17,0),(47,17,0),(48,17,0),(0,256,0),
            (0,257,256),(1792,257,0),(1792,257,256),(2040,33,0),(0,4096,3840)] {
            let (count,end,parts)=attention_window(pos,rows,start,heads).unwrap();
            let stride=end.min(2048).div_ceil(8);
            for row in (0..count).filter(|&r|r==0 || r+1==count) {
                let keys=(pos+start+row+1).min(2048);
                let mut seen=vec![false;(heads*2048) as usize];
                let mut gathered=vec![false;(heads*parts*256) as usize];
                for q in row*(heads/4)..(row+1)*(heads/4) {
                    for group in q*stride..(q+1)*stride {
                        let base=(group/stride)*4;
                        for tid in (0..256).step_by(32) {
                            let key=(group%stride)*8+tid/32;
                            if key>=keys {continue;}
                            for slot in 0..4 {
                                let dst=base*2048+key+slot*2048;
                                let head=(q%(heads/4))*4+slot;
                                assert_eq!(dst,(row*heads+head)*2048+key);
                                let cell=&mut seen[(dst-row*heads*2048) as usize];
                                assert!(!*cell);
                                *cell=true;
                                scores+=1;
                            }
                        }
                    }
                    for group in q*parts..(q+1)*parts {
                        let base=(group/parts)*4;
                        let chunk=group%parts;
                        for tid in 0..256 {
                            for slot in 0..4 {
                                let dst=if parts==1 {base*256+tid+slot*256}
                                    else {(base*parts+chunk)*256+tid+slot*parts*256};
                                let head=(q%(heads/4))*4+slot;
                                assert_eq!(dst,((row*heads+head)*parts+chunk)*256+tid);
                                let cell=&mut gathered[(dst-row*heads*parts*256) as usize];
                                assert!(!*cell);
                                *cell=true;
                                values+=1;
                            }
                        }
                    }
                }
                assert!(seen.iter().enumerate().all(|(i,&b)|b==(i%2048<keys as usize)));
                assert!(gathered.into_iter().all(|b|b));
            }
        }
    }
    for (pos,rows,start,heads) in [(0,0,0,16),(0,4097,0,16),(1048576,1,0,32),(1048575,2,0,32),
        (1,32,0,4),(0,1,0,64),(u32::MAX,2,1,16),(2,u32::MAX,0,32),(0,1,u32::MAX,16)] {
        assert_eq!(attention_window(pos,rows,start,heads),None);
    }
    assert_eq!(attention_window(1,4095,17,16),Some((256,274,5)));
    for cap in [4096,8192,65535,65536,131072,262144,524288,1048576] {
        assert_eq!(attention_window(cap-512,512,256,16),Some((256,cap,32)));
    }
    println!("Passed {windows} attention windows, {scores} score stores and {values} value stores.");
}

fn check_prompt_groups() {
    for rows in 1..=4096u32 {
        for n in [16u32,48,64,80,3072,5632,262144] {
            for reuse in [false,true] {
                let span = if reuse {32} else {16};
                assert_eq!(matrix_bounds::packed_grid(n,rows,reuse),Some(n.div_ceil(64)*rows.div_ceil(span)));
            }
        }
    }
    assert!(matrix_bounds::packed_grid(15,16,true).is_none());
    assert!(matrix_bounds::packed_grid(64,4097,false).is_none());
    use matrix_bounds::{grouped_grid,grouped_layout,grouped_limit,matrix_grid};
    let mut grids=0;
    let mut rejected=0;
    for rows in [1,8,16,17,32,64,127,128,129,256,511,512,1024,2048,4095,4096u32] {
        let jobs=rows*10;
        for (cols,threads) in [(32,64),(64,32),(64,64),(64,128),(64,256),(128,256)] {
            for n in [1,8,63,64,65,768,1536,3072,5632,7168,22528,131072,262144u32] {
                let expected=|batches:u32| {
                    let count=u64::from(n.div_ceil(cols))*u64::from(batches);
                    (count*u64::from(threads)<=u64::from(u32::MAX)).then_some(count as u32)
                };
                assert_eq!(matrix_grid(n,rows,0,cols,threads),expected(rows.div_ceil(8)));
                for mode in [1,2] {
                    assert_eq!(matrix_grid(n,jobs,mode,cols,threads),expected(jobs));
                    rejected+=usize::from(expected(jobs).is_none());
                }
                let limit=jobs.min((jobs+7*512)/8);
                assert_eq!(grouped_grid(n,jobs,512,cols,threads),expected(limit));
                rejected+=usize::from(expected(limit).is_none());
                grids+=4;
            }
        }
    }
    assert!(rejected>0);
    for jobs in [0,40961,u32::MAX] {
        assert_eq!(grouped_layout(jobs),None);
        assert_eq!(grouped_grid(768,jobs,512,64,128),None);
    }
    for experts in [0,513,u32::MAX] {
        assert_eq!(grouped_limit(160,experts),None);
        assert_eq!(grouped_grid(768,160,experts,64,128),None);
    }
    // Mirror the three dispatches and compare the emitted records to
    // stable per-expert buckets, including a partial final histogram row.
    let mut cases=0;
    for jobs in [1,7,8,9,127,128,129,160,170,511,512,513,1280,10240,40950,40960u32] {
        let (hist,meta,words)=grouped_layout(jobs).unwrap();
        assert_eq!((hist,meta),(jobs.div_ceil(128)*512,hist+1024));
        assert_eq!(words,grouped_limit(jobs,512).unwrap()*10);
        assert!(words/10<=hist && meta+words<=220544);
        for experts in [1,2,7,64,511,512u32] {
            let bound=grouped_limit(jobs,experts).unwrap();
            assert_eq!(bound,jobs.min((jobs+7*experts)/8));
            let mut table=vec![0u32;meta as usize];
            let mut records=vec![u32::MAX;words as usize];
            let mut buckets=vec![Vec::new();512];
            let ids=(0..jobs).map(|j| ((j*37+j/7)%experts) as usize).collect::<Vec<_>>();
            for (job,&e) in ids.iter().enumerate() {
                table[(job/128)*512+e]+=1;
                buckets[e].push(job as u32);
            }
            for count in records.iter_mut().skip(1).step_by(10) {*count=0;}
            let mut active=0;
            let starts=hist as usize;
            for e in 0..512 {
                let mut total=0;
                for at in (e..starts).step_by(512) {
                    let count=table[at];
                    table[at]=total;
                    total+=count;
                }
                table[starts+e]=active;
                table[starts+512+e]=total;
                active+=total.div_ceil(8);
            }
            assert!(active<=bound && active*10<=words);
            for (job,&e) in ids.iter().enumerate() {
                let start=(job/128)*128;
                let rank=table[(job/128)*512+e]+ids[start..job].iter().filter(|&&id|id==e).count() as u32;
                let record=(table[starts+e]+rank/8) as usize*10;
                if rank%8==0 {
                    records[record]=e as u32;
                    records[record+1]=(table[starts+512+e]-rank).min(8);
                }
                let word=record+2+(rank%8) as usize;
                assert_eq!(records[word],u32::MAX);
                records[word]=job as u32;
            }
            let mut groups=records.chunks_exact(10);
            for (e,bucket) in buckets.iter().enumerate() {
                for jobs in bucket.chunks(8) {
                    let record=groups.next().unwrap();
                    assert_eq!(&record[..2],&[e as u32,jobs.len() as u32]);
                    assert_eq!(&record[2..2+jobs.len()],jobs);
                }
            }
            assert_eq!(groups.len(),(words/10-active) as usize);
            assert!(groups.all(|record|record[1]==0));
            cases+=1;
        }
    }
    println!("Passed {grids} prompt grids including {rejected} rejected overflows and {cases} compact expert layouts.");
}

fn check_native_tiles() {
    use isa_bounds::*;
    let mut geometries = 0usize;
    for kind in [0, CUDA_IMMA, AMD_WMMA, AMD_MFMA, INTEL_DPAS, APPLE_SIMD, APPLE_TENSOR, 7, u32::MAX] {
        for columns in [0, 16, 32, 64, 96, 128, 256, u32::MAX] {
            for threads in [0, 16, 32, 64, 96, 128, 192, 256, 512, u32::MAX] {
                let expected=matches!((kind,columns,threads),
                    (CUDA_IMMA,32,64) | (CUDA_IMMA,64,128) | (CUDA_IMMA,128,256)
                    | (AMD_WMMA,64,128) | (AMD_MFMA,64,256) | (INTEL_DPAS,64,64)
                    | (APPLE_SIMD,64,128) | (APPLE_TENSOR,64,32));
                assert_eq!(native_tile(kind,columns,threads),expected);
                geometries+=1;
            }
        }
    }
    let mut cells=0;
    for (columns,threads) in [(32u32,64u32),(64,128),(128,256)] {
        let mut seen=std::collections::BTreeSet::new();
        for tid in 0..threads {
            for reg in 0..4 {
                let (weight,job)=gpu_bounds::mma_coord(tid%32,reg).unwrap();
                let col=tid/32*16+weight;
                assert_eq!(cuda_writer(columns,job,col),Some((tid,reg)));
                assert!(seen.insert((job,col)));
                cells+=1;
            }
        }
        assert_eq!(seen.len(),(8*columns) as usize);
        assert_eq!(cuda_writer(columns,0,columns),None);
        assert_eq!(cuda_writer(columns,8,0),None);
        for n in [1,24,31,32,33,40,63,64,65,72,120,127,128,129,768,1536,3072,5632,7168,22528,262144] {
            for rows in 1..=16u32 {
                let tiles=u32::div_ceil(n,columns);
                for mode in 0..=2 {
                    let jobs=if mode==0 {rows} else {10*rows};
                    let groups=if mode==0 {rows.div_ceil(8)} else {jobs};
                    assert_eq!(matrix_bounds::matrix_grid(n,jobs,mode,columns,threads),Some(tiles*groups));
                }
            }
        }
    }
    for (columns,threads) in [(16,32),(32,32),(32,128),(128,128),(128,512),(256,512)] {
        assert!(matrix_bounds::matrix_grid(1,1,0,columns,threads).is_none());
        assert!(!native_tile(CUDA_IMMA,columns,threads));
    }
    let mut direct=0;
    for tid in 0..256 {
        let column=tid>>2;
        for width in [8,16,32,64] {
            let mut seen=[false;4];
            for mask in [0,1,2,3] {
                let peer=tid^mask;
                assert!(peer/width==tid/width && peer>>2==column);
                seen[(peer&3) as usize]=true;
            }
            assert!(seen.into_iter().all(|v|v));
        }
        for word in [tid&3,(tid&3)+4] {
            for byte in 0..4 {
                assert_eq!(dot_source(column,4*word+byte),Some((tid,word,byte)));
                direct+=1;
            }
        }
    }
    assert_eq!(dot_source(64,0),None);
    assert_eq!(dot_source(63,32),None);
    let mut panels=0;
    let mut amd_outputs=0;
    // Enumerate actual lane and register ranges rather than using
    // the inverse writer formula to generate its own inputs.
    for (layout,wave,rounds,bytes,regs) in [(0,64,2,4,4),(1,64,1,8,4),(2,32,2,8,8),(3,32,2,16,8)] {
        let mut seen=std::collections::BTreeSet::new();
        for round in 0..rounds {
            for lane in 0..wave {
                let replica=if layout==3 {lane>>4} else {0};
                for byte in 0..bytes {
                    let axis=lane&15;
                    let k=round*16+byte+if layout==3 {0} else {(lane>>4)*bytes};
                    assert_eq!(amd_source(layout,axis,k,replica),Some((round,lane,byte)));
                    assert!(seen.insert((axis,k,replica)));
                    panels+=1;
                }
            }
        }
        assert_eq!(seen.len(),if layout==3 {1024} else {512});
        assert_eq!(amd_source(layout,16,0,0),None);
        assert_eq!(amd_source(layout,15,32,0),None);
        assert_eq!(amd_source(layout,15,31,if layout==3 {2} else {1}),None);
        for count in 1..=8 {
            let mut writers=std::collections::BTreeSet::new();
            for tid in 0..4*wave {
                for reg in 0..regs {
                    let part=(tid%wave)>>4;
                    let row=if layout==3 {part+2*reg} else {part*regs+reg};
                    let col=tid/wave*16+(tid&15);
                    if row<count {
                        assert_eq!(amd_writer(layout,count,row,col),Some((tid,reg)));
                        assert!(writers.insert((row,col)));
                        amd_outputs+=1;
                    } else {
                        assert_eq!(amd_writer(layout,count,row,col),None);
                    }
                }
            }
            assert_eq!(writers.len(),(64*count) as usize);
        }
    }
    let mut dpas=0;
    for sg in [8,16] {
        for col in 0..64 {
            let mut seen=[false;32];
            for lane in 0..sg {
                for byte in 0..32/sg {
                    let word=if sg==8 {lane} else {lane>>1};
                    let offset=if sg==8 {byte} else {2*(lane&1)+byte};
                    let k=4*word+offset;
                    let tid=col/sg*sg+lane;
                    assert_eq!(intel_source(sg,col,k),Some((tid,byte,word,offset)));
                    assert!(!seen[k as usize]);
                    seen[k as usize]=true;
                    dpas+=1;
                }
            }
            assert!(seen.into_iter().all(|v|v));
        }
    }
    for count in 1..=8u32 {
        let m=count.next_power_of_two();
        for row in 0..=8 {
            let expected=(row<m).then_some((m,if row<count {row} else {0},row<count));
            assert_eq!(dpas_slot(count,row),expected);
        }
    }
    assert_eq!(dpas_slot(0,0),None);
    assert_eq!(dpas_slot(9,0),None);
    assert_eq!(intel_source(32,0,0),None);
    assert_eq!(intel_source(8,64,0),None);
    assert_eq!(intel_source(16,0,32),None);
    println!("Passed {geometries} ISA geometries, {cells} CUDA writers, {direct} direct dot bytes, {panels} AMD panel bytes, {amd_outputs} AMD stores and {dpas} Intel DPAS positions.");
}

fn check_int8_replies() {
    for flags in 0..8 {
        assert_eq!(remote_bounds::needs_exact(flags & 4 != 0, flags & 2 != 0, flags & 1 != 0), flags != 0);
    }
    for depth in (0u32..=129).chain([u32::MAX]) {
        for tile in (0u32..=1025).chain([u32::MAX]) {
            let expected = ((1..=128).contains(&depth) && (1..=1024).contains(&tile))
                .then(|| depth.max(tile.div_ceil(16)));
            assert_eq!(remote_bounds::tile_credits(depth, tile), expected);
        }
    }
    for host in (0..=2049).chain([u32::MAX]) {
        for requested in [0u32, 8, 16, 17, 32, 48, 64, 128, 256, 512, 1024, 2048, u32::MAX] {
            let expected = if requested.is_power_of_two() && (16..=1024).contains(&requested)
                && (16..=2048).contains(&host) && host % 8 == 0 {
                [1024,512,256,128,64,32,16].into_iter()
                    .find(|&n| n <= requested && (n == 16 || 2 * n <= host))
            } else { None };
            assert_eq!(prefill_bounds::remote_ceiling(requested,host),expected);
        }
    }
    for rows in (0..=17).chain([u32::MAX]) {
        for packed in [false, true] {
            let width = if packed { 5632 + 5632 / 32 * 4 } else { 5632 * 4 };
            let request = (1..=16).contains(&rows).then(|| 16 + rows * 3 * width);
            assert_eq!(remote_bounds::flash_request_bytes(rows, packed), request);
            for first in (0..=52).chain([u32::MAX]) {
                for end in (0..=52).chain([u32::MAX]) {
                    let reply = request.filter(|_| 3 <= first && first < end && end <= 50);
                    assert_eq!(remote_bounds::flash_reply_bytes(first,end,rows,packed), reply.map(|n| n + 32));
                }
            }
        }
    }
    println!("Passed Flash residual-only FP32 and INT8 frame lengths for every layer cut.");
    use remote_bounds::{int8_reply_bytes, link_reply_bytes, request_bytes};
    for rows in (0..=17).chain([u32::MAX]) {
        for compressed in [false, true] {
            let width = if compressed { 3072 + 96 * 4 } else { 3072 * 4 };
            let want = (1..=16).contains(&rows).then(|| 16 + rows * 3 * width);
            assert_eq!(request_bytes(rows, compressed), want);
        }
    }
    // Build the expected mask independently from the training order.
    for first in (0..=39).chain([u32::MAX]) {
        for end in (0..=39).chain([u32::MAX]) {
            let mut taps = 0u32;
            for (i, block) in [3, 12, 22, 32].into_iter().enumerate() {
                if (first..end).contains(&block) {
                    taps |= 1 << i;
                }
            }
            for bits in (0..=16).chain([u32::MAX]) {
                for rows in (0..=17).chain([u32::MAX]) {
                    let valid = 3 <= first && first < end && end <= 38
                        && (1..=16).contains(&rows) && bits == taps;
                    let want = valid.then(|| {
                        let residual = rows * 3 * 3072 * 4;
                        let features = taps.count_ones() * rows * (3072 + 96 * 4);
                        16 + residual + 32 + features
                    });
                    assert_eq!(int8_reply_bytes(first, end, bits, rows), want);
                    for controls in [false, true] {
                        for features in [false, true] {
                            for link in [false, true] {
                                let expected_mask = if controls { 0 } else { taps };
                                let admitted = first >= 3 && first < end && end <= 38
                                    && (1..=16).contains(&rows) && bits == expected_mask
                                    && !(controls && features);
                                let expected = admitted.then(|| {
                                    let width = |packed| if packed { 3072 + 96 * 4 } else { 3072 * 4 };
                                    48 + rows * (3 * width(link) + expected_mask.count_ones() * width(features))
                                });
                                assert_eq!(link_reply_bytes(first, end, bits, rows, controls, features, link), expected);
                            }
                        }
                    }
                }
            }
        }
    }
    // Walk every K32 block of every full-mask frame. Exact code and
    // scale spans must partition all payload bytes after the TAP1 header.
    for rows in 1..=16usize {
        let size = int8_reply_bytes(3, 38, 15, rows as u32).unwrap() as usize;
        let payload = 48 + rows * 36864;
        let mut seen = vec![false; size - payload];
        for tap in 0..4 {
            let first = tap * rows * 3456;
            let scales = first + rows * 3072;
            for i in 0..rows * 96 {
                let code = first + i * 32;
                let scale = scales + i * 4;
                for byte in (code..code + 32).chain(scale..scale + 4) {
                    assert!(!seen[byte]);
                    seen[byte] = true;
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }
    println!("Passed Nano INT8 request lengths, link modes, readout masks and disjoint code/scale spans.");
}

fn check_fusion() {
    use fusion_bounds::{dual_read_groups, packed_blocks};
    for (k,n) in [(768,4096), (768,2048), (1536,7168), (1536,3584)] {
        for rows in 1..=4096 {
            let (offset, blocks) = fusion_bounds::expert_pack(rows,k,n).unwrap();
            assert_eq!(offset,rows*k/4);
            assert_eq!(offset+rows*k/32,rows*(k/32)*9);
            assert_eq!(blocks,rows*10*n/32);
        }
        for (r, a, b) in [(0,k,n),(4097,k,n),(1,k,n-1),(1,k+32,n),(1,n,k)] {
            assert!(fusion_bounds::expert_pack(r,a,b).is_none());
        }
    }
    for g in 1..=4096 {
        assert_eq!(fusion_bounds::expert_grid(g,128), if (506..=512).contains(&g) {513} else {g});
        assert_eq!(fusion_bounds::expert_grid(g,256), if (253..=256).contains(&g) {257} else {g});
    }
    for count in 1..=16 {
        let mut visited = [false;1024];
        for wave in 0..4 {
            for half in (wave..count*2).step_by(4) {
                for lane in 0..32 {
                    let i = half*32+lane;
                    assert!(!visited[i]);
                    visited[i] = true;
                }
            }
        }
        assert!(visited.iter().enumerate().all(|(i,&v)| v==(i<count*64)));
    }
    for rows in (0..=4097).chain([u32::MAX]) {
        let valid = (1..=4096).contains(&rows);
        for width in [0, 3071, 3072, 3073, 5631, 5632, 5633, u32::MAX] {
            let want = valid && matches!(width, 3072 | 5632);
            assert_eq!(dual_read_groups(rows, width), want.then(|| 2 * rows));
        }
        // Reconstruct the group size from the number of input elements
        // using wide arithmetic, independently of the division order.
        for k in (0..=65536).step_by(256).chain([1, 32, 255, 257, 65535, 65792, u32::MAX]) {
            let want = valid && k > 0 && k <= 65536 && k % 256 == 0;
            let blocks = packed_blocks(rows, k);
            assert_eq!(blocks.map(u64::from), want.then(|| u64::from(rows) * u64::from(k) / 32));
        }
    }
    // Run two adjoining rows to expose any write from the padded half
    // of Flash's final 1024-thread group into the next row.
    for width in [3072usize, 5632] {
        for threads in [256usize, 1024] {
            let mut words = vec![false; width * 2 / 4];
            for row in 0..2 {
                let base = row * width;
                for step in (0..width).step_by(threads) {
                    for id in (0..threads).step_by(4) {
                        let col = step + id;
                        let block = (base + col) / 32;
                        let live = block < (base + width) / 32;
                        assert_eq!(live, col < width);
                        if live {
                            let word = block * 8 + (id & 31) / 4;
                            assert_eq!(word, (base + col) / 4);
                            assert!(!words[word]);
                            words[word] = true;
                        }
                    }
                }
            }
            assert!(words.into_iter().all(|x| x));
        }
    }
    for heads in [24, 40] {
        for rows in [1u32, 2, 7, 8, 16, 17, 256] {
            let blocks = packed_blocks(rows, heads * 64).unwrap();
            let mut writers = vec![false; blocks as usize * 8];
            for g in 0..rows * heads / 8 {
                for tid in (0..256).step_by(4) {
                    let unit = (g * 256 + tid) / 32;
                    for half in 0..2 {
                        let word = (unit * 2 + half) * 8 + (tid & 31) / 4;
                        let slot = &mut writers[word as usize];
                        assert!(!*slot);
                        *slot = true;
                        let bytes = [0u32, 1, 2, 3].map(|mask| (tid ^ mask) as u8);
                        assert_eq!(bytes, [0u32, 1, 2, 3].map(|n| (tid + n) as u8));
                    }
                }
            }
            assert!(writers.into_iter().all(|x| x));
        }
    }
    println!("Passed fused residual, K32 packing and recurrent writer checks.");
}

fn main() {
    for rows in 1..=16 {
        for n in 0..=rows*10 {
            for (bucket,full) in [(false,false),(true,false),(false,true)] {
                let l=border_bounds::layout(rows,n,bucket,full).unwrap();
                let slots=if full {10*rows} else if bucket {(16*n.div_ceil(16).max(1)).min(10*rows)} else {n};
                assert_eq!(l.weights,48+20*rows);
                assert_eq!(l.places,48+60*rows);
                assert_eq!(l.products,l.places+4*n.div_ceil(2));
                assert_eq!(l.end,l.products+6144*n);
                assert_eq!(l.bytes,l.places+4*slots.div_ceil(2)+6144*slots);
            }
        }
    }
    assert!(border_bounds::layout(usize::MAX,usize::MAX,true,false).is_none());
    assert!(border_bounds::adjacent(2,2,3,3));
    assert!(!border_bounds::adjacent(1,2,3,3));
    assert!(!border_bounds::follows(Some((1,u32::MAX)),1,0));
    let ids:Vec<u32>=(0..10).cycle().take(160).collect();
    for bits in 0..1024 {
        let mut held=[false;512];
        for (i,v) in held.iter_mut().enumerate().take(10) {*v=bits&(1<<i)!=0;}
        let places:Vec<u32>=(0..160).filter(|&j| held[j as usize%10]).collect();
        assert_eq!(border_bounds::selected(&ids,&held),Some(places));
    }
    check_native_tiles();
    check_attention();
    check_rnn_prepare();
    check_prompt_groups();
    check_device_bounds();
    check_uploads();
    for (kind,(threads,registers)) in [(128,8),(256,4),(64,8),(128,4),(32,16)].into_iter().enumerate(){
        let mut seen=std::collections::BTreeSet::new();
        for row in 0..8 {
            for col in 0..64{
                let (lane,reg)=matrix_bounds::writer(kind as u32,row,col).unwrap();
                assert!(lane<threads && reg<registers && seen.insert((lane,reg)));
                let coord=match kind{
                    0=>((lane%32)/16*8+reg,lane/32*16+lane%16),
                    1=>((lane%64)/16*4+reg,lane/64*16+lane%16),
                    2=>(reg,lane),
                    3=>(lane/64+2*reg,lane%64),
                    _=>(reg%8,lane+reg/8*32)
                };
                assert_eq!(coord,(row,col));
            }
        }
        assert_eq!(seen.len(),512);
        for width in [1,63,64,65,768,1536,3072,5632,7168,22528,262144]{
            for n in 1..=16{
                assert_eq!(matrix_bounds::matrix_grid(width,n,0,64,threads),Some(width.div_ceil(64)*n.div_ceil(8)));
                for mode in [1,2]{
                    assert_eq!(matrix_bounds::matrix_grid(width,n*10,mode,64,threads),Some(width.div_ceil(64)*n*10));
                }
            }
        }
    }
    for bad in [(0,16,0,64,128),(32,4097,0,64,128),(1,40970,1,64,128),(32,12,2,64,128),
                (32,16,0,32,128),(32,16,0,64,512),(32,10,3,64,128)]{
        assert!(matrix_bounds::matrix_grid(bad.0,bad.1,bad.2,bad.3,bad.4).is_none());
    }
    println!("Passed 2560 portable matrix writer coordinates and checked launch grids.");
    check_trace_tiles();
    check_mma_groups();
    check_cuda_pack();
    check_cuda_bundle();
    check_dma();
    hip_peer_bounds::check();
    hip_fence_bounds::check();
    amd_vocab_bounds::check();
    check_fusion();
    transport_bounds::check();
    enrolment_bounds::check();
    session_bounds::check();
    class_bounds::check();
    peer_bounds::check();
    share_bounds::check();
    report_bounds::check();
    remote_frame_bounds::check();
    check_int8_replies();
    check_exchange();
    check_admission();
    assert_eq!(gpu_bounds::slot(0,0,u64::MAX),None);
    for groups in [768*4096/32,1536*7168/32] {
        for block_bytes in [17,34,64] {
            let size=groups*block_bytes;
            let pair = u64::from(size)*2;
            for id in [0, 1, 511, u32::MAX] {
                let end = (u64::from(id)+1)*pair;
                assert_eq!(gpu_bounds::slot(id,size,end-1),None);
                assert_eq!(gpu_bounds::slot(id,size,end),Some((end-pair,end-pair/2)));
            }
        }
    }
    assert_eq!(gpu_bounds::wire_shape(16,160,1536),Some((24576,245760)));
    assert_eq!(gpu_bounds::wire_shape(1,11,768),None);
    assert_eq!(gpu_bounds::wire_step(u64::MAX),None);
    assert_eq!(gpu_bounds::frame_bytes(160,245760),Some(983744));
    assert_eq!(gpu_bounds::frame_bytes(0,1),None);
    assert_eq!(gpu_bounds::frame_bytes(160,usize::MAX),None);
    assert_eq!(gpu_bounds::frame_bytes(usize::MAX,1),None);
    for id in 0..512 {
        assert_eq!(gpu_bounds::expert_bit(id),Some((id/64,id%64)));
    }
    assert_eq!(gpu_bounds::expert_bit(u32::MAX),None);
    assert_eq!(gpu_bounds::wave_admit(usize::MAX,usize::MAX,false),None);
    assert_eq!(gpu_bounds::wave_admit(2,2,true),Some(2));
    assert_eq!(gpu_bounds::wave_admit(0,0,true),None);
    assert_eq!(gpu_bounds::payload(11,5,17,13),4);
    assert_eq!(quant::streamed_cost(u64::MAX - 2, 1, true), Some(u64::MAX));
    assert_eq!(quant::streamed_cost(u64::MAX - 1, 1, true), None);
    assert_eq!(quant::streamed_cost(u64::MAX - 1, 1, false), Some(u64::MAX));
    assert_eq!(quant::streamed_cost(0, u64::MAX, true), None);
    if std::env::args().nth(1).as_deref() == Some("--compare-flash") {
        return router::compare_flash();
    }
    router::check_profiles();
    for byte in 0..=u8::MAX {
        let mut block=[byte;34];
        block[0]=byte.wrapping_add(1);
        block[1]=!byte;
        for x in [-128i8,-1,0,1,127] {
            assert_eq!(quant::q8_dot(&block,&[x;32]),32*i32::from(byte as i8)*i32::from(x));
        }
    }
    for depth in 1..=128 {
        for joined in [false,true] {
            let mut c=prefill_bounds::Credits::open(depth,joined);
            let n=if joined {depth} else {1};
            for _ in 0..n {assert!(c.submit(true));}
            assert!(!c.submit(true));
            for i in 0..n {
                assert!(!c.submit(false));
                assert!(!c.collect(i+1));
                assert!(c.collect(i));
                assert!(!c.collect(i));
            }
            assert!(c.submit(false));
            assert!(c.collect(n));
            assert_eq!(c.sent,c.retired);
        }
    }
    assert_eq!(prefill_bounds::host_rows(16 * 50000, 1, 10000), Some(40));
    assert_eq!(prefill_bounds::narrow(16,128,344), Some(21));
    assert!(prefill_bounds::fits_join(128,1024,36864,1325400064));
    assert_eq!(prefill_bounds::select_join(128,36864,1325400063,4096),Some(512));
    assert!(prefill_bounds::can_append(10,1008,1018,16,1024,1034));
    assert!(!prefill_bounds::can_append(u32::MAX-15,16,0,16,32,4096));
    assert_eq!(prefill_bounds::reply_span(1024,1008,16,16896),Some((17031168,17301504)));
    check_views();
    check_page_windows();
    check_wave_pairs();
    check_partitions();
    check_frontiers();
    check_sets();
    check_experiment();
    println!("Passed enrolment and session rules, device arena, history, bank chunks, 65536 MXFP4 quartets, trace tiles, m16n8 coordinates, grouped spans, mapped views, page windows, wave widths, partitions, cursor, rollback, greedy prefix, 7533 small sets, 512-way fixtures, explicit maps, capacity and 15 helper cuts.");
}

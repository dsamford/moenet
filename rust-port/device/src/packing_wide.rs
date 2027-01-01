// pack_codes for CUDA. Each lane stores its own code byte, so a block needs
// neither shared memory nor a barrier. Same scale, rounding and layout.
fn pack_codes_wide() {
    let lane: u32 = id() & 31;
    let block: u32 = group() * 8 + id() / 32;
    if block >= param(3) {
        return;
    }
    let x: f32 = get(param(0) + block * 32 + lane);
    let scale: f32 = pack_scale(x);
    store_byte(param(1), block * 32 + lane, pack_byte(x, scale));
    if lane == 0 {
        put(param(2) + block, scale);
    }
}

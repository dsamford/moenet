//! Host dispatch and relative addresses for gfx1201 short Q8_0 vocabulary rounds.
//! The packed-bank and native-device guards precede this shared shape check.
use vstd::prelude::*;

verus! {

pub fn grid(p:&[u32]) -> (out:Option<(u32,u32)>)
    ensures
        out.is_some() == (p.len()==16 && (p[4]==3072 || p[4]==5632)
            && p[5]==262144 && p[6]==262144 && p[7]==8 && p[8]==0
            && p[10]==0 && p[11]==1 && p[12]==0 && 1<=p[13]<=8),
        out.is_some() ==> ({
            let (groups,threads) = out.unwrap();
            let blocks = p[4] / 32;
            &&& groups==4096 && threads==128 && groups*64==p[5]
            &&& blocks==96 || blocks==176
            &&& blocks%2==0 && blocks*32==p[4]
            &&& 16384 * blocks * 136 * 4 == p[5]*blocks*34 <= u32::MAX
            &&& 1 <= (p[13]+1)/2 <= 4
        }),
{
    if p.len()!=16 || (p[4]!=3072 && p[4]!=5632) || p[5]!=262144 || p[6]!=262144
        || p[7]!=8 || p[8]!=0 || p[10]!=0 || p[11]!=1 || p[12]!=0
        || p[13]==0 || p[13]>8 {
        return None;
    }
    Some((4096,128))
}

/// Each live output has an inverse writer. The same logical row supplies
/// its unpadded activation and the scale broadcast in both K16 dots.
pub proof fn writer(rows:int,group:int,tid:int,i:int)
    requires 1<=rows<=8, 0<=group<4096, 0<=tid<128, 0<=i<(rows+1)/2,
    ensures ({
        let part=tid%32/16;
        let row=i*2+part;
        let col=group*64+tid/32*16+tid%16;
        let source=part*8+i;
        &&& 0<=source<16 && (source%8)*2 + source/8 == row
        &&& 0<=row<=rows && (row==rows ==> rows%2==1)
        &&& 0<=col<262144 && col/64==group
        &&& row/2==i && col%64/16*32+row%2*16+col%16==tid
        &&& row<rows ==> 0<=row*262144+col<rows*262144
    })
{
    let part=tid%32/16;
    let row=i*2+part;
    let col=group*64+tid/32*16+tid%16;
    let source=part*8+i;
    assert(0<=part<2 && 0<=i<4);
    assert(source%8==i && source/8==part);
    assert(row/2==i && row%2==part);
    assert(row<=rows && (rows%2==0 ==> row<rows));
    assert(tid%32==part*16+tid%16);
    assert(col/64==group && col%64/16==tid/32 && col%16==tid%16);
}

pub proof fn covers(rows:int,row:int,col:int)
    requires 1<=rows<=8, 0<=row<rows, 0<=col<262144,
    ensures ({
        let g=col/64;
        let tid=col%64/16*32+row%2*16+col%16;
        &&& 0<=g<4096 && 0<=tid<128 && 0<=row/2<(rows+1)/2
        &&& g*64+tid/32*16+tid%16==col
        &&& row/2*2+tid%32/16==row
    })
{}

/// A pair starts at an even block. The next panel ends within the
/// current column group. Padding lanes clamp to the final input row.
pub proof fn inputs(rows:int,blocks:int,panel:int,lane:int,b:int)
    requires 1<=rows<=8, blocks==96 || blocks==176,
        0<=panel<16384, 0<=lane<32, 0<=b<blocks, b%2==0,
    ensures ({
        let col=lane%16;
        let input=col%8*2+col/8;
        let row=if input<rows {input} else {rows-1};
        let q=row*blocks+b;
        let off=(panel*blocks+b)*136;
        &&& 0<=row<rows && b+1<blocks
        &&& 0<=q && q+1<rows*blocks
        &&& (q+1)*8+lane/16*2+5 < rows*blocks*8
        &&& 0<=off && off+lane*2+201 < off+264
        &&& off+264+col/2 < off+272 <= 16384*blocks*136 <= u32::MAX
    })
{
    if blocks==96 {} else {}
}
}

/// Check every wave lane at the first and last group, including odd tails.
#[allow(dead_code)]
pub fn check() {
    for k in [3072, 5632] {
        let mut p = [0; 16];
        p[4..8].copy_from_slice(&[k, 262144, 262144, 8]);
        p[11] = 1;
        for rows in 0..=9 {
            p[13] = rows;
            if !(1..=8).contains(&rows) {
                assert_eq!(grid(&p), None);
                continue;
            }
            assert_eq!(grid(&p), Some((4096, 128)));
            assert_eq!(grid(&p[..15]), None);
            for idx in [4, 5, 6, 7, 8, 10, 11, 12] {
                let mut wrong = p;
                wrong[idx] ^= 1;
                assert_eq!(grid(&wrong), None);
            }
            for g in [0, 4095] {
                let mut seen = vec![false; rows as usize * 64];
                for tid in 0..128 {
                    let col = g * 64 + tid / 32 * 16 + tid % 16;
                    let part = tid % 32 / 16;
                    for i in 0..rows.div_ceil(2) {
                        let row = i * 2 + part;
                        let source = part * 8 + i;
                        assert_eq!(source % 8 * 2 + source / 8, row);
                        if row < rows {
                            let index = (row * 64 + col - g * 64) as usize;
                            assert!(!seen[index]);
                            seen[index] = true;
                        }
                    }
                }
                assert!(seen.into_iter().all(|written| written));
            }
        }
    }
}

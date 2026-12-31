//! Bounds for the contiguous decode calls made by the CUDA trace runner.
//! The same executable helper is imported by the example and proof harness.
use vstd::prelude::*;

verus! {

/// Given a committed prefix [0, pos), return the exclusive end of the
/// next token slice and the number of binary32 logits it must produce.
/// Express the stream byte positions as mathematical integers so an
/// entire 4096-position trace can cross 4 GiB without a 32-bit offset.
pub fn next(pos:usize, total:usize, width:usize, capacity:usize) -> (tile:Option<(usize,usize)>)
    ensures
        tile.is_some() == (pos<total<=capacity && 1<=width<=16),
        tile.is_some() ==> {
            let (end,values)=tile.unwrap();
            &&& pos<end<=total<=capacity
            &&& end-pos<=width
            &&& (end==total) == (total-pos<=width)
            &&& end<total ==> end-pos==width
            &&& 0<=total-end<total-pos
            &&& values==(end-pos)*262144
            &&& 4*values<=16777216
            &&& pos*1048576+4*values==end*1048576
        },
{
    if pos>=total || total>capacity || width==0 || width>16 {return None;}
    let left=total-pos;
    let rows=if left<width {left} else {width};
    Some((pos+rows,rows*262144))
}

}

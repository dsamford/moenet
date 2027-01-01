//! Host copies of a conversation. They are never written to a file, and their
//! memory is overwritten before it goes back to the system. So nothing here
//! hands out the vector: it could move its content and leave the old one.
use std::{
    mem::{replace, MaybeUninit},
    ops::{Deref, DerefMut},
};

#[derive(Default)]
pub(crate) struct Private<T: Copy + Default>(Vec<T>);
impl<T: Copy + Default> Private<T> {
    pub(crate) fn zeros(n: usize) -> Self {
        Self(vec![T::default(); n])
    }
    pub(crate) fn truncate(&mut self, n: usize) {
        if let Some(tail) = self.0.get_mut(n..) {
            erase(tail);
            self.0.truncate(n);
        }
    }
    pub(crate) fn extend_from_slice(&mut self, new: &[T]) {
        let n = self.0.len() + new.len();
        if n > self.0.capacity() {
            let mut larger = Vec::with_capacity(n.max(2 * self.0.capacity()));
            larger.extend_from_slice(&self.0);
            drop(Self(replace(&mut self.0, larger)));
        }
        self.0.extend_from_slice(new);
    }
}
fn erase<T: Copy + Default>(data: &mut [T]) {
    data.fill(T::default());
    // Without a reader the compiler may leave the writes out.
    std::hint::black_box(data);
}
impl<T: Copy + Default> From<Vec<T>> for Private<T> {
    fn from(v: Vec<T>) -> Self {
        Self(v)
    }
}
impl<T: Copy + Default> Deref for Private<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}
impl<T: Copy + Default> DerefMut for Private<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}
impl<T: Copy + Default> Drop for Private<T> {
    fn drop(&mut self) {
        erase(&mut self.0);
        // The vector that it was made from may have been longer before.
        let spare = self.0.spare_capacity_mut();
        spare.fill(MaybeUninit::new(T::default()));
        std::hint::black_box(spare);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorter_and_longer_content_leaves_nothing_behind() {
        let mut p: Private<u32> = vec![7; 100].into();
        p.truncate(200);
        p.truncate(40);
        assert_eq!(*p, [7; 40]);
        // Within the capacity. These places were written before.
        let spare = &p.0.spare_capacity_mut()[..60];
        // SAFETY: the 60 places behind the length held values until `truncate`.
        assert!(spare.iter().all(|v| unsafe { v.assume_init() } == 0));
        p.extend_from_slice(&[8; 60]);
        assert_eq!((p.len(), p.0.capacity()), (100, 100));
        p.extend_from_slice(&[9]);
        assert_eq!((p.len(), p.0.capacity()), (101, 200));
        assert!(p[..40] == [7; 40] && p[40..100] == [8; 60] && p[100] == 9);
    }
}

//! Host copies of a conversation. They are never written to a file, and their
//! memory is overwritten before it goes back to the system.
use std::ops::{Deref, DerefMut};

#[derive(Default)]
pub(crate) struct Private<T: Copy + Default>(Vec<T>);
impl<T: Copy + Default> Private<T> {
    pub(crate) fn zeros(n: usize) -> Self {
        Self(vec![T::default(); n])
    }
}
impl<T: Copy + Default> From<Vec<T>> for Private<T> {
    fn from(v: Vec<T>) -> Self {
        Self(v)
    }
}
impl<T: Copy + Default> Deref for Private<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T: Copy + Default> DerefMut for Private<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}
impl<T: Copy + Default> Drop for Private<T> {
    fn drop(&mut self) {
        self.0.fill(T::default());
        // Without a reader the compiler may leave the writes out.
        std::hint::black_box(self.0.as_ptr());
    }
}

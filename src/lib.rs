//! A 2D context-mixing (PAQ-style) lossless image compressor.

pub mod arith;
mod av2;
pub mod avm_entropy;
pub mod cli;
pub mod codec;
pub mod compact;
pub mod batch;
pub mod counter;
pub mod image;
pub mod jpeg;
pub mod mixer;
pub mod model;
pub mod tables;
mod x86simd;

#[cfg(feature = "encoder")]
pub use codec::{encode, EncodeOptions};
#[cfg(feature = "decoder")]
pub use codec::decode;
pub use codec::Header;
pub use image::{ColorMode, ImageData};

/// Hint the OS to back a large allocation with transparent huge pages where
/// supported. No-op on platforms without Linux madvise(MADV_HUGEPAGE).
#[inline]
pub(crate) unsafe fn hint_huge_pages(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        const PAGE: usize = 4096;
        const MADV_HUGEPAGE: i32 = 14;
        let start = (ptr as usize) & !(PAGE - 1);
        let end = (ptr as usize).wrapping_add(len).wrapping_add(PAGE - 1) & !(PAGE - 1);
        if end > start {
            let _ = madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
        }
    }
    let _ = (ptr, len);
}

/// Allocate a zero-initialized vector and hint huge pages before first touch.
#[inline]
pub(crate) fn huge_zeroed_vec<T: Default + Copy>(len: usize) -> Vec<T> {
    #[cfg(target_os = "linux")]
    {
        let mut v: Vec<T> = Vec::with_capacity(len);
        unsafe {
            hint_huge_pages(v.as_mut_ptr() as *mut u8, len * core::mem::size_of::<T>());
        }
        v.resize(len, T::default());
        v
    }
    #[cfg(not(target_os = "linux"))]
    {
        vec![T::default(); len]
    }
}

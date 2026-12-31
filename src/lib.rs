//! A 2D context-mixing (PAQ-style) lossless image compressor.

pub mod arith;
mod av2;
pub mod avm_entropy;
pub mod cli;
pub mod codec;
pub mod compact;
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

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

pub use codec::{decode, encode, EncodeOptions, Header};
pub use image::{ColorMode, ImageData};

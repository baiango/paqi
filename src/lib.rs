//! A 2D context-mixing (PAQ-style) lossless image compressor.

pub mod arith;
pub mod avm_entropy;
pub mod codec;
pub mod compact;
pub mod counter;
pub mod image;
pub mod indirect;
pub mod jpeg;
pub mod match_model;
pub mod mixer;
pub mod model;
pub mod residual_model;
pub mod tables;

pub use codec::{decode, encode, encode_with_profile, EncodeOptions, Header, ImageProfile};
pub use image::{ColorMode, ImageData};
pub use model::Tuning;

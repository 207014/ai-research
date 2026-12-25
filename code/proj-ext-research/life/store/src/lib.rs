//! Append-only sentence store ("library") with exact int8 nearest-neighbour search.
mod ffi;
mod store;
#[cfg(test)]
mod tests;

pub use ffi::*;
pub use store::{Error, Meta, Store, Unit, MAX_DIM, MAX_ROWS, MAX_TOKENS, NO_PTR};

//! Zero-dependency Rattle MIR parser, strongly-typed AST, 64-bit AArch64 layout engine,
//! and `antt` frontend driver.

pub mod ast;
pub mod decode;
pub mod driver;
pub mod layout;
pub mod term;

pub use ast::*;
pub use decode::{decode_exported_failures, decode_program, parse_and_decode, MirError};
pub use driver::{AnttDriver, CompileOutput, CrateInput, DriverError, TempDirGuard};
pub use layout::{align_up, EnumLayout, Layout, LayoutEngine, LayoutError, StructLayout};
pub use term::{parse_term, strip_prefix, ParseError, Term};

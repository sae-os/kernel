//! `/proc/<pid>`: the processes as directories, as in Linux.
//!
//! An inode names one particular process, not its number: once the process is
//! gone, reads fail with `ESRCH`, even if another one has the number by then.
//! Data is copied out under the scheduler and process table locks, and turned
//! into text after releasing them.

pub mod format;

#[cfg(not(host_model))]
mod files;
#[cfg(not(host_model))]
mod links;
#[cfg(not(host_model))]
pub use files::Processes;

#[cfg(test)]
mod alloc_counter;
// Keep the host-tested model identical to the kernel's pure buddy/bitmap
// model until the production allocator stress suite is moved into a library
// target of its own.
#[path = "../src/mm/allocator_model.rs"]
mod model;
pub use model::*;
#[path = "../src/boot/boot_info.rs"]
pub mod boot_info;
#[path = "../src/mm/buddy.rs"]
pub mod buddy;
#[cfg(test)]
mod buddy_tests;
#[cfg(test)]
#[path = "../src/time/calendar.rs"]
mod calendar;
#[path = "../src/cmdline.rs"]
pub mod cmdline;
#[cfg(test)]
mod cmdline_tests;
#[path = "../src/mm/dma.rs"]
pub mod dma;
#[cfg(test)]
mod dma_tests;
#[path = "../src/exec/elf.rs"]
pub mod elf;
#[path = "../src/exec/stack.rs"]
pub mod exec_stack;
#[cfg(test)]
mod exec_tests;
#[cfg(test)]
mod fake_user;
#[path = "../src/fs/mod.rs"]
pub mod fs;
#[path = "../src/firmware/mod.rs"]
pub mod firmware;
#[cfg(test)]
mod fs_model;
#[cfg(test)]
mod fs_tests;
#[path = "../src/drivers/hda/codec.rs"]
pub mod hda_codec;
#[cfg(test)]
mod hda_tests;
mod heap_model;
#[path = "../src/mm/holds.rs"]
pub mod holds;
#[cfg(test)]
mod holds_tests;
#[path = "../src/arch/x86_64/iommu/mod.rs"]
pub mod iommu;
#[cfg(test)]
mod iommu_tests;
#[path = "../src/klog_ring.rs"]
pub mod klog_ring;
#[cfg(test)]
#[path = "../src/mm/mapping_model.rs"]
mod mapping_model;
#[cfg(test)]
mod msi_tests;
#[cfg(test)]
#[path = "../src/mm/page_update.rs"]
mod page_update;
#[path = "../src/drivers/pci/mod.rs"]
pub mod pci;
#[cfg(test)]
mod pci_tests;
#[path = "../src/mm/refcount.rs"]
pub mod refcount;
#[cfg(test)]
mod resample_tests;
#[path = "../src/sound/mod.rs"]
pub mod sound;
#[cfg(test)]
mod sound_tests;
#[path = "../src/syscall/mod.rs"]
pub mod syscall;
#[cfg(test)]
mod syscall_tests;
#[cfg(test)]
mod time_tests;
#[path = "../src/drivers/tty.rs"]
pub mod tty;
#[cfg(test)]
mod tty_tests;
#[path = "../src/mm/uaccess.rs"]
pub mod uaccess;
#[cfg(test)]
mod uaccess_tests;
#[cfg(test)]
mod vfio_tests;
#[path = "../src/mm/vma.rs"]
pub mod vma;
#[cfg(test)]
mod vma_tests;
#[path = "../src/mm/vmap.rs"]
pub mod vmap;
pub use heap_model::*;
mod lock_model;
#[path = "../src/task/mod.rs"]
mod task;
pub use task::*;
#[path = "../src/scheduler/futex.rs"]
pub mod futex;
#[path = "../src/pid.rs"]
pub mod pid;
#[path = "../src/process.rs"]
mod process;
pub use process::*;
#[path = "../src/net/mod.rs"]
mod net;
#[path = "../src/random/mod.rs"]
mod random;
#[cfg(test)]
#[path = "../src/drivers/virtio_blk.rs"]
mod virtio_blk;
#[cfg(test)]
#[path = "../src/drivers/virtio_pci.rs"]
mod virtio_pci;
#[cfg(test)]
#[path = "../src/drivers/virtio_gpu/ring.rs"]
mod virtio_gpu_ring;
#[cfg(test)]
#[path = "../src/drivers/virtio_gpu/window.rs"]
mod virtio_gpu_window;
#[cfg(test)]
#[path = "../src/drivers/virtio_rng.rs"]
mod virtio_rng;
#[cfg(test)]
mod block_tests;
#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod ext2_tests;
#[cfg(test)]
#[path = "../src/drivers/keymap.rs"]
mod keymap;
#[cfg(test)]
mod keymap_tests;
#[cfg(test)]
mod mouse_tests;
#[cfg(test)]
mod usb_keyboard_tests;
#[cfg(test)]
#[path = "../src/drivers/vt.rs"]
mod vt;
#[cfg(test)]
mod vt_tests;
#[cfg(feature = "crypto-user-api")]
#[path = "../src/crypto/mod.rs"]
pub mod crypto;
#[cfg(feature = "sysctl")]
#[path = "../src/sysctl.rs"]
pub mod sysctl;
#[cfg(all(test, feature = "crypto-user-api"))]
mod aead_tests;

#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/firmware.rs"]
mod amdgpu_firmware;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/pci.rs"]
mod amdgpu_pci;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/registers.rs"]
mod amdgpu_registers;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/vbios.rs"]
mod amdgpu_vbios;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/atombios.rs"]
mod amdgpu_atombios;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/atom_exec.rs"]
mod amdgpu_atom_exec;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/baco.rs"]
mod amdgpu_baco;

#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/inventory.rs"]
mod amdgpu_inventory;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/ucode.rs"]
mod amdgpu_ucode;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/packets.rs"]
mod amdgpu_packets;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/pm4.rs"]
mod amdgpu_pm4;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/edid.rs"]
mod amdgpu_edid;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/scanout.rs"]
mod amdgpu_scanout;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/dce_atom.rs"]
mod amdgpu_dce_atom;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/hotplug.rs"]
mod amdgpu_hotplug;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/link.rs"]
mod amdgpu_link;
#[cfg(test)]
#[path = "../src/drivers/drm/sync.rs"]
mod drm_sync;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/sync.rs"]
mod amdgpu_sync;
#[path = "../src/drivers/gpu/amdgpu/drm_abi.rs"]
mod amdgpu_drm_abi;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/vram.rs"]
mod amdgpu_vram;
#[cfg(test)]
#[path = "../src/drivers/gpu/amdgpu/vm.rs"]
mod amdgpu_vm;

//! Linux DRM and AMDGPU UAPI ioctl constants, Polaris10 tiling tables, and
//! register allowlist for the Stage 9 render node (`/dev/dri/renderD128`).
//!
//! ABI definitions match upstream libdrm 2.4.124 (`drm.h`, `amdgpu_drm.h`)
//! and Linux v6.12 `gfx_v8_0.c` (`CHIP_POLARIS10`).
#![cfg_attr(any(test, kani), allow(dead_code))]
#![allow(dead_code)]

// Core DRM ioctl numbers (x86_64 Linux encoding, type 'd' = 0x64).
pub const DRM_IOCTL_VERSION: u64 = 0xc040_6400;
pub const DRM_IOCTL_GEM_CLOSE: u64 = 0x4008_6409;
pub const DRM_IOCTL_GET_CAP: u64 = 0xc010_640c;
pub const DRM_IOCTL_AUTH_MAGIC: u64 = 0x4004_6411;
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u64 = 0xc00c_642d;
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: u64 = 0xc00c_642e;
pub const DRM_IOCTL_SYNCOBJ_CREATE: u64 = 0xc008_64bf;
pub const DRM_IOCTL_SYNCOBJ_DESTROY: u64 = 0xc008_64c0;
pub const DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: u64 = 0xc010_64c1;
pub const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: u64 = 0xc010_64c2;
pub const DRM_IOCTL_SYNCOBJ_WAIT: u64 = 0xc028_64c3;
/// Before Linux 6.6, the wait requests had no deadline hint.
pub const DRM_IOCTL_SYNCOBJ_WAIT_OLD: u64 = 0xc020_64c3;
pub const DRM_IOCTL_SYNCOBJ_RESET: u64 = 0xc010_64c4;
pub const DRM_IOCTL_SYNCOBJ_SIGNAL: u64 = 0xc010_64c5;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: u64 = 0xc030_64ca;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT_OLD: u64 = 0xc028_64ca;
pub const DRM_IOCTL_SYNCOBJ_QUERY: u64 = 0xc018_64cb;
pub const DRM_IOCTL_SYNCOBJ_TRANSFER: u64 = 0xc020_64cc;
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL: u64 = 0xc018_64cd;
pub const DRM_IOCTL_SYNCOBJ_EVENTFD: u64 = 0xc018_64cf;

// Linux DMA-BUF ioctl numbers (type 'b' = 0x62).
pub const DMA_BUF_IOCTL_SYNC: u64 = 0x4008_6200;
pub const DMA_BUF_SET_NAME_A: u64 = 0x4004_6201;
pub const DMA_BUF_SET_NAME_B: u64 = 0x4008_6201;
pub const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: u64 = 0xc008_6202;
pub const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: u64 = 0x4008_6203;
pub const DMA_BUF_SYNC_RW: u32 = 3;

// Linux sync file ioctl numbers (type '>' = 0x3e).
pub const SYNC_IOC_MERGE: u64 = 0xc030_3e03;
pub const SYNC_IOC_FILE_INFO: u64 = 0xc038_3e04;

// DRM PRIME capabilities & fourcc/modifier constants for linear scanout import.
pub const DRM_PRIME_CAP_IMPORT: u64 = 1;
pub const DRM_PRIME_CAP_EXPORT: u64 = 2;
pub const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258; // 'XR24'
pub const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241; // 'AR24'
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

// AMDGPU driver ioctl numbers (DRM_COMMAND_BASE = 0x40).
pub const DRM_IOCTL_AMDGPU_GEM_CREATE: u64 = 0xc020_6440;
pub const DRM_IOCTL_AMDGPU_GEM_MMAP: u64 = 0xc008_6441;
pub const DRM_IOCTL_AMDGPU_CTX: u64 = 0xc010_6442;
pub const DRM_IOCTL_AMDGPU_BO_LIST: u64 = 0xc018_6443;
pub const DRM_IOCTL_AMDGPU_CS: u64 = 0xc018_6444;
pub const DRM_IOCTL_AMDGPU_INFO: u64 = 0x4020_6445;
pub const DRM_IOCTL_AMDGPU_GEM_METADATA: u64 = 0xc120_6446;
pub const DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE: u64 = 0xc010_6447;
pub const DRM_IOCTL_AMDGPU_GEM_VA: u64 = 0x4028_6448;
// libdrm_amdgpu uses drmCommandWriteRead for this write-only UAPI request.
pub const DRM_IOCTL_AMDGPU_GEM_VA_WR: u64 = 0xc028_6448;
pub const DRM_IOCTL_AMDGPU_GEM_VA_EXT: u64 = 0x4040_6448;
pub const DRM_IOCTL_AMDGPU_GEM_VA_EXT_WR: u64 = 0xc040_6448;
pub const DRM_IOCTL_AMDGPU_WAIT_CS: u64 = 0xc020_6449;
pub const DRM_IOCTL_AMDGPU_GEM_OP: u64 = 0xc010_6450;
pub const DRM_IOCTL_AMDGPU_WAIT_FENCES: u64 = 0xc018_6452;
pub const DRM_IOCTL_AMDGPU_VM: u64 = 0xc008_6453;
pub const DRM_IOCTL_AMDGPU_FENCE_TO_HANDLE: u64 = 0xc020_6454;

// Advertised DRM driver version. Mesa 25.0.7 requires >= 3.27; 3.35 enables
// inline BO_HANDLES in CS while staying below >= 40 optional probes (TMZ,
// video caps, stable pstate, IP discovery, gang submit, userq).
pub const AMDGPU_DRM_MAJOR: i32 = 3;
pub const AMDGPU_DRM_MINOR: i32 = 35;
pub const AMDGPU_DRM_PATCH: i32 = 0;
pub const AMDGPU_DRM_NAME: &[u8] = b"amdgpu";
pub const AMDGPU_DRM_DATE: &[u8] = b"20150101";
pub const AMDGPU_DRM_DESC: &[u8] = b"AMD GPU";

// Core DRM capabilities.
pub const DRM_CAP_PRIME: u64 = 5;
pub const DRM_CAP_SYNCOBJ: u64 = 19;
pub const DRM_CAP_SYNCOBJ_TIMELINE: u64 = 20;

// Syncobj flags.
pub const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE: u32 = 1 << 2;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE: u32 = 1 << 3;
pub const DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED: u32 = 1 << 0;
/// For both directions between a handle and a file descriptor.
pub const DRM_SYNCOBJ_FD_SYNC_FILE: u32 = 1 << 0;

// GEM domains.
pub const AMDGPU_GEM_DOMAIN_CPU: u64 = 0x1;
pub const AMDGPU_GEM_DOMAIN_GTT: u64 = 0x2;
pub const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
pub const AMDGPU_GEM_DOMAIN_GDS: u64 = 0x8;
pub const AMDGPU_GEM_DOMAIN_GWS: u64 = 0x10;
pub const AMDGPU_GEM_DOMAIN_OA: u64 = 0x20;

// GEM creation flags.
pub const AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED: u64 = 1 << 0;
pub const AMDGPU_GEM_CREATE_NO_CPU_ACCESS: u64 = 1 << 1;
pub const AMDGPU_GEM_CREATE_CPU_GTT_USWC: u64 = 1 << 2;
pub const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 1 << 3;
pub const AMDGPU_GEM_CREATE_VRAM_CONTIGUOUS: u64 = 1 << 5;
pub const AMDGPU_GEM_CREATE_VM_ALWAYS_VALID: u64 = 1 << 6;
pub const AMDGPU_GEM_CREATE_EXPLICIT_SYNC: u64 = 1 << 7;
pub const AMDGPU_GEM_CREATE_VRAM_WIPE_ON_RELEASE: u64 = 1 << 9;
pub const AMDGPU_GEM_CREATE_ENCRYPTED: u64 = 1 << 10;

// GEM VA operations & flags.
pub const AMDGPU_VA_OP_MAP: u32 = 1;
pub const AMDGPU_VA_OP_UNMAP: u32 = 2;
pub const AMDGPU_VA_OP_CLEAR: u32 = 3;
pub const AMDGPU_VA_OP_REPLACE: u32 = 4;

pub const AMDGPU_VM_DELAY_UPDATE: u32 = 1 << 0;
pub const AMDGPU_VM_PAGE_READABLE: u32 = 1 << 1;
pub const AMDGPU_VM_PAGE_WRITEABLE: u32 = 1 << 2;
pub const AMDGPU_VM_PAGE_EXECUTABLE: u32 = 1 << 3;
pub const AMDGPU_VM_PAGE_PRT: u32 = 1 << 4;

// GEM metadata & op subcommands.
pub const AMDGPU_GEM_METADATA_OP_SET_METADATA: u32 = 1;
pub const AMDGPU_GEM_METADATA_OP_GET_METADATA: u32 = 2;
pub const AMDGPU_GEM_OP_GET_GEM_CREATE_INFO: u32 = 0;
pub const AMDGPU_GEM_OP_SET_PLACEMENT: u32 = 1;

// Context ops and reset status.
pub const AMDGPU_CTX_OP_ALLOC_CTX: u32 = 1;
pub const AMDGPU_CTX_OP_FREE_CTX: u32 = 2;
pub const AMDGPU_CTX_OP_QUERY_STATE: u32 = 3;
pub const AMDGPU_CTX_OP_QUERY_STATE2: u32 = 4;

pub const AMDGPU_CTX_NO_RESET: u32 = 0;
pub const AMDGPU_CTX_GUILTY_RESET: u32 = 1;
pub const AMDGPU_CTX_INNOCENT_RESET: u32 = 2;
pub const AMDGPU_CTX_QUERY2_FLAGS_RESET: u64 = 1 << 0;
pub const AMDGPU_CTX_QUERY2_FLAGS_GUILTY: u64 = 1 << 2;

// BO list ops.
pub const AMDGPU_BO_LIST_OP_CREATE: u32 = 0;
pub const AMDGPU_BO_LIST_OP_DESTROY: u32 = 1;
pub const AMDGPU_BO_LIST_OP_UPDATE: u32 = 2;

// VM ops.
pub const AMDGPU_VM_OP_RESERVE_VMID: u32 = 1;
pub const AMDGPU_VM_OP_UNRESERVE_VMID: u32 = 2;

// HW IP types.
pub const AMDGPU_HW_IP_GFX: u32 = 0;
pub const AMDGPU_HW_IP_COMPUTE: u32 = 1;
pub const AMDGPU_HW_IP_DMA: u32 = 2;
pub const AMDGPU_HW_IP_NUM: usize = 10;

// CS chunk IDs.
pub const AMDGPU_CHUNK_ID_IB: u32 = 0x01;
pub const AMDGPU_CHUNK_ID_FENCE: u32 = 0x02;
pub const AMDGPU_CHUNK_ID_DEPENDENCIES: u32 = 0x03;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_IN: u32 = 0x04;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_OUT: u32 = 0x05;
pub const AMDGPU_CHUNK_ID_BO_HANDLES: u32 = 0x06;
pub const AMDGPU_CHUNK_ID_SCHEDULED_DEPENDENCIES: u32 = 0x07;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT: u32 = 0x08;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: u32 = 0x09;

// IB flags.
pub const AMDGPU_IB_FLAG_CE: u32 = 1 << 0;
pub const AMDGPU_IB_FLAG_PREAMBLE: u32 = 1 << 1;
pub const AMDGPU_IB_FLAGS_SECURE: u32 = 1 << 5;

// Fence to handle.
pub const AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ: u32 = 0;
pub const AMDGPU_FENCE_TO_HANDLE_GET_SYNCOBJ_FD: u32 = 1;
pub const AMDGPU_FENCE_TO_HANDLE_GET_SYNC_FILE_FD: u32 = 2;

// AMDGPU_INFO query IDs.
pub const AMDGPU_INFO_ACCEL_WORKING: u32 = 0x00;
pub const AMDGPU_INFO_HW_IP_INFO: u32 = 0x02;
pub const AMDGPU_INFO_HW_IP_COUNT: u32 = 0x03;
pub const AMDGPU_INFO_TIMESTAMP: u32 = 0x05;
pub const AMDGPU_INFO_FW_VERSION: u32 = 0x0e;
pub const AMDGPU_INFO_NUM_BYTES_MOVED: u32 = 0x0f;
pub const AMDGPU_INFO_VRAM_USAGE: u32 = 0x10;
pub const AMDGPU_INFO_GTT_USAGE: u32 = 0x11;
pub const AMDGPU_INFO_GDS_CONFIG: u32 = 0x13;
pub const AMDGPU_INFO_VRAM_GTT: u32 = 0x14;
pub const AMDGPU_INFO_READ_MMR_REG: u32 = 0x15;
pub const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
pub const AMDGPU_INFO_VIS_VRAM_USAGE: u32 = 0x17;
pub const AMDGPU_INFO_NUM_EVICTIONS: u32 = 0x18;
pub const AMDGPU_INFO_MEMORY: u32 = 0x19;
pub const AMDGPU_INFO_NUM_VRAM_CPU_PAGE_FAULTS: u32 = 0x1e;
pub const AMDGPU_INFO_VRAM_LOST_COUNTER: u32 = 0x1f;
pub const AMDGPU_INFO_MAX_IBS: u32 = 0x22;

// Firmware query sub-IDs.
pub const AMDGPU_INFO_FW_VCE: u32 = 0x01;
pub const AMDGPU_INFO_FW_UVD: u32 = 0x02;
pub const AMDGPU_INFO_FW_GMC: u32 = 0x03;
pub const AMDGPU_INFO_FW_GFX_ME: u32 = 0x04;
pub const AMDGPU_INFO_FW_GFX_PFP: u32 = 0x05;
pub const AMDGPU_INFO_FW_GFX_CE: u32 = 0x06;
pub const AMDGPU_INFO_FW_GFX_RLC: u32 = 0x07;
pub const AMDGPU_INFO_FW_GFX_MEC: u32 = 0x08;
pub const AMDGPU_INFO_FW_SMC: u32 = 0x0a;
pub const AMDGPU_INFO_FW_SDMA: u32 = 0x0b;

pub const AMDGPU_FAMILY_VI: u32 = 130;
pub const AMDGPU_VRAM_TYPE_GDDR5: u32 = 5;

// Polaris10 (GFX8 / VI) 32-entry GB_TILE_MODE0..31 table (dword regs 0x2644..=0x2663).
// Matches Linux v6.12 `gfx_v8_0_tiling_mode_table_init` (`CHIP_POLARIS10`)
// and live RX 570 hardware readback.
pub const GB_TILE_MODE0_REG: u64 = 0x2644;
pub const GB_MACROTILE_MODE0_REG: u64 = 0x2664;

pub const POLARIS10_GB_TILE_MODE: [u32; 32] = [
    0x0080_0310,
    0x0080_0b10,
    0x0080_1310,
    0x0080_1b10,
    0x0080_2b10,
    0x0080_2b08,
    0x0080_2b14,
    0x0080_2954,
    0x0000_0304,
    0x0200_0308,
    0x0200_0310,
    0x0600_0314,
    0x0600_0154,
    0x0240_0308,
    0x0240_0310,
    0x0240_0330,
    0x0640_0314,
    0x0640_0154,
    0x0040_030c,
    0x0100_030c,
    0x0100_031c,
    0x0100_0334,
    0x0100_0324,
    0x0100_0164,
    0x0040_031c,
    0x0100_0320,
    0x0100_0338,
    0x02c0_0308,
    0x02c0_0310,
    0x06c0_0314,
    0x06c0_0154,
    0x0000_0000,
];

pub const POLARIS10_GB_MACROTILE_MODE: [u32; 16] = [
    0x0000_00e8,
    0x0000_00e8,
    0x0000_00e8,
    0x0000_00e8,
    0x0000_00d4,
    0x0000_00c0,
    0x0000_00c0,
    0x0000_0000,
    0x0000_00ec,
    0x0000_00e8,
    0x0000_00d4,
    0x0000_00d0,
    0x0000_0080,
    0x0000_0040,
    0x0000_0040,
    0x0000_0000,
];

/// Returns true if `dword_offset..dword_offset+count` is strictly inside the
/// Polaris10 read-only MMR register allowlist (`vi_allowed_read_registers`).
pub fn is_allowed_mmr_range(dword_offset: u32, count: u32) -> bool {
    if count == 0 || count > 32 {
        return false;
    }
    let Some(end) = dword_offset.checked_add(count) else {
        return false;
    };
    const ALLOWED: &[(u32, u32)] = &[
        (0x0393, 2),  // SRBM_STATUS, SRBM_STATUS2
        (0x09d8, 1),  // MC_ARB_RAMCFG
        (0x2002, 3),  // GRBM_STATUS2, GRBM_STATUS_SE0, GRBM_STATUS
        (0x263d, 2),  // CC_RB_BACKEND_DISABLE, GB_ADDR_CONFIG
        (0x2644, 32), // GB_TILE_MODE0..31
        (0x2664, 16), // GB_MACROTILE_MODE0..15
        (0xa0d4, 2),  // PA_SC_RASTER_CONFIG, PA_SC_RASTER_CONFIG_1
    ];
    ALLOWED
        .iter()
        .any(|&(base, len)| dword_offset >= base && end <= base + len)
}

/// Returns true if `reg` requires per-SE GRBM_GFX_INDEX selection.
pub fn is_indexed_mmr(dword_offset: u32) -> bool {
    matches!(dword_offset, 0x263d | 0xa0d4 | 0xa0d5)
}

/// `struct drm_amdgpu_info_device` (440 bytes on x86_64 Linux).
pub const INFO_DEVICE_SIZE: usize = 440;

#[derive(Debug, Clone, Copy)]
pub struct DeviceInfoParams {
    pub device_id: u32,
    pub pci_rev: u32,
    pub va_offset: u64,
    pub va_max: u64,
    pub max_sclk_khz: u64,
    pub max_mclk_khz: u64,
    pub min_sclk_khz: u64,
    pub min_mclk_khz: u64,
}

/// Serialize `struct drm_amdgpu_info_device` matching the live Polaris10 RX 570
/// hardware topology and Linux `amdgpu_drm.h` layout.
pub fn encode_device_info(p: &DeviceInfoParams) -> [u8; INFO_DEVICE_SIZE] {
    let mut out = [0u8; INFO_DEVICE_SIZE];
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };

    put32(&mut out, 0, p.device_id);
    put32(&mut out, 4, 1); // chip_rev (A1)
    put32(&mut out, 8, 81); // external_rev (0x51 = Polaris10)
    put32(&mut out, 12, p.pci_rev);
    put32(&mut out, 16, AMDGPU_FAMILY_VI);
    put32(&mut out, 20, 4); // num_shader_engines
    put32(&mut out, 24, 1); // num_shader_arrays_per_engine
    put32(&mut out, 28, 25_000); // gpu_counter_freq (25 MHz in kHz)
    put64(&mut out, 32, p.max_sclk_khz);
    put64(&mut out, 40, p.max_mclk_khz);
    put32(&mut out, 48, 32); // cu_active_number (4 SE * 8 active CUs)
    put32(&mut out, 52, 0x01fe_01fe); // cu_ao_mask (unused)
    // cu_bitmap[4][4] at offset 56..120 (SE 0..3, SH 0 = 0x1fe)
    for se in 0..4 {
        put32(&mut out, 56 + se * 16, 0x01fe);
    }
    put32(&mut out, 120, 0xff); // enabled_rb_pipes_mask (8 RBs)
    put32(&mut out, 124, 8); // num_rb_pipes
    put32(&mut out, 128, 8); // num_hw_gfx_contexts
    put32(&mut out, 132, 2); // pcie_gen
    put64(&mut out, 136, 0); // ids_flags (discrete GPU, non-TMZ)
    put64(&mut out, 144, p.va_offset);
    put64(&mut out, 152, p.va_max);
    put32(&mut out, 160, 4096); // virtual_address_alignment
    put32(&mut out, 164, 2 * 1024 * 1024); // pte_fragment_size (2 MiB)
    put32(&mut out, 168, 4096); // gart_page_size
    put32(&mut out, 172, 32_768); // ce_ram_size
    put32(&mut out, 176, AMDGPU_VRAM_TYPE_GDDR5);
    put32(&mut out, 180, 256); // vram_bit_width
    put32(&mut out, 184, 2); // vce_harvest_config
    put32(&mut out, 188, 1); // gc_double_offchip_lds_buf
    // NGG fields at 192..240 are 0 on GFX8.
    put32(&mut out, 240, 64); // wave_front_size
    put32(&mut out, 244, 256); // num_shader_visible_vgprs
    put32(&mut out, 248, 9); // num_cu_per_sh
    put32(&mut out, 252, 8); // num_tcc_blocks
    put32(&mut out, 256, 0); // gs_vgt_table_depth
    put32(&mut out, 260, 0); // gs_prim_buffer_depth
    put32(&mut out, 264, 32); // max_gs_waves_per_vgt
    put32(&mut out, 268, 8); // pcie_num_lanes
    // cu_ao_bitmap[4][4] at offset 272..336
    for se in 0..4 {
        put32(&mut out, 272 + se * 16, 0x01fe);
    }
    // high_va_offset / high_va_max at 336..352 = 0
    // pa_sc_tile_steering_override at 352 = 0, pad at 356, tcc_disabled_mask at 360 = 0
    put64(&mut out, 368, p.min_sclk_khz);
    put64(&mut out, 376, p.min_mclk_khz);
    out
}

pub fn encode_hw_ip_info(
    major: u32,
    minor: u32,
    ib_start_align: u32,
    ib_size_align: u32,
    available_rings: u32,
) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&major.to_le_bytes());
    out[4..8].copy_from_slice(&minor.to_le_bytes());
    // capabilities_flags: u64 = 0 at 8..16
    out[16..20].copy_from_slice(&ib_start_align.to_le_bytes());
    out[20..24].copy_from_slice(&ib_size_align.to_le_bytes());
    out[24..28].copy_from_slice(&available_rings.to_le_bytes());
    // ip_discovery_version = 0 at 28..32
    out
}

pub fn encode_vram_gtt(vram_size: u64, vis_vram_size: u64, gtt_size: u64) -> [u8; 24] {
    let mut out = [0u8; 24];
    out[0..8].copy_from_slice(&vram_size.to_le_bytes());
    out[8..16].copy_from_slice(&vis_vram_size.to_le_bytes());
    out[16..24].copy_from_slice(&gtt_size.to_le_bytes());
    out
}

#[derive(Debug, Clone, Copy)]
pub struct HeapInfo {
    pub total: u64,
    pub usable: u64,
    pub usage: u64,
    pub max_alloc: u64,
}

pub fn encode_memory_info(vram: HeapInfo, vis_vram: HeapInfo, gtt: HeapInfo) -> [u8; 96] {
    let mut out = [0u8; 96];
    for (idx, h) in [vram, vis_vram, gtt].into_iter().enumerate() {
        let base = idx * 32;
        out[base..base + 8].copy_from_slice(&h.total.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&h.usable.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&h.usage.to_le_bytes());
        out[base + 24..base + 32].copy_from_slice(&h.max_alloc.to_le_bytes());
    }
    out
}

pub fn encode_gds_info() -> [u8; 32] {
    let mut out = [0u8; 32];
    // Polaris10 GDS: 0 gfx, 64 KiB total, matching live Debian 13 board-info.
    out[4..8].copy_from_slice(&65536u32.to_le_bytes());
    out[8..12].copy_from_slice(&65536u32.to_le_bytes());
    out
}

#[inline]
pub fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
pub fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
pub fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
pub fn read_i64(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
pub fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_i32(buf: &mut [u8], off: usize, v: i32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Wire layout of libdrm's drm_amdgpu_cs_chunk_ib. Offset zero is padding.
#[derive(Debug, PartialEq, Eq)]
pub struct IbChunk {
    pub flags: u32,
    pub va_start: u64,
    pub ib_bytes: u32,
    pub ip_type: u32,
    pub ip_instance: u32,
    pub ring: u32,
}

impl IbChunk {
    pub fn decode(raw: &[u8; 32]) -> Self {
        Self {
            flags: read_u32(raw, 4),
            va_start: read_u64(raw, 8),
            ib_bytes: read_u32(raw, 16),
            ip_type: read_u32(raw, 20),
            ip_instance: read_u32(raw, 24),
            ring: read_u32(raw, 28),
        }
    }
}

/// Validate a zero-copy linear VRAM DMA-BUF scanout import request against
/// Polaris10 DCE 11.2 hardware alignment and 40-bit address limits.
pub fn validate_vram_scanout_import(
    vram_mc_base: u64,
    vram_offset: u64,
    bo_size: u64,
    width: u32,
    height: u32,
    stride: u32,
    offset: u32,
    format: u32,
    modifier: u64,
) -> Result<(u64, u32), &'static str> {
    if modifier != DRM_FORMAT_MOD_LINEAR {
        return Err("non-linear scanout modifier unsupported");
    }
    if format != DRM_FORMAT_XRGB8888 && format != DRM_FORMAT_ARGB8888 {
        return Err("unsupported scanout pixel format");
    }
    if width == 0 || height == 0 || !stride.is_multiple_of(256) || !offset.is_multiple_of(256) {
        return Err("invalid scanout geometry or alignment");
    }
    let min_stride = width.checked_mul(4).ok_or("scanout width overflow")?;
    if stride < min_stride {
        return Err("scanout stride smaller than width");
    }
    let pitch_pixels = stride / 4;
    if !pitch_pixels.is_multiple_of(64) {
        return Err("scanout pitch not 64-pixel aligned");
    }
    let surf_bytes = u64::from(stride)
        .checked_mul(u64::from(height))
        .ok_or("scanout size overflow")?;
    let end_in_bo = u64::from(offset)
        .checked_add(surf_bytes)
        .ok_or("scanout offset overflow")?;
    if end_in_bo > bo_size {
        return Err("scanout exceeds BO size");
    }
    let surf_vram_off = vram_offset
        .checked_add(u64::from(offset))
        .ok_or("VRAM offset overflow")?;
    let gpu_mc_addr = vram_mc_base
        .checked_add(surf_vram_off)
        .ok_or("GPU MC address overflow")?;
    let gpu_mc_end = gpu_mc_addr
        .checked_add(surf_bytes)
        .ok_or("GPU MC end overflow")?;
    if !gpu_mc_addr.is_multiple_of(256) || gpu_mc_end > (1u64 << 40) {
        return Err("scanout surface violates 256B alignment or 40-bit DCE limit");
    }
    Ok((gpu_mc_addr, pitch_pixels))
}

/// Pure refcounted quiesce state machine for unified `saeos.amdgpu=desktop`.
/// Hardware activates on first render open or display enable, and quiesces
/// only when both `render_clients == 0` and `!display_active`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DesktopQuiesceState {
    pub render_clients: usize,
    pub display_active: bool,
    pub hw_running: bool,
}

impl DesktopQuiesceState {
    pub fn open_render(&mut self) -> bool {
        self.render_clients += 1;
        let started = !self.hw_running;
        self.hw_running = true;
        started
    }

    pub fn close_render(&mut self) -> bool {
        self.render_clients = self.render_clients.saturating_sub(1);
        self.maybe_quiesce()
    }

    pub fn activate_display(&mut self) -> bool {
        self.display_active = true;
        let started = !self.hw_running;
        self.hw_running = true;
        started
    }

    pub fn blank_display(&mut self) -> bool {
        self.display_active = false;
        self.maybe_quiesce()
    }

    fn maybe_quiesce(&mut self) -> bool {
        if self.hw_running && self.render_clients == 0 && !self.display_active {
            self.hw_running = false;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn decode_libdrm_ib() {
        let raw = [
            0, 0, 0, 0, 2, 0, 0, 0, 0, 16, 0, 0, 1, 0, 0, 0, 32, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0,
            4, 0, 0, 0,
        ];
        assert_eq!(
            super::IbChunk::decode(&raw),
            super::IbChunk {
                flags: 2,
                va_start: 0x1_0000_1000,
                ib_bytes: 32,
                ip_type: 2,
                ip_instance: 3,
                ring: 4
            }
        );
    }

    use super::*;

    #[test]
    fn device_info_layout_matches_linux_uapi() {
        let raw = encode_device_info(&DeviceInfoParams {
            device_id: 0x67df,
            pci_rev: 0xef,
            va_offset: 0x10000,
            va_max: 0x2_0000_0000,
            max_sclk_khz: 1_250_000,
            max_mclk_khz: 1_750_000,
            min_sclk_khz: 300_000,
            min_mclk_khz: 400_000,
        });
        assert_eq!(raw.len(), 440);
        assert_eq!(read_u32(&raw, 0), 0x67df);
        assert_eq!(read_u32(&raw, 12), 0xef);
        assert_eq!(read_u32(&raw, 16), AMDGPU_FAMILY_VI);
        assert_eq!(read_u32(&raw, 20), 4);
        assert_eq!(read_u32(&raw, 48), 32);
        assert_eq!(read_u32(&raw, 120), 0xff);
        assert_eq!(read_u64(&raw, 144), 0x10000);
        assert_eq!(read_u64(&raw, 152), 0x2_0000_0000);
        assert_eq!(read_u32(&raw, 176), AMDGPU_VRAM_TYPE_GDDR5);
        assert_eq!(read_u32(&raw, 240), 64);
        assert_eq!(read_u32(&raw, 244), 256);
        assert_eq!(read_u64(&raw, 368), 300_000);
        assert_eq!(read_u64(&raw, 376), 400_000);
    }

    #[test]
    fn mmr_allowlist_bounds() {
        assert!(is_allowed_mmr_range(0x2644, 32));
        assert!(is_allowed_mmr_range(0x2664, 16));
        assert!(is_allowed_mmr_range(0x263e, 1));
        assert!(is_allowed_mmr_range(0x263d, 1));
        assert!(is_allowed_mmr_range(0xa0d4, 1));
        assert!(is_allowed_mmr_range(0xa0d5, 1));
        assert!(is_allowed_mmr_range(0x9d8, 1));
        // Reject out-of-range, zero, overflow, and privileged control registers.
        assert!(!is_allowed_mmr_range(0x2644, 33));
        assert!(!is_allowed_mmr_range(0x2664, 17));
        assert!(!is_allowed_mmr_range(0x263e, 0));
        assert!(!is_allowed_mmr_range(0x0505, 1)); // VM_CONTEXT1_CNTL
        assert!(!is_allowed_mmr_range(0x3045, 1)); // CP_RB0_WPTR
        assert!(!is_allowed_mmr_range(u32::MAX, 1));
    }

    #[test]
    fn tile_mode_linear_slot8_matches_stage6() {
        // Slot 8 is linear general: ARRAY_MODE=LINEAR_GENERAL(1)<<2 | PIPE_CONFIG=P8_32x32_16x16(12)<<6
        assert_eq!(POLARIS10_GB_TILE_MODE[8], (1 << 2) | (12 << 6));
    }

    #[test]
    fn vram_scanout_import_validation() {
        let base = 0xf4_0000_0000u64;
        let bo_off = 0x1000_0000u64;
        let bo_size = 4 << 20; // 4 MiB >= 1280*720*4 (3.686 MiB)
        // Valid XRGB8888 and ARGB8888 linear scanouts.
        assert_eq!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5120,
                0,
                DRM_FORMAT_XRGB8888,
                DRM_FORMAT_MOD_LINEAR
            ),
            Ok((base + bo_off, 1280))
        );
        assert_eq!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5120,
                256,
                DRM_FORMAT_ARGB8888,
                DRM_FORMAT_MOD_LINEAR
            ),
            Ok((base + bo_off + 256, 1280))
        );
        // Reject non-linear modifier, wrong format, unaligned stride/offset, truncated BO.
        assert!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5120,
                0,
                DRM_FORMAT_XRGB8888,
                1
            )
            .is_err()
        );
        assert!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5120,
                0,
                0x3432_4742, // BGRX8888
                DRM_FORMAT_MOD_LINEAR
            )
            .is_err()
        );
        assert!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5124, // not 256-byte aligned
                0,
                DRM_FORMAT_XRGB8888,
                DRM_FORMAT_MOD_LINEAR
            )
            .is_err()
        );
        assert!(
            validate_vram_scanout_import(
                base,
                bo_off,
                1280 * 720 * 4 - 4096, // truncated BO
                1280,
                720,
                5120,
                0,
                DRM_FORMAT_XRGB8888,
                DRM_FORMAT_MOD_LINEAR
            )
            .is_err()
        );
        assert!(
            validate_vram_scanout_import(
                base,
                bo_off,
                bo_size,
                1280,
                720,
                5120,
                128, // offset not 256-byte aligned
                DRM_FORMAT_XRGB8888,
                DRM_FORMAT_MOD_LINEAR
            )
            .is_err()
        );
    }

    #[test]
    fn desktop_quiesce_refcount_state_machine() {
        let mut q = DesktopQuiesceState::default();
        assert!(q.open_render());
        assert!(q.hw_running);
        assert!(!q.activate_display());
        // Closing render client while display is active must NOT quiesce hardware.
        assert!(!q.close_render());
        assert!(q.hw_running);
        // Blanking display with 0 render clients must quiesce hardware.
        assert!(q.blank_display());
        assert!(!q.hw_running);

        // Reverse order: display first, render client second.
        assert!(q.activate_display());
        assert!(!q.open_render());
        assert!(!q.blank_display());
        assert!(q.hw_running);
        assert!(q.close_render());
        assert!(!q.hw_running);
    }
}

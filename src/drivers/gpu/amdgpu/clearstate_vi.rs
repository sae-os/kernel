// SPDX-License-Identifier: MIT
/*
 * Copyright 2014 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 *
 */

// AMD VI context defaults from Linux v6.12, drivers/gpu/drm/amd/amdgpu/clearstate_vi.h.
// All unlisted registers within each extent are cleared to zero.
type RegisterExtent = (u32, usize, &'static [(usize, u32)]);
pub const EXTENTS: &[RegisterExtent] = &[
    (
        0xa000,
        212,
        &[
            (13, 0x40004000),  // PA_SC_SCREEN_SCISSOR_BR
            (129, 0x80000000), // PA_SC_WINDOW_SCISSOR_TL
            (130, 0x40004000), // PA_SC_WINDOW_SCISSOR_BR
            (131, 0x0000ffff), // PA_SC_CLIPRECT_RULE
            (133, 0x40004000), // PA_SC_CLIPRECT_0_BR
            (135, 0x40004000), // PA_SC_CLIPRECT_1_BR
            (137, 0x40004000), // PA_SC_CLIPRECT_2_BR
            (139, 0x40004000), // PA_SC_CLIPRECT_3_BR
            (140, 0xaa99aaaa), // PA_SC_EDGERULE
            (142, 0xffffffff), // CB_TARGET_MASK
            (143, 0xffffffff), // CB_SHADER_MASK
            (144, 0x80000000), // PA_SC_GENERIC_SCISSOR_TL
            (145, 0x40004000), // PA_SC_GENERIC_SCISSOR_BR
            (148, 0x80000000), // PA_SC_VPORT_SCISSOR_0_TL
            (149, 0x40004000), // PA_SC_VPORT_SCISSOR_0_BR
            (150, 0x80000000), // PA_SC_VPORT_SCISSOR_1_TL
            (151, 0x40004000), // PA_SC_VPORT_SCISSOR_1_BR
            (152, 0x80000000), // PA_SC_VPORT_SCISSOR_2_TL
            (153, 0x40004000), // PA_SC_VPORT_SCISSOR_2_BR
            (154, 0x80000000), // PA_SC_VPORT_SCISSOR_3_TL
            (155, 0x40004000), // PA_SC_VPORT_SCISSOR_3_BR
            (156, 0x80000000), // PA_SC_VPORT_SCISSOR_4_TL
            (157, 0x40004000), // PA_SC_VPORT_SCISSOR_4_BR
            (158, 0x80000000), // PA_SC_VPORT_SCISSOR_5_TL
            (159, 0x40004000), // PA_SC_VPORT_SCISSOR_5_BR
            (160, 0x80000000), // PA_SC_VPORT_SCISSOR_6_TL
            (161, 0x40004000), // PA_SC_VPORT_SCISSOR_6_BR
            (162, 0x80000000), // PA_SC_VPORT_SCISSOR_7_TL
            (163, 0x40004000), // PA_SC_VPORT_SCISSOR_7_BR
            (164, 0x80000000), // PA_SC_VPORT_SCISSOR_8_TL
            (165, 0x40004000), // PA_SC_VPORT_SCISSOR_8_BR
            (166, 0x80000000), // PA_SC_VPORT_SCISSOR_9_TL
            (167, 0x40004000), // PA_SC_VPORT_SCISSOR_9_BR
            (168, 0x80000000), // PA_SC_VPORT_SCISSOR_10_TL
            (169, 0x40004000), // PA_SC_VPORT_SCISSOR_10_BR
            (170, 0x80000000), // PA_SC_VPORT_SCISSOR_11_TL
            (171, 0x40004000), // PA_SC_VPORT_SCISSOR_11_BR
            (172, 0x80000000), // PA_SC_VPORT_SCISSOR_12_TL
            (173, 0x40004000), // PA_SC_VPORT_SCISSOR_12_BR
            (174, 0x80000000), // PA_SC_VPORT_SCISSOR_13_TL
            (175, 0x40004000), // PA_SC_VPORT_SCISSOR_13_BR
            (176, 0x80000000), // PA_SC_VPORT_SCISSOR_14_TL
            (177, 0x40004000), // PA_SC_VPORT_SCISSOR_14_BR
            (178, 0x80000000), // PA_SC_VPORT_SCISSOR_15_TL
            (179, 0x40004000), // PA_SC_VPORT_SCISSOR_15_BR
            (181, 0x3f800000), // PA_SC_VPORT_ZMAX_0
            (183, 0x3f800000), // PA_SC_VPORT_ZMAX_1
            (185, 0x3f800000), // PA_SC_VPORT_ZMAX_2
            (187, 0x3f800000), // PA_SC_VPORT_ZMAX_3
            (189, 0x3f800000), // PA_SC_VPORT_ZMAX_4
            (191, 0x3f800000), // PA_SC_VPORT_ZMAX_5
            (193, 0x3f800000), // PA_SC_VPORT_ZMAX_6
            (195, 0x3f800000), // PA_SC_VPORT_ZMAX_7
            (197, 0x3f800000), // PA_SC_VPORT_ZMAX_8
            (199, 0x3f800000), // PA_SC_VPORT_ZMAX_9
            (201, 0x3f800000), // PA_SC_VPORT_ZMAX_10
            (203, 0x3f800000), // PA_SC_VPORT_ZMAX_11
            (205, 0x3f800000), // PA_SC_VPORT_ZMAX_12
            (207, 0x3f800000), // PA_SC_VPORT_ZMAX_13
            (209, 0x3f800000), // PA_SC_VPORT_ZMAX_14
            (211, 0x3f800000), // PA_SC_VPORT_ZMAX_15
        ],
    ),
    (
        0xa0d6,
        274,
        &[
            (42, 0xffffffff),  // VGT_MAX_VTX_INDX
            (224, 0x00000002), // SPI_PS_IN_CONTROL
        ],
    ),
    (0xa1f5, 6, &[]),
    (
        0xa200,
        157,
        &[
            (4, 0x00090000),   // PA_CL_CLIP_CNTL
            (5, 0x00000004),   // PA_SU_SC_MODE_CNTL
            (149, 0x00000100), // VGT_GS_PER_ES
            (150, 0x00000080), // VGT_ES_PER_GS
            (151, 0x00000002), // VGT_GS_PER_VS
        ],
    ),
    (0xa2a0, 2, &[]),
    (0xa2a3, 1, &[]),
    (
        0xa2a5,
        233,
        &[
            (5, 0x000000ff),   // IA_MULTI_VGT_PARAM
            (82, 0x00001000),  // PA_SC_LINE_CNTL
            (84, 0x00000005),  // PA_SU_VTX_CNTL
            (85, 0x3f800000),  // PA_CL_GB_VERT_CLIP_ADJ
            (86, 0x3f800000),  // PA_CL_GB_VERT_DISC_ADJ
            (87, 0x3f800000),  // PA_CL_GB_HORZ_CLIP_ADJ
            (88, 0x3f800000),  // PA_CL_GB_HORZ_DISC_ADJ
            (105, 0xffffffff), // PA_SC_AA_MASK_X0Y0_X1Y0
            (106, 0xffffffff), // PA_SC_AA_MASK_X0Y1_X1Y1
            (113, 0x0000001e), // VGT_VERTEX_REUSE_BLOCK_CNTL
            (114, 0x00000020), // VGT_OUT_DEALLOC_CNTL
        ],
    ),
];

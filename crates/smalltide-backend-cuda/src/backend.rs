//! NVIDIA CUDA Driver API `ComputeBackend` implementation (RTX 5070 Ti / Blackwell `sm_120`).

use crate::ffi::{
    check_cu, select_cubin_for_arch, CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuGraph, CuGraphNode, CuKernelNodeParams,
    CuGraphExec, CuMemAccessDesc, CuMemAllocFlags, CuMemAllocationProp,
    CuMemGenericAllocationHandle, CuMemLocation, CuModule, CuStream, CudaDeviceSummary,
    CudaRuntime, CUDA_ERROR_NOT_READY, CU_EVENT_DISABLE_TIMING, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTALLOC_PORTABLE, CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_NON_BLOCKING,
};
use smalltide_core::backend::{
    AttnPrepParams, ComputeBackend, DeviceBuf, DeviceInfo, Event, FlashDecodeParams, FusedMixParams,
    GemvSegment, Graph, GroupedMoeParams, MixRowsParams, MoeDispatchParams, PinnedBuf,
    PrefillAttnParams, QueueKind, Stream,
};
use smalltide_core::{DType, Result, SmallTideError};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct DevEntry {
    ptr: CuDevicePtr,
    size: usize,
    vmm_reserved: bool,
    host_mapped_view: bool,
}

struct PinnedEntry {
    ptr: *mut u8,
    size: usize,
}
unsafe impl Send for PinnedEntry {}
unsafe impl Sync for PinnedEntry {}

struct D2hBounce {
    ptr: *mut u8,
    cap: usize,
}
unsafe impl Send for D2hBounce {}

struct StreamEntry(CuStream);
unsafe impl Send for StreamEntry {}
unsafe impl Sync for StreamEntry {}

struct EventEntry(CuEvent);
unsafe impl Send for EventEntry {}
unsafe impl Sync for EventEntry {}

struct GraphEntry(CuGraphExec);
unsafe impl Send for GraphEntry {}
unsafe impl Sync for GraphEntry {}

struct KernelTable {
    noop: Option<CuFunction>,
    rmsnorm_f32: Option<CuFunction>,
    gemv_fp8_e4m3_f32: Option<CuFunction>,
    gemv_bf16_f32: Option<CuFunction>,
    #[allow(dead_code)]
    gemv_nvfp4_f32: Option<CuFunction>,
    #[allow(dead_code)]
    gemv_mxfp8_f32: Option<CuFunction>,
    moe_w13_swiglu_indirect: Option<CuFunction>,
    moe_w2_accum_indirect: Option<CuFunction>,
    router_topk8_f32: Option<CuFunction>,
    sconv_k4_decode_f32: Option<CuFunction>,
    kv_store_fp8_decode: Option<CuFunction>,
    flash_decode_fp8_split: Option<CuFunction>,
    flash_decode_fp8_reduce: Option<CuFunction>,
    head_l2_clip_f32: Option<CuFunction>,
    value_norm_no_gamma_f32: Option<CuFunction>,
    gate_attn_sigmoid_mul_f32: Option<CuFunction>,
    attn_res_mix_f32: Option<CuFunction>,
    gemv_f32: Option<CuFunction>,
    rel_table_f32: Option<CuFunction>,
    loop_control_prep_f32: Option<CuFunction>,
    loop_control_apply_f32: Option<CuFunction>,
    vec_add_f32: Option<CuFunction>,
    vec_scale_f32: Option<CuFunction>,
    vec_copy_f32: Option<CuFunction>,
    zero_f32: Option<CuFunction>,
    rescue_write_route: Option<CuFunction>,
    rescue_apply_patch: Option<CuFunction>,
    rescue_wait_and_patch: Option<CuFunction>,
    final_logit_softcap_f32: Option<CuFunction>,
    argmax_partial_f32: Option<CuFunction>,
    gemm_fp8_e4m3_batched_f32: Option<CuFunction>,
    gemm_f32_rows: Option<CuFunction>,
    attn_res_mix_rows_f32: Option<CuFunction>,
    head_l2_clip_rows_f32: Option<CuFunction>,
    sconv_k4_rows_f32: Option<CuFunction>,
    kv_store_fp8_rows: Option<CuFunction>,
    attn_prefill_fp8: Option<CuFunction>,
    router_topk8_rows: Option<CuFunction>,
    loop_control_prep_rows_f32: Option<CuFunction>,
    moe_w13_grouped: Option<CuFunction>,
    moe_w2_grouped: Option<CuFunction>,
    moe_reduce_rows: Option<CuFunction>,
    moe_w13_decode: Option<CuFunction>,
    moe_w2_decode: Option<CuFunction>,
    moe_post_decode: Option<CuFunction>,
    moe_w13_decode3: Option<CuFunction>,
    moe_w2_decode3: Option<CuFunction>,
    moe_w13_rows: Option<CuFunction>,
    moe_w2_rows: Option<CuFunction>,
    moe_w13_grouped_wmma: Option<CuFunction>,
    moe_w2_grouped_wmma: Option<CuFunction>,
    moe_w13_grouped_wmma2: Option<CuFunction>,
    moe_w2_grouped_wmma2: Option<CuFunction>,
    moe_w13_grouped_wmma_m64: Option<CuFunction>,
    moe_w2_grouped_wmma_m64: Option<CuFunction>,
    nvfp4_quant_rows: Option<CuFunction>,
    gemv_multi_bf16_stream: Option<CuFunction>,
    gemv_multi_bf16_mstream: Option<CuFunction>,
    gemv_multi_bf16_xstream: Option<CuFunction>,
    gemv_multi_bf16_xstream_f32: Option<CuFunction>,
    gemv_multi_bf16_xstream_sk: Option<CuFunction>,
    splitk_reduce_f32: Option<CuFunction>,
    gemv_multi_bf16_hstream: Option<CuFunction>,
    gemv_multi_bf16_hstream_sk: Option<CuFunction>,
    gemm_bf16_staged: Option<CuFunction>,
    f32_to_bf16_multi: Option<CuFunction>,
    gemm_f32_rows_few: Option<CuFunction>,
    gemm_f32_rows_wide: Option<CuFunction>,
    gemv_multi_f32_few: Option<CuFunction>,
    f32_to_bf16: Option<CuFunction>,
    attn_prefill_staged: Option<CuFunction>,
    attn_prefill_staged_nv: Option<CuFunction>,
    moe_w13_nvf4: Option<CuFunction>,
    moe_w2_nvf4: Option<CuFunction>,
    f32_to_f16: Option<CuFunction>,
    attn_prefill_wmma: Option<CuFunction>,
    attn_prefill_wmma_vt: Option<CuFunction>,
    kv_v_tiles_f16: Option<CuFunction>,
    kv_tiles_frag: Option<CuFunction>,
    prefetch: Option<CuFunction>,
    attn_prefill_wmma_split: Option<CuFunction>,
    attn_prefill_wmma_reduce: Option<CuFunction>,
    gemm_fp8_rows_wmma: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16_m32: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16_m64: Option<CuFunction>,
    gemm_fp8_rows_wmma_small: Option<CuFunction>,
    gemv_fp8_rows: Option<CuFunction>,
    gemv_bf16_rows: Option<CuFunction>,
    gemm_bf16_rows_wmma_small: Option<CuFunction>,
    gemm_bf16_rows_wmma_m32: Option<CuFunction>,
    gemm_bf16_rows_wmma_m64: Option<CuFunction>,
    sconv_rewind: Option<CuFunction>,
    argmax_rows: Option<CuFunction>,
    argmax_rows_part: Option<CuFunction>,
    argmax_rows_reduce: Option<CuFunction>,
    argmax_rows_reduce_max: Option<CuFunction>,
    logits_filter_rows: Option<CuFunction>,
    moe_group_rows3: Option<CuFunction>,
    router_topk8_group_rows: Option<CuFunction>,
    sconv_k4_rows_multi: Option<CuFunction>,
    moe_post_sconv_rows_multi: Option<CuFunction>,
    attn_prep_rows_multi: Option<CuFunction>,
    attn_prefill_wmma_split_multi: Option<CuFunction>,
    attn_prefill_wmma_reduce_multi: Option<CuFunction>,
    moe_post_rows: Option<CuFunction>,
    moe_post_sconv_rows: Option<CuFunction>,
    gemv_multi: Option<CuFunction>,
    gemv_multi_rows: Option<CuFunction>,
    gemv_multi_wmma: Option<CuFunction>,
    gemv_multi_wmma_m32: Option<CuFunction>,
    gemv_multi_wmma_m64: Option<CuFunction>,
    gemv_multi_wmma_bf16: Option<CuFunction>,
    gemv_multi_wmma_bf16_m32: Option<CuFunction>,
    gemv_multi_wmma_bf16_m64: Option<CuFunction>,
    attn_prep_decode: Option<CuFunction>,
    attn_prep_rows: Option<CuFunction>,
    fused_mix_decode: Option<CuFunction>,
    mix_rows: Option<CuFunction>,
    ctrl_prep_multi: Option<CuFunction>,
    ctrl_apply_norm_multi: Option<CuFunction>,
    dspark_mix_rms: Option<CuFunction>,
    dspark_head_norm_rope: Option<CuFunction>,
    dspark_ctx_store: Option<CuFunction>,
    dspark_attn: Option<CuFunction>,
    silu_mul: Option<CuFunction>,
    dspark_z: Option<CuFunction>,
    dspark_cell: Option<CuFunction>,
    dspark_logits_argmax: Option<CuFunction>,
    dspark_argmax_final: Option<CuFunction>,
    dspark_argmax_final_margin: Option<CuFunction>,
    dspark_quant_fold_fp8: Option<CuFunction>,
    dspark_logits_argmax_fp8: Option<CuFunction>,
    dspark_rnn_step: Option<CuFunction>,
    dspark_ctx_store_fp8: Option<CuFunction>,
    dspark_attn_fp8_split: Option<CuFunction>,
    dspark_attn_reduce: Option<CuFunction>,
    dspark_embed_prep: Option<CuFunction>,
    add_rmsnorm_rows: Option<CuFunction>,
    dspark_qk_norm_rope: Option<CuFunction>,
    dflash2_attn_fp8_split: Option<CuFunction>,
    dflash2_conv_prepare: Option<CuFunction>,
    dflash2_conv_finish_add_rmsnorm: Option<CuFunction>,
    topk16_rows_part: Option<CuFunction>,
    topk16_rows_reduce: Option<CuFunction>,
    vit_gemm_bf16: Option<CuFunction>,
    vit_epilogue: Option<CuFunction>,
    vit_ln: Option<CuFunction>,
    vit_rope: Option<CuFunction>,
    vit_attn: Option<CuFunction>,
}
unsafe impl Send for KernelTable {}
unsafe impl Sync for KernelTable {}

/// All expected kernel symbol names exported by `smalltide_cuda.cu`.
pub const EXPECTED_KERNEL_NAMES: &[&str] = &[
    "smalltide_noop",
    "smalltide_rmsnorm_f32",
    "smalltide_gemv_fp8_e4m3_f32",
    "smalltide_gemv_bf16_f32",
    "smalltide_gemv_nvfp4_f32",
    "smalltide_gemv_mxfp8_f32",
    "smalltide_moe_w13_swiglu_indirect",
    "smalltide_moe_w2_accum_indirect",
    "smalltide_router_topk8_f32",
    "smalltide_sconv_k4_decode_f32",
    "smalltide_kv_store_fp8_decode",
    "smalltide_flash_decode_fp8_split",
    "smalltide_flash_decode_fp8_reduce",
    "smalltide_head_l2_clip_f32",
    "smalltide_value_norm_no_gamma_f32",
    "smalltide_gate_attn_sigmoid_mul_f32",
    "smalltide_attn_res_mix_f32",
    "smalltide_gemv_f32",
    "smalltide_rel_table_f32",
    "smalltide_loop_control_prep_f32",
    "smalltide_loop_control_apply_f32",
    "smalltide_vec_add_f32",
    "smalltide_vec_scale_f32",
    "smalltide_vec_copy_f32",
    "smalltide_zero_f32",
    "smalltide_rescue_write_route",
    "smalltide_rescue_apply_patch",
    "smalltide_rescue_wait_and_patch",
    "smalltide_final_logit_softcap_f32",
    "smalltide_argmax_partial_f32",
    "smalltide_gemm_fp8_e4m3_batched_f32",
    "smalltide_gemm_f32_rows",
    "smalltide_attn_res_mix_rows_f32",
    "smalltide_head_l2_clip_rows_f32",
    "smalltide_sconv_k4_rows_f32",
    "smalltide_kv_store_fp8_rows",
    "smalltide_attn_prefill_fp8",
    "smalltide_router_topk8_rows",
    "smalltide_loop_control_prep_rows_f32",
    "smalltide_moe_w13_grouped",
    "smalltide_moe_w2_grouped",
    "smalltide_moe_reduce_rows",
    "smalltide_moe_w13_decode",
    "smalltide_moe_w2_decode",
    "smalltide_moe_post_decode",
    "smalltide_moe_w13_decode3",
    "smalltide_moe_w2_decode3",
    "smalltide_moe_w13_rows",
    "smalltide_moe_w2_rows",
    "smalltide_moe_w13_grouped_wmma",
    "smalltide_moe_w2_grouped_wmma",
    "smalltide_moe_w13_grouped_wmma2",
    "smalltide_moe_w2_grouped_wmma2",
    "smalltide_moe_w13_grouped_wmma_m64",
    "smalltide_moe_w2_grouped_wmma_m64",
    "smalltide_nvfp4_quant_rows",
    "smalltide_gemv_multi_bf16_stream",
    "smalltide_gemv_multi_bf16_mstream",
    "smalltide_gemv_multi_bf16_xstream",
    "smalltide_gemv_multi_bf16_xstream_f32",
    "smalltide_gemv_multi_bf16_xstream_sk",
    "smalltide_splitk_reduce_f32",
    "smalltide_gemv_multi_bf16_hstream",
    "smalltide_gemv_multi_bf16_hstream_sk",
    "smalltide_gemm_bf16_staged",
    "smalltide_f32_to_bf16_multi",
    "smalltide_gemm_f32_rows_few",
    "smalltide_gemm_f32_rows_wide",
    "smalltide_gemv_multi_f32_few",
    "smalltide_f32_to_bf16",
    "smalltide_attn_prefill_staged",
    "smalltide_attn_prefill_staged_nv",
    "smalltide_moe_w13_nvf4",
    "smalltide_moe_w2_nvf4",
    "smalltide_f32_to_f16",
    "smalltide_attn_prefill_wmma",
    "smalltide_attn_prefill_wmma_vt",
    "smalltide_kv_v_tiles_f16",
    "smalltide_kv_tiles_frag",
    "smalltide_prefetch",
    "smalltide_attn_prefill_wmma_split",
    "smalltide_attn_prefill_wmma_reduce",
    "smalltide_gemm_fp8_rows_wmma",
    "smalltide_gemm_fp8_rows_wmma_x16",
    "smalltide_gemm_fp8_rows_wmma_x16_m32",
    "smalltide_gemm_fp8_rows_wmma_x16_m64",
    "smalltide_gemm_fp8_rows_wmma_small",
    "smalltide_gemv_fp8_rows",
    "smalltide_gemv_bf16_rows",
    "smalltide_gemm_bf16_rows_wmma_small",
    "smalltide_gemm_bf16_rows_wmma_m32",
    "smalltide_gemm_bf16_rows_wmma_m64",
    "smalltide_sconv_rewind",
    "smalltide_argmax_rows",
    "smalltide_argmax_rows_part",
    "smalltide_argmax_rows_reduce",
    "smalltide_argmax_rows_reduce_max",
    "smalltide_logits_filter_rows",
    "smalltide_moe_group_rows3",
    "smalltide_router_topk8_group_rows",
    "smalltide_sconv_k4_rows_multi",
    "smalltide_moe_post_sconv_rows_multi",
    "smalltide_attn_prep_rows_multi",
    "smalltide_attn_prefill_wmma_split_multi",
    "smalltide_attn_prefill_wmma_reduce_multi",
    "smalltide_moe_post_rows",
    "smalltide_moe_post_sconv_rows",
    "smalltide_gemv_multi",
    "smalltide_gemv_multi_rows",
    "smalltide_gemv_multi_wmma",
    "smalltide_gemv_multi_wmma_m32",
    "smalltide_gemv_multi_wmma_m64",
    "smalltide_gemv_multi_wmma_bf16",
    "smalltide_gemv_multi_wmma_bf16_m32",
    "smalltide_gemv_multi_wmma_bf16_m64",
    "smalltide_attn_prep_decode",
    "smalltide_attn_prep_rows",
    "smalltide_fused_mix_decode",
    "smalltide_mix_rows",
    "smalltide_ctrl_prep_multi",
    "smalltide_ctrl_apply_norm_multi",
    "smalltide_dspark_mix_rms",
    "smalltide_dspark_head_norm_rope",
    "smalltide_dspark_ctx_store",
    "smalltide_dspark_attn",
    "smalltide_silu_mul",
    "smalltide_dspark_z",
    "smalltide_dspark_cell",
    "smalltide_dspark_logits_argmax",
    "smalltide_dspark_argmax_final",
    "smalltide_dspark_argmax_final_margin",
    "smalltide_dspark_quant_fold_fp8",
    "smalltide_dspark_logits_argmax_fp8",
    "smalltide_dspark_rnn_step",
    "smalltide_dspark_ctx_store_fp8",
    "smalltide_dspark_attn_fp8_split",
    "smalltide_dspark_attn_reduce",
    "smalltide_dspark_embed_prep",
    "smalltide_add_rmsnorm_rows",
    "smalltide_dspark_qk_norm_rope",
    "smalltide_dflash2_attn_fp8_split",
    "smalltide_dflash2_conv_prepare",
    "smalltide_dflash2_conv_finish_add_rmsnorm",
    "smalltide_topk16_rows_part",
    "smalltide_topk16_rows_reduce",
    "smalltide_vit_gemm_bf16",
    "smalltide_vit_epilogue",
    "smalltide_vit_ln",
    "smalltide_vit_rope",
    "smalltide_vit_attn",
];

struct SegTimer {
    events: Vec<CuEvent>,
    marks: Vec<&'static str>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for SegTimer {}

struct KernelTimer {
    events: Vec<CuEvent>,
    cursor: usize,
    pending: Vec<(&'static str, usize)>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for KernelTimer {}

pub struct CudaBackend {
    rt: Arc<CudaRuntime>,
    device: CuDevice,
    ctx: CuContext,
    summary: CudaDeviceSummary,
    module: Option<CuModule>,
    kernels: KernelTable,
    next_id: AtomicU64,
    launch_epoch: AtomicU64,
    stat_launches: AtomicU64,
    stat_launch_total: AtomicU64,
    stat_launch_ns: AtomicU64,
    stat_syncs: AtomicU64,
    stat_sync_ns: AtomicU64,
    seg_kernels: bool,
    has_seg_timer: std::sync::atomic::AtomicBool,
    has_kernel_timer: std::sync::atomic::AtomicBool,
    seg_timer: Mutex<Option<SegTimer>>,
    kernel_timer: Mutex<Option<KernelTimer>>,
    dev_bufs: Mutex<HashMap<u64, DevEntry>>,
    pinned_bufs: Mutex<HashMap<u64, PinnedEntry>>,
    streams: Mutex<HashMap<u64, StreamEntry>>,
    events: Mutex<HashMap<u64, EventEntry>>,
    graphs: Mutex<HashMap<u64, GraphEntry>>,
    vmm_handles: Mutex<HashMap<u64, (CuMemGenericAllocationHandle, usize)>>,
    gemm_x16: Mutex<Option<DeviceBuf>>,
    /// `rel_proj` tables as f16, by the f32 table's device address (staged attention reads the
    /// relative bias factors on the tensor cores).
    rel16: Mutex<HashMap<u64, DeviceBuf>>,
    /// `prefetch_weights` (kernels/stream_ops.cuh smalltide_prefetch), opt-in with
    /// `SMALLTIDE_PREFETCH=1`: measured no gain on a draft-verify step (13.3 / 15.3 ms with it,
    /// 12.8 / 13.6 without). The gap before the next projection (15 to 35 us) is shorter than the
    /// read of its weights (28 us), and the projection's blocks then queue behind the prefetch's.
    prefetch_on: bool,
    prefetch_sink: Mutex<Option<DeviceBuf>>,
    /// Native NVFP4 tensor-core MoE for chunked prefill (kernels/native_moe_ops.cuh): on when the
    /// cubin has the kernels (sm_120a) unless `SMALLTIDE_MOE_NATIVE=0`.
    moe_native_on: bool,
    moe_native: Mutex<Option<NativeMoeScratch>>,
    /// Launches between two `cuStreamQuery` calls (0 = never). Under WDDM the driver queues
    /// launches and submits them in batches; without a nudge the card idles while a decode
    /// step's ~1,000 launches are queued and only then starts on them (`SMALLTIDE_CUDA_FLUSH`).
    flush_every: u64,
    /// Deferred launches replayed as cached graphs (`SMALLTIDE_CUDA_GRAPH=0` launches eagerly).
    auto_graph_on: bool,
    auto_graph: Mutex<AutoGraph>,
    d2h_bounce: Mutex<Option<D2hBounce>>,
    #[cfg(windows)]
    wddm: Option<crate::wddm::Adapter>,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

/// Tile shape of `smalltide_moe_w13_nvf4` / `smalltide_moe_w2_nvf4` (kernels/native_moe_ops.cuh:
/// ST_NVF4_ROWS, ST_NVF4_OUTS, ST_NVF4_THREADS).
const NVF4_ITEM_PAIRS: usize = 256;
const NVF4_BLOCK_OUTS: usize = 128;
const NVF4_BLOCK_THREADS: u32 = 512;

/// NVFP4-quantized expert inputs of one chunk: the rows' MoE inputs (`x*`) and the pairs' mid
/// activations (`m*`): packed E2M1 nibbles, one E4M3 scale per 16 values, one f32 scale per row.
#[derive(Clone, Copy)]
struct NativeMoeScratch {
    rows: usize,
    hidden: usize,
    inter: usize,
    xq: DeviceBuf,
    xs: DeviceBuf,
    xo: DeviceBuf,
    mq: DeviceBuf,
    ms: DeviceBuf,
    mo: DeviceBuf,
}

// ---------------------------------------------------------------------------
// Auto graphs. A decode / verify step is ~1,000 small kernels on one stream. Launched one by one
// each costs 4-6 us (the launch call, plus per-submission overhead on the card), replayed from a
// CUDA graph 0.9 us (measured on an RTX PRO 6000 under WDDM), and setting a node's arguments
// before a replay 0.2 us. So launches are not issued when the engine makes them: they are
// collected per stream, and the run is issued when anything else touches the stream (a copy, an
// event, a sync). A run whose shape (kernels, grids, argument sizes) was seen before replays its
// cached graph after updating the nodes whose arguments changed; the first sighting is launched
// eagerly. Order on the stream is exactly what the engine asked for.
// ---------------------------------------------------------------------------
thread_local! {
    /// (address, size) of the values recently passed to `arg(..)` on this thread: a launch looks
    /// its argument pointers up here (latest entry first) to keep a copy of each argument.
    static ARG_SIZES: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// Set by `prefetch_weights` around its launch: the launch becomes a detached graph node.
    static DETACH_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct DeferredLaunch {
    func: CuFunction,
    grid: (u32, u32, u32),
    block: u32,
    shared: u32,
    name: &'static str,
    /// First argument in `PendingRun::arg_meta` and their count.
    arg0: u32,
    n_args: u32,
    /// A node nothing waits for (a prefetch): the next kernel depends on the one before it.
    /// It exists only in a replayed graph; an eager run skips it.
    detached: bool,
}

#[derive(Default)]
struct PendingRun {
    items: Vec<DeferredLaunch>,
    /// (offset in `blob` in 8-byte words, size in bytes) per argument.
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    hash: u64,
}

impl PendingRun {
    fn clear(&mut self) {
        self.items.clear();
        self.arg_meta.clear();
        self.blob.clear();
        self.hash = 0xcbf2_9ce4_8422_2325;
    }
}

struct AutoGraphEntry {
    graph: CuGraph,
    exec: CuGraphExec,
    nodes: Vec<CuGraphNode>,
    /// The arguments the nodes currently hold, in the run's layout, and their launch dimensions
    /// (grid x, y, z, block, shared bytes).
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    dims: Vec<[u32; 5]>,
    last_used: u64,
    /// `SMALLTIDE_GRAPH_KTIMING`: an event before the first kernel and one after each.
    events: Vec<CuEvent>,
}

#[derive(Default)]
struct AutoGraph {
    pending: HashMap<u64, PendingRun>,
    cache: HashMap<u64, AutoGraphEntry>,
    /// Sightings of a run shape that has no graph (u32::MAX: building one failed).
    seen: HashMap<u64, u32>,
    tick: u64,
    stat_graph_runs: u64,
    stat_graph_nodes: u64,
    stat_updates: u64,
    stat_eager: u64,
    stat_builds: u64,
    /// `SMALLTIDE_GRAPH_KTIMING`: launches and milliseconds on the device per kernel name.
    ktimes: HashMap<&'static str, (u64, f64)>,
}

/// Shared memory the staged GEMM asks for at most (two stages of 128 bytes per row and output).
const GEMM_STAGED_SHARED_MAX: usize = 2 * (160 + 256) * 128;
/// Dynamic shared memory for `smalltide_attn_prefill_staged{,_nv}`: `AS_DEPTH * sizeof(AttnStage)`
/// (`4 * 520 * 16 = 33,280` bytes; paired with 34,816 bytes static shared -> 66.5 KB total).
const ATTN_STAGED_DYN_SHARED: usize = 4 * 520 * 16;

/// Rows and outputs per block of `smalltide_gemm_bf16_staged` for `m` rows and `n` outputs.
///
/// An SM holds one block, so the blocks run in waves of `sms`; the kernel's time is close to
/// `waves * (fixed + mma of a tile)` per span of inputs, the fixed part (copies into shared memory,
/// the barrier) about what 290 mma cost. So: the output tile widths that split `n` evenly, for each
/// the fewest waves whose blocks hold all the rows, and of those the cheapest. `rn_max` is the
/// largest rows + outputs the shared memory holds. Outputs come in multiples of 32 (a warp's).
fn gemm_staged_tile(m: usize, n: usize, sms: usize, rn_max: usize) -> (u32, u32) {
    const R_MAX: usize = 160;
    const N_MAX: usize = 256;
    let mut best = (f64::INFINITY, 128.min(rn_max.saturating_sub(N_MAX)).max(4), N_MAX);
    let cb_min = n.div_ceil(N_MAX).max(1);
    for cb in cb_min..=sms.max(cb_min).min(n.div_ceil(32).max(cb_min)) {
        let nb = n.div_ceil(cb).div_ceil(32) * 32;
        if nb > N_MAX {
            continue;
        }
        for waves in 1..=64usize {
            let rb = sms * waves / cb;
            if rb == 0 {
                continue;
            }
            let r = m.div_ceil(rb).div_ceil(4) * 4;
            if r > R_MAX || r + nb > rn_max {
                continue;
            }
            let cost = waves as f64 * (0.58 + 0.002 * (r * nb) as f64 / 64.0);
            if cost < best.0 {
                best = (cost, r, nb);
            }
            break;
        }
    }
    (best.1 as u32, best.2 as u32)
}

const AUTO_GRAPH_MIN_RUN: usize = 12;
const AUTO_GRAPH_CACHE: usize = 64;

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    ARG_SIZES.with(|s| s.borrow_mut().push((v as *mut T as usize, std::mem::size_of::<T>() as u32)));
    v as *mut T as *mut c_void
}

#[repr(C)]
struct CtrlMultiC {
    out: [CuDevicePtr; 4],
    cur: [CuDevicePtr; 4],
    msg: [CuDevicePtr; 4],
    gain: [CuDevicePtr; 4],
    forget: [CuDevicePtr; 4],
    norm_w: [CuDevicePtr; 4],
    norm_out: [CuDevicePtr; 4],
    hidden: u32,
    eps: f32,
}

#[repr(C)]
struct AttnPrepArgsC {
    q: CuDevicePtr,
    r: CuDevicePtr,
    k_raw: CuDevicePtr,
    v_raw: CuDevicePtr,
    k_dyn: CuDevicePtr,
    v_dyn: CuDevicePtr,
    sconv_k: CuDevicePtr,
    sconv_v: CuDevicePtr,
    k_w: CuDevicePtr,
    v_w: CuDevicePtr,
    q_scale: CuDevicePtr,
    r_scale: CuDevicePtr,
    rel_proj: CuDevicePtr,
    rel_table: CuDevicePtr,
    k_cache: CuDevicePtr,
    k_scales: CuDevicePtr,
    v_cache: CuDevicePtr,
    v_scales: CuDevicePtr,
    n_q: u32,
    n_kv: u32,
    max_seq: u32,
    slot: u32,
    rel_extent: u32,
    qk_thr: f32,
    rel_thr: f32,
    tau: f32,
    eps: f32,
    page_table: CuDevicePtr,
    v_q4: u32,
}

impl CudaBackend {
    /// Picks the NVIDIA GPU with the largest VRAM (or `SMALLTIDE_CUDA_DEVICE` if set).
    pub fn new_auto() -> Result<Self> {
        let rt = Arc::new(CudaRuntime::load()?);
        let devs = rt.probe_devices()?;
        if devs.is_empty() {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: "no NVIDIA CUDA devices found".into(),
            });
        }
        let chosen = if let Ok(s) = std::env::var("SMALLTIDE_CUDA_DEVICE") {
            let idx: i32 = s.trim().parse().map_err(|_| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid SMALLTIDE_CUDA_DEVICE={s:?}"),
            })?;
            devs.into_iter()
                .find(|d| d.index == idx)
                .ok_or_else(|| SmallTideError::Backend {
                    backend: "cuda",
                    message: format!("CUDA device {idx} not found"),
                })?
        } else {
            devs.into_iter()
                .max_by_key(|d| d.total_vram_bytes)
                .unwrap()
        };
        Self::new_with_runtime(rt, chosen)
    }

    pub fn new(device_index: i32) -> Result<Self> {
        let rt = Arc::new(CudaRuntime::load()?);
        let chosen = rt
            .probe_devices()?
            .into_iter()
            .find(|d| d.index == device_index)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("CUDA device {device_index} not found"),
            })?;
        Self::new_with_runtime(rt, chosen)
    }

    fn new_with_runtime(rt: Arc<CudaRuntime>, summary: CudaDeviceSummary) -> Result<Self> {
        let mut device: CuDevice = 0;
        check_cu(unsafe { (rt.cu_device_get)(&mut device, summary.index) }, "cuDeviceGet")?;
        let mut ctx: CuContext = std::ptr::null_mut();
        check_cu(unsafe { (rt.cu_ctx_create)(&mut ctx, 0, device) }, "cuCtxCreate")?;

        let (_cubin_arch, cubin_bytes) = select_cubin_for_arch(&summary.arch_name);
        let module = if !cubin_bytes.is_empty() {
            let mut m: CuModule = std::ptr::null_mut();
            check_cu(
                unsafe { (rt.cu_module_load_data)(&mut m, cubin_bytes.as_ptr() as *const c_void) },
                "cuModuleLoadData",
            )?;
            Some(m)
        } else {
            None
        };

        let load_fn = |name: &str| -> Option<CuFunction> {
            module.and_then(|m| rt.get_function(m, name).ok())
        };
        let mut kernels = KernelTable {
            noop: load_fn("smalltide_noop"),
            rmsnorm_f32: load_fn("smalltide_rmsnorm_f32"),
            gemv_fp8_e4m3_f32: load_fn("smalltide_gemv_fp8_e4m3_f32"),
            gemv_bf16_f32: load_fn("smalltide_gemv_bf16_f32"),
            gemv_nvfp4_f32: load_fn("smalltide_gemv_nvfp4_f32"),
            gemv_mxfp8_f32: load_fn("smalltide_gemv_mxfp8_f32"),
            moe_w13_swiglu_indirect: load_fn("smalltide_moe_w13_swiglu_indirect"),
            moe_w2_accum_indirect: load_fn("smalltide_moe_w2_accum_indirect"),
            router_topk8_f32: load_fn("smalltide_router_topk8_f32"),
            sconv_k4_decode_f32: load_fn("smalltide_sconv_k4_decode_f32"),
            kv_store_fp8_decode: load_fn("smalltide_kv_store_fp8_decode"),
            flash_decode_fp8_split: load_fn("smalltide_flash_decode_fp8_split"),
            flash_decode_fp8_reduce: load_fn("smalltide_flash_decode_fp8_reduce"),
            head_l2_clip_f32: load_fn("smalltide_head_l2_clip_f32"),
            value_norm_no_gamma_f32: load_fn("smalltide_value_norm_no_gamma_f32"),
            gate_attn_sigmoid_mul_f32: load_fn("smalltide_gate_attn_sigmoid_mul_f32"),
            attn_res_mix_f32: load_fn("smalltide_attn_res_mix_f32"),
            gemv_f32: load_fn("smalltide_gemv_f32"),
            rel_table_f32: load_fn("smalltide_rel_table_f32"),
            loop_control_prep_f32: load_fn("smalltide_loop_control_prep_f32"),
            loop_control_apply_f32: load_fn("smalltide_loop_control_apply_f32"),
            vec_add_f32: load_fn("smalltide_vec_add_f32"),
            vec_scale_f32: load_fn("smalltide_vec_scale_f32"),
            vec_copy_f32: load_fn("smalltide_vec_copy_f32"),
            zero_f32: load_fn("smalltide_zero_f32"),
            rescue_write_route: load_fn("smalltide_rescue_write_route"),
            rescue_apply_patch: load_fn("smalltide_rescue_apply_patch"),
            rescue_wait_and_patch: load_fn("smalltide_rescue_wait_and_patch"),
            final_logit_softcap_f32: load_fn("smalltide_final_logit_softcap_f32"),
            argmax_partial_f32: load_fn("smalltide_argmax_partial_f32"),
            gemm_fp8_e4m3_batched_f32: load_fn("smalltide_gemm_fp8_e4m3_batched_f32"),
            gemm_f32_rows: load_fn("smalltide_gemm_f32_rows"),
            attn_res_mix_rows_f32: load_fn("smalltide_attn_res_mix_rows_f32"),
            head_l2_clip_rows_f32: load_fn("smalltide_head_l2_clip_rows_f32"),
            sconv_k4_rows_f32: load_fn("smalltide_sconv_k4_rows_f32"),
            kv_store_fp8_rows: load_fn("smalltide_kv_store_fp8_rows"),
            attn_prefill_fp8: load_fn("smalltide_attn_prefill_fp8"),
            router_topk8_rows: load_fn("smalltide_router_topk8_rows"),
            loop_control_prep_rows_f32: load_fn("smalltide_loop_control_prep_rows_f32"),
            moe_w13_grouped: load_fn("smalltide_moe_w13_grouped"),
            moe_w2_grouped: load_fn("smalltide_moe_w2_grouped"),
            moe_reduce_rows: load_fn("smalltide_moe_reduce_rows"),
            moe_w13_decode: load_fn("smalltide_moe_w13_decode"),
            moe_w2_decode: load_fn("smalltide_moe_w2_decode"),
            moe_post_decode: load_fn("smalltide_moe_post_decode"),
            moe_w13_decode3: load_fn("smalltide_moe_w13_decode3"),
            moe_w2_decode3: load_fn("smalltide_moe_w2_decode3"),
            moe_w13_rows: load_fn("smalltide_moe_w13_rows"),
            moe_w2_rows: load_fn("smalltide_moe_w2_rows"),
            moe_w13_grouped_wmma: load_fn("smalltide_moe_w13_grouped_wmma"),
            moe_w2_grouped_wmma: load_fn("smalltide_moe_w2_grouped_wmma"),
            moe_w13_grouped_wmma2: load_fn("smalltide_moe_w13_grouped_wmma2"),
            moe_w2_grouped_wmma2: load_fn("smalltide_moe_w2_grouped_wmma2"),
            moe_w13_grouped_wmma_m64: load_fn("smalltide_moe_w13_grouped_wmma_m64"),
            moe_w2_grouped_wmma_m64: load_fn("smalltide_moe_w2_grouped_wmma_m64"),
            nvfp4_quant_rows: load_fn("smalltide_nvfp4_quant_rows"),
            gemv_multi_bf16_stream: load_fn("smalltide_gemv_multi_bf16_stream"),
            gemv_multi_bf16_mstream: load_fn("smalltide_gemv_multi_bf16_mstream"),
            gemv_multi_bf16_xstream: load_fn("smalltide_gemv_multi_bf16_xstream"),
            gemv_multi_bf16_xstream_f32: load_fn("smalltide_gemv_multi_bf16_xstream_f32"),
            gemv_multi_bf16_xstream_sk: load_fn("smalltide_gemv_multi_bf16_xstream_sk"),
            splitk_reduce_f32: load_fn("smalltide_splitk_reduce_f32"),
            gemv_multi_bf16_hstream: load_fn("smalltide_gemv_multi_bf16_hstream"),
            gemv_multi_bf16_hstream_sk: load_fn("smalltide_gemv_multi_bf16_hstream_sk"),
            gemm_bf16_staged: load_fn("smalltide_gemm_bf16_staged"),
            f32_to_bf16_multi: load_fn("smalltide_f32_to_bf16_multi"),
            gemm_f32_rows_few: load_fn("smalltide_gemm_f32_rows_few"),
            gemm_f32_rows_wide: load_fn("smalltide_gemm_f32_rows_wide"),
            gemv_multi_f32_few: load_fn("smalltide_gemv_multi_f32_few"),
            f32_to_bf16: load_fn("smalltide_f32_to_bf16"),
            attn_prefill_staged: load_fn("smalltide_attn_prefill_staged"),
            attn_prefill_staged_nv: load_fn("smalltide_attn_prefill_staged_nv"),
            moe_w13_nvf4: load_fn("smalltide_moe_w13_nvf4"),
            moe_w2_nvf4: load_fn("smalltide_moe_w2_nvf4"),
            f32_to_f16: load_fn("smalltide_f32_to_f16"),
            attn_prefill_wmma: load_fn("smalltide_attn_prefill_wmma"),
            attn_prefill_wmma_vt: load_fn("smalltide_attn_prefill_wmma_vt"),
            kv_v_tiles_f16: load_fn("smalltide_kv_v_tiles_f16"),
            kv_tiles_frag: load_fn("smalltide_kv_tiles_frag"),
            prefetch: load_fn("smalltide_prefetch"),
            attn_prefill_wmma_split: load_fn("smalltide_attn_prefill_wmma_split"),
            attn_prefill_wmma_reduce: load_fn("smalltide_attn_prefill_wmma_reduce"),
            gemm_fp8_rows_wmma: load_fn("smalltide_gemm_fp8_rows_wmma"),
            gemm_fp8_rows_wmma_x16: load_fn("smalltide_gemm_fp8_rows_wmma_x16"),
            gemm_fp8_rows_wmma_x16_m32: load_fn("smalltide_gemm_fp8_rows_wmma_x16_m32"),
            gemm_fp8_rows_wmma_x16_m64: load_fn("smalltide_gemm_fp8_rows_wmma_x16_m64"),
            gemm_fp8_rows_wmma_small: load_fn("smalltide_gemm_fp8_rows_wmma_small"),
            gemv_fp8_rows: load_fn("smalltide_gemv_fp8_rows"),
            gemv_bf16_rows: load_fn("smalltide_gemv_bf16_rows"),
            gemm_bf16_rows_wmma_small: load_fn("smalltide_gemm_bf16_rows_wmma_small"),
            gemm_bf16_rows_wmma_m32: load_fn("smalltide_gemm_bf16_rows_wmma_m32"),
            gemm_bf16_rows_wmma_m64: load_fn("smalltide_gemm_bf16_rows_wmma_m64"),
            sconv_rewind: load_fn("smalltide_sconv_rewind"),
            argmax_rows: load_fn("smalltide_argmax_rows"),
            argmax_rows_part: load_fn("smalltide_argmax_rows_part"),
            argmax_rows_reduce: load_fn("smalltide_argmax_rows_reduce"),
            argmax_rows_reduce_max: load_fn("smalltide_argmax_rows_reduce_max"),
            logits_filter_rows: load_fn("smalltide_logits_filter_rows"),
            moe_group_rows3: load_fn("smalltide_moe_group_rows3"),
            router_topk8_group_rows: load_fn("smalltide_router_topk8_group_rows"),
            sconv_k4_rows_multi: load_fn("smalltide_sconv_k4_rows_multi"),
            moe_post_sconv_rows_multi: load_fn("smalltide_moe_post_sconv_rows_multi"),
            attn_prep_rows_multi: load_fn("smalltide_attn_prep_rows_multi"),
            attn_prefill_wmma_split_multi: load_fn("smalltide_attn_prefill_wmma_split_multi"),
            attn_prefill_wmma_reduce_multi: load_fn("smalltide_attn_prefill_wmma_reduce_multi"),
            moe_post_rows: load_fn("smalltide_moe_post_rows"),
            moe_post_sconv_rows: load_fn("smalltide_moe_post_sconv_rows"),
            gemv_multi: load_fn("smalltide_gemv_multi"),
            gemv_multi_rows: load_fn("smalltide_gemv_multi_rows"),
            gemv_multi_wmma: load_fn("smalltide_gemv_multi_wmma"),
            gemv_multi_wmma_m32: load_fn("smalltide_gemv_multi_wmma_m32"),
            gemv_multi_wmma_m64: load_fn("smalltide_gemv_multi_wmma_m64"),
            gemv_multi_wmma_bf16: load_fn("smalltide_gemv_multi_wmma_bf16"),
            gemv_multi_wmma_bf16_m32: load_fn("smalltide_gemv_multi_wmma_bf16_m32"),
            gemv_multi_wmma_bf16_m64: load_fn("smalltide_gemv_multi_wmma_bf16_m64"),
            attn_prep_decode: load_fn("smalltide_attn_prep_decode"),
            attn_prep_rows: load_fn("smalltide_attn_prep_rows"),
            fused_mix_decode: load_fn("smalltide_fused_mix_decode"),
            mix_rows: load_fn("smalltide_mix_rows"),
            ctrl_prep_multi: load_fn("smalltide_ctrl_prep_multi"),
            ctrl_apply_norm_multi: load_fn("smalltide_ctrl_apply_norm_multi"),
            dspark_mix_rms: load_fn("smalltide_dspark_mix_rms"),
            dspark_head_norm_rope: load_fn("smalltide_dspark_head_norm_rope"),
            dspark_ctx_store: load_fn("smalltide_dspark_ctx_store"),
            dspark_attn: load_fn("smalltide_dspark_attn"),
            silu_mul: load_fn("smalltide_silu_mul"),
            dspark_z: load_fn("smalltide_dspark_z"),
            dspark_cell: load_fn("smalltide_dspark_cell"),
            dspark_logits_argmax: load_fn("smalltide_dspark_logits_argmax"),
            dspark_argmax_final: load_fn("smalltide_dspark_argmax_final"),
            dspark_argmax_final_margin: load_fn("smalltide_dspark_argmax_final_margin"),
            dspark_quant_fold_fp8: load_fn("smalltide_dspark_quant_fold_fp8"),
            dspark_logits_argmax_fp8: load_fn("smalltide_dspark_logits_argmax_fp8"),
            dspark_rnn_step: load_fn("smalltide_dspark_rnn_step"),
            dspark_ctx_store_fp8: load_fn("smalltide_dspark_ctx_store_fp8"),
            dspark_attn_fp8_split: load_fn("smalltide_dspark_attn_fp8_split"),
            dspark_attn_reduce: load_fn("smalltide_dspark_attn_reduce"),
            dspark_embed_prep: load_fn("smalltide_dspark_embed_prep"),
            add_rmsnorm_rows: load_fn("smalltide_add_rmsnorm_rows"),
            dspark_qk_norm_rope: load_fn("smalltide_dspark_qk_norm_rope"),
            dflash2_attn_fp8_split: load_fn("smalltide_dflash2_attn_fp8_split"),
            dflash2_conv_prepare: load_fn("smalltide_dflash2_conv_prepare"),
            dflash2_conv_finish_add_rmsnorm: load_fn("smalltide_dflash2_conv_finish_add_rmsnorm"),
            topk16_rows_part: load_fn("smalltide_topk16_rows_part"),
            topk16_rows_reduce: load_fn("smalltide_topk16_rows_reduce"),
            vit_gemm_bf16: load_fn("smalltide_vit_gemm_bf16"),
            vit_epilogue: load_fn("smalltide_vit_epilogue"),
            vit_ln: load_fn("smalltide_vit_ln"),
            vit_rope: load_fn("smalltide_vit_rope"),
            vit_attn: load_fn("smalltide_vit_attn"),
        };

        // The streaming GEMV sizes its shared memory to the rows it serves (up to 96 KB; the
        // default limit for dynamic shared memory is 48 KB).
        let mut xstream_ok = false;
        if let (Some(f), Some(set)) = (kernels.gemv_multi_bf16_xstream, rt.cu_func_set_attribute) {
            const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
            xstream_ok = unsafe { set(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 * 1024) } == 0;
        }
        if !xstream_ok {
            kernels.gemv_multi_bf16_xstream = None;
        }
        // The staged GEMM takes all the shared memory a block can have (its tile is sized to it).
        let staged_shared = (summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
        let staged_ok = match (kernels.gemm_bf16_staged, rt.cu_func_set_attribute) {
            (Some(f), Some(set)) if staged_shared >= 64 * 1024 => (unsafe { set(f, 8, staged_shared as i32) }) == 0,
            _ => false,
        };
        if !staged_ok {
            kernels.gemm_bf16_staged = None;
        }
        for k in [&mut kernels.gemv_multi_bf16_xstream_f32, &mut kernels.gemm_f32_rows_few, &mut kernels.gemv_multi_f32_few, &mut kernels.gemv_multi_bf16_hstream, &mut kernels.gemv_multi_bf16_hstream_sk] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) => (unsafe { set(f, 8, 96 * 1024) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        // Staged prefill attention uses 34,816 B static + 33,280 B dynamic shared memory (66.5 KB total),
        // which fits inside the 99+ KB opt-in limit on Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90),
        // and Blackwell (sm_120).
        for k in [&mut kernels.attn_prefill_staged, &mut kernels.attn_prefill_staged_nv] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) => (unsafe { set(f, 8, ATTN_STAGED_DYN_SHARED as i32) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        let total_vram_bytes = summary.total_vram_bytes;
        // Opt-in (`SMALLTIDE_MOE_NATIVE=1`): native sm_120a FP4xFP4 MoE quantizes prefill
        // activations to 4-bit E2M1, whereas the official Inkling-2 reference and ROCm/HIP keep
        // FP16/FP32 activations (default off for reference parity and long-context stability).
        let moe_native_on = kernels.nvfp4_quant_rows.is_some()
            && kernels.moe_w13_nvf4.is_some()
            && kernels.moe_w2_nvf4.is_some()
            && std::env::var("SMALLTIDE_MOE_NATIVE").map_or(false, |v| v.trim() == "1");
        Ok(Self {
            rt,
            device,
            ctx,
            summary,
            module,
            kernels,
            next_id: AtomicU64::new(1),
            launch_epoch: AtomicU64::new(0),
            stat_launches: AtomicU64::new(0),
            stat_launch_total: AtomicU64::new(0),
            stat_launch_ns: AtomicU64::new(0),
            stat_syncs: AtomicU64::new(0),
            stat_sync_ns: AtomicU64::new(0),
            seg_kernels: std::env::var_os("SMALLTIDE_SEGTIME_KERNELS").is_some(),
            has_seg_timer: std::sync::atomic::AtomicBool::new(false),
            has_kernel_timer: std::sync::atomic::AtomicBool::new(false),
            seg_timer: Mutex::new(None),
            kernel_timer: Mutex::new(None),
            dev_bufs: Mutex::new(HashMap::new()),
            pinned_bufs: Mutex::new(HashMap::new()),
            streams: Mutex::new(HashMap::new()),
            events: Mutex::new(HashMap::new()),
            graphs: Mutex::new(HashMap::new()),
            vmm_handles: Mutex::new(HashMap::new()),
            gemm_x16: Mutex::new(None),
            rel16: Mutex::new(HashMap::new()),
            prefetch_on: std::env::var("SMALLTIDE_CUDA_GRAPH").map_or(true, |v| v.trim() != "0") && std::env::var("SMALLTIDE_PREFETCH").map_or(false, |v| v.trim() == "1"),
            prefetch_sink: Mutex::new(None),
            moe_native_on,
            moe_native: Mutex::new(None),
            auto_graph_on: std::env::var("SMALLTIDE_CUDA_GRAPH").map_or(true, |v| v.trim() != "0"),
            auto_graph: Mutex::new(AutoGraph::default()),
            flush_every: std::env::var("SMALLTIDE_CUDA_FLUSH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if cfg!(windows) { 16 } else { 0 }),
            d2h_bounce: Mutex::new(None),
            #[cfg(windows)]
            wddm: {
                let a = crate::wddm::Adapter::open_nvidia(total_vram_bytes);
                if let Some(a) = &a {
                    if let Some(i) = a.local_info() {
                        let _ = a.reserve_local(i.available_for_reservation);
                    }
                }
                a
            },
        })
    }

    #[inline]
    pub fn bind(&self) {
        thread_local! {
            static CUR_CTX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let target = self.ctx as usize;
        if CUR_CTX.with(|c| c.get()) != target {
            unsafe {
                if (self.rt.cu_ctx_set_current)(self.ctx) == 0 {
                    CUR_CTX.with(|c| c.set(target));
                }
            }
        }
    }

    pub fn launch_epoch(&self) -> u64 {
        self.launch_epoch.load(Ordering::Relaxed)
    }

    pub fn resident_vram_info(&self) -> Option<(u64, u64)> {
        #[cfg(windows)]
        if let Some(a) = self.wddm.as_ref() {
            if let Some(i) = a.local_info() {
                let reservation = i.current_reservation.max(i.available_for_reservation);
                if std::env::var("SMALLTIDE_RESIDENT_CAP").ok().as_deref() == Some("reservation") {
                    return Some((i.current_usage, reservation));
                }
                let resident = match a.adapter_resident_bytes() {
                    Some(all) => {
                        let others = all.saturating_sub(i.current_usage);
                        (a.dedicated_bytes as u64).saturating_sub(others).min(i.budget)
                    }
                    None => i.budget.min(a.dedicated_bytes as u64),
                };
                return Some((i.current_usage, resident));
            }
        }
        self.bind();
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { (self.rt.cu_mem_get_info)(&mut free, &mut total) } == 0 {
            Some((total.saturating_sub(free) as u64, total as u64))
        } else {
            None
        }
    }

    pub fn set_touch_on_alloc(&self, _v: bool) {}

    pub fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        (
            self.stat_launches.swap(0, Ordering::Relaxed),
            self.stat_launch_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
            self.stat_syncs.swap(0, Ordering::Relaxed),
            self.stat_sync_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
        )
    }

    pub fn set_segment_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        self.bind();
        let mut g = self.seg_timer.lock().unwrap();
        if on && g.is_none() {
            let mut events = Vec::with_capacity(4096);
            for _ in 0..4096 {
                let mut e: CuEvent = std::ptr::null_mut();
                check_cu(unsafe { (self.rt.cu_event_create)(&mut e, 0) }, "cuEventCreate(seg)")?;
                events.push(e);
            }
            *g = Some(SegTimer { events, marks: Vec::new(), totals: HashMap::new() });
            self.has_seg_timer.store(true, Ordering::Release);
        } else if !on {
            self.has_seg_timer.store(false, Ordering::Release);
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.cu_event_destroy)(e); }
                }
            }
        }
        Ok(())
    }

    fn flush_segments(&self, t: &mut SegTimer) {
        let n = t.marks.len();
        if n >= 2 {
            unsafe { let _ = (self.rt.cu_event_synchronize)(t.events[n - 1]); }
            for i in 0..n - 1 {
                let mut ms = 0.0f32;
                unsafe { let _ = (self.rt.cu_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
                let e = t.totals.entry(t.marks[i]).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ms as f64;
            }
        }
        if n > 0 {
            let last = t.marks[n - 1];
            t.events.swap(0, n - 1);
            t.marks.clear();
            t.marks.push(last);
        }
    }

    pub fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        self.bind();
        let mut g = self.seg_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_segments(t);
        t.marks.clear();
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    pub fn set_kernel_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        self.bind();
        let mut g = self.kernel_timer.lock().unwrap();
        if on && g.is_none() {
            let mut events = Vec::with_capacity(8192);
            for _ in 0..8192 {
                let mut e: CuEvent = std::ptr::null_mut();
                check_cu(unsafe { (self.rt.cu_event_create)(&mut e, 0) }, "cuEventCreate(kt)")?;
                events.push(e);
            }
            *g = Some(KernelTimer { events, cursor: 0, pending: Vec::new(), totals: HashMap::new() });
            self.has_kernel_timer.store(true, Ordering::Release);
        } else if !on {
            self.has_kernel_timer.store(false, Ordering::Release);
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.cu_event_destroy)(e); }
                }
            }
        }
        Ok(())
    }

    fn flush_kernel_timer(&self, t: &mut KernelTimer) {
        if let Some(&(_, last)) = t.pending.last() {
            unsafe { let _ = (self.rt.cu_event_synchronize)(t.events[last + 1]); }
        }
        for (name, i) in t.pending.drain(..) {
            let mut ms = 0.0f32;
            unsafe { let _ = (self.rt.cu_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
            let e = t.totals.entry(name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64;
        }
        t.cursor = 0;
    }

    pub fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        self.bind();
        let mut g = self.kernel_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_kernel_timer(t);
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    pub fn has_compiled_kernels(&self) -> bool {
        self.module.is_some()
    }

    pub fn probe_noop(&self) -> Result<()> {
        let s = self.create_stream(QueueKind::Compute)?;
        let mut null_ptr: CuDevicePtr = 0;
        let mut args = [arg(&mut null_ptr)];
        let r = self
            .launch(self.kernels.noop, (1, 1, 1), 32, &mut args, s, "smalltide_noop")
            .and_then(|_| self.sync_stream(s));
        let _ = self.destroy_stream(s);
        r
    }

    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn dev_ptr(&self, buf: DeviceBuf) -> Result<CuDevicePtr> {
        let g = self.dev_bufs.lock().unwrap();
        let e = g.get(&buf.id).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid DeviceBuf id {}", buf.id),
        })?;
        Ok(e.ptr + buf.offset_bytes as u64)
    }

    fn opt_dev_ptr(&self, buf: Option<DeviceBuf>) -> Result<CuDevicePtr> {
        match buf {
            Some(b) => self.dev_ptr(b),
            None => Ok(0),
        }
    }

    fn pinned_ptr(&self, buf: PinnedBuf) -> Result<(*mut u8, usize)> {
        let g = self.pinned_bufs.lock().unwrap();
        let e = g.get(&buf.id).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid PinnedBuf id {}", buf.id),
        })?;
        Ok((e.ptr, e.size))
    }

    /// The stream's handle for anything but a kernel launch: the launches collected for it are
    /// issued first, so the caller's operation lands after them.
    fn raw_stream(&self, s: Stream) -> Result<CuStream> {
        self.flush_stream_id(s.0)?;
        self.raw_stream_nf(s)
    }

    fn raw_stream_nf(&self, s: Stream) -> Result<CuStream> {
        if s.0 == 0 {
            return Ok(std::ptr::null_mut());
        }
        let g = self.streams.lock().unwrap();
        g.get(&s.0).map(|e| e.0).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid Stream id {}", s.0),
        })
    }

    fn raw_event(&self, ev: Event) -> Result<CuEvent> {
        let g = self.events.lock().unwrap();
        g.get(&ev.0).map(|e| e.0).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid Event id {}", ev.0),
        })
    }

    fn launch(
        &self,
        func: Option<CuFunction>,
        grid: (u32, u32, u32),
        block_x: u32,
        args: &mut [*mut c_void],
        stream: Stream,
        name: &'static str,
    ) -> Result<()> {
        self.launch_shared(func, grid, block_x, 0, args, stream, name)
    }

    /// `launch` with `shared_bytes` of dynamic shared memory per block.
    #[allow(clippy::too_many_arguments)]
    fn launch_shared(
        &self,
        func: Option<CuFunction>,
        grid: (u32, u32, u32),
        block_x: u32,
        shared_bytes: u32,
        args: &mut [*mut c_void],
        stream: Stream,
        name: &'static str,
    ) -> Result<()> {
        let f = func.ok_or_else(|| {
            SmallTideError::Unsupported(format!(
                "CUDA kernel {name} is not compiled (install CUDA Toolkit 12.8+ and rebuild with nvcc for sm_120)"
            ))
        })?;
        // Dev: `SMALLTIDE_SKIP=name,name` drops those kernels (wrong results; the step's time without
        // them is their cost).
        {
            static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
            let skip = SKIP.get_or_init(|| std::env::var("SMALLTIDE_SKIP").map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default());
            if !skip.is_empty() && skip.iter().any(|x| x == name) {
                return Ok(());
            }
        }
        let detached = DETACH_NEXT.with(|d| d.replace(false));
        // Collect the launch for a graph replay unless a timer wants each kernel on its own.
        let timers = self.has_kernel_timer.load(Ordering::Relaxed) || self.has_seg_timer.load(Ordering::Relaxed);
        let deferred = ARG_SIZES.with(|sz| {
            let mut sz = sz.borrow_mut();
            let mut sizes = [0u32; 32];
            let mut ok = self.auto_graph_on && !timers && stream.0 != 0 && args.len() <= sizes.len();
            if ok {
                for (i, &p) in args.iter().enumerate() {
                    match sz.iter().rev().find(|(a, _)| *a == p as usize) {
                        Some(&(_, n)) => sizes[i] = n,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if sz.len() > 512 {
                sz.drain(..256);
            }
            if ok {
                let mut g = self.auto_graph.lock().unwrap();
                let run = g.pending.entry(stream.0).or_default();
                if run.items.is_empty() {
                    run.hash = 0xcbf2_9ce4_8422_2325;
                }
                let mut h = run.hash;
                let mut mix = |v: u64| {
                    h ^= v;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                };
                // The shape of a run: which kernels, with arguments of which sizes. Grids, block
                // sizes and shared memory are parameters of a node like its arguments, so a
                // verify step of another width (or other per-stream widths) replays the same graph.
                mix(f as usize as u64);
                mix(args.len() as u64);
                let arg0 = run.arg_meta.len() as u32;
                for (i, &p) in args.iter().enumerate() {
                    let bytes = sizes[i] as usize;
                    let off = run.blob.len().next_multiple_of(2); // 16-byte aligned
                    run.blob.resize(off + bytes.div_ceil(8).max(1), 0);
                    unsafe { std::ptr::copy_nonoverlapping(p as *const u8, run.blob.as_mut_ptr().add(off) as *mut u8, bytes) };
                    run.arg_meta.push((off as u32, bytes as u32));
                    mix(bytes as u64);
                }
                run.hash = h;
                run.items.push(DeferredLaunch { func: f, grid, block: block_x, shared: shared_bytes, name, arg0, n_args: args.len() as u32, detached });
                // Dev: `SMALLTIDE_DUP=name,name` launches those kernels twice (for kernels whose
                // outputs do not feed their own inputs the results are the same and the step's
                // extra time is the kernel's cost).
                static DUP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
                let dup = DUP.get_or_init(|| std::env::var("SMALLTIDE_DUP").map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default());
                if !dup.is_empty() && dup.iter().any(|x| x == name) {
                    run.hash = run.hash.wrapping_mul(31).wrapping_add(7);
                    run.items.push(DeferredLaunch { func: f, grid, block: block_x, shared: shared_bytes, name, arg0, n_args: args.len() as u32, detached });
                }
            }
            ok
        });
        if !deferred && self.auto_graph_on && !timers && std::env::var_os("SMALLTIDE_CUDA_GRAPH_DEBUG").is_some() {
            static SEEN: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);
            let mut g = SEEN.lock().unwrap();
            let m = g.get_or_insert_with(HashMap::new);
            let c = m.entry(name).or_insert(0);
            *c += 1;
            if *c == 1 || *c == 1000 {
                eprintln!("[graph-debug] eager launch #{c} of {name} ({} args)", args.len());
            }
        }
        if detached && !deferred {
            return Ok(());
        }
        if deferred {
            self.launch_epoch.fetch_add(1, Ordering::Relaxed);
            self.stat_launches.fetch_add(1, Ordering::Relaxed);
            self.stat_launch_total.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.bind();
        let s = self.raw_stream(stream)?;
        if self.seg_kernels && self.has_seg_timer.load(Ordering::Relaxed) {
            let mut g = self.seg_timer.lock().unwrap();
            if let Some(t) = g.as_mut() {
                if t.marks.len() + 1 >= t.events.len() {
                    self.flush_segments(t);
                }
                let i = t.marks.len();
                unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
                t.marks.push(name);
            }
        }
        let t0 = std::time::Instant::now();
        let kt_on = self.has_kernel_timer.load(Ordering::Relaxed);
        let mut timer_guard = kt_on.then(|| self.kernel_timer.lock().unwrap());
        let slot = timer_guard.as_mut().and_then(|g| g.as_mut()).map(|t| {
            if t.cursor + 2 > t.events.len() {
                self.flush_kernel_timer(t);
            }
            let i = t.cursor;
            t.cursor += 2;
            unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
            i
        });
        self.launch_epoch.fetch_add(1, Ordering::Relaxed);
        let res = check_cu(
            unsafe {
                (self.rt.cu_launch_kernel)(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block_x,
                    1,
                    1,
                    shared_bytes,
                    s,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            name,
        );
        if let (Some(g), Some(i)) = (timer_guard.as_mut(), slot) {
            if let Some(t) = g.as_mut() {
                unsafe { let _ = (self.rt.cu_event_record)(t.events[i + 1], s); }
                t.pending.push((name, i));
            }
        }
        drop(timer_guard);
        let n = self.stat_launch_total.fetch_add(1, Ordering::Relaxed) + 1;
        if self.flush_every != 0 && n % self.flush_every == 0 {
            if let Some(q) = self.rt.cu_stream_query {
                unsafe { let _ = q(s); }
            }
        }
        self.stat_launch_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_launches.fetch_add(1, Ordering::Relaxed);
        res
    }

    fn vmm_prop(&self) -> CuMemAllocationProp {
        CuMemAllocationProp {
            alloc_type: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            requested_handle_types: 0,
            location: CuMemLocation { loc_type: 1, id: self.device },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags::default(),
        }
    }

    fn ctrl_args(&self, hidden: usize, eps: f32) -> CtrlMultiC {
        let z = [0u64; 4];
        CtrlMultiC {
            out: z,
            cur: z,
            msg: z,
            gain: z,
            forget: z,
            norm_w: z,
            norm_out: z,
            hidden: hidden as u32,
            eps,
        }
    }

    fn attn_prep_args(&self, pp: AttnPrepParams) -> Result<AttnPrepArgsC> {
        Ok(AttnPrepArgsC {
            q: self.dev_ptr(pp.q)?,
            r: self.dev_ptr(pp.r)?,
            k_raw: self.dev_ptr(pp.k_raw)?,
            v_raw: self.dev_ptr(pp.v_raw)?,
            k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
            v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
            sconv_k: self.dev_ptr(pp.sconv_k)?,
            sconv_v: self.dev_ptr(pp.sconv_v)?,
            k_w: self.dev_ptr(pp.k_w)?,
            v_w: self.dev_ptr(pp.v_w)?,
            q_scale: self.dev_ptr(pp.q_scale)?,
            r_scale: self.dev_ptr(pp.r_scale)?,
            rel_proj: self.dev_ptr(pp.rel_proj)?,
            rel_table: self.dev_ptr(pp.rel_table)?,
            k_cache: self.dev_ptr(pp.k_cache)?,
            k_scales: self.dev_ptr(pp.k_scales)?,
            v_cache: self.dev_ptr(pp.v_cache)?,
            v_scales: self.dev_ptr(pp.v_scales)?,
            n_q: pp.n_q_heads as u32,
            n_kv: pp.n_kv_heads as u32,
            max_seq: pp.max_seq as u32,
            slot: pp.slot as u32,
            rel_extent: pp.rel_extent as u32,
            qk_thr: pp.qk_threshold,
            rel_thr: pp.rel_threshold,
            tau: pp.tau,
            eps: pp.eps,
            page_table: self.opt_dev_ptr(pp.page_table)?,
            v_q4: pp.v_q4 as u32,
        })
    }

    fn gemv_multi_impl(&self, segs: &[GemvSegment], rows: Option<u32>, stream: Stream) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SegC {
            w: CuDevicePtr,
            scale: CuDevicePtr,
            x: CuDevicePtr,
            y: CuDevicePtr,
            n_rows: u32,
            k_cols: u32,
            is_f32: u32,
            row_start: u32,
        }
        #[repr(C)]
        struct ArgsC {
            seg: [SegC; 8],
            n_seg: u32,
            total_rows: u32,
        }
        let empty = SegC {
            w: 0,
            scale: 0,
            x: 0,
            y: 0,
            n_rows: 0,
            k_cols: 0,
            is_f32: 0,
            row_start: u32::MAX,
        };
        for chunk in segs.chunks(8) {
            let mut a = ArgsC { seg: [empty; 8], n_seg: chunk.len() as u32, total_rows: 0 };
            for (i, sg) in chunk.iter().enumerate() {
                if sg.k_cols % 16 != 0 {
                    return Err(SmallTideError::Backend {
                        backend: "cuda",
                        message: format!("gemv_multi: k_cols {} not a multiple of 16", sg.k_cols),
                    });
                }
                a.seg[i] = SegC {
                    w: self.dev_ptr(sg.w)?,
                    scale: self.opt_dev_ptr(sg.row_scales)?,
                    x: self.dev_ptr(sg.x)?,
                    y: self.dev_ptr(sg.y)?,
                    n_rows: sg.n_rows as u32,
                    k_cols: sg.k_cols as u32,
                    is_f32: if sg.is_bf16 { 2 } else { sg.row_scales.is_none() as u32 },
                    row_start: a.total_rows,
                };
                a.total_rows += sg.n_rows as u32;
            }
            match rows {
                None => {
                    let mut args = [arg(&mut a)];
                    self.launch(
                        self.kernels.gemv_multi,
                        (a.total_rows.div_ceil(4), 1, 1),
                        128,
                        &mut args,
                        stream,
                        "gemv_multi",
                    )?;
                }
                Some(r) => {
                    let mut rr = r;
                    let mut args = [arg(&mut a), arg(&mut rr)];
                    let no_wmma = std::env::var_os("SMALLTIDE_NO_WMMA_MULTI").is_some();
                    let can_wmma_fp8 = r >= 4
                        && !no_wmma
                        && chunk.iter().all(|sg| {
                            !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0
                        });
                    let can_wmma_bf16 = r >= 4
                        && !no_wmma
                        && chunk
                            .iter()
                            .all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0);
                    // BF16 weights, at most 8 rows: whole weight rows streamed with contiguous
                    // warp loads (kernels/stream_ops.cuh, GS_WARPS * GS_RPW = 16 output rows per block).
                    let can_stream = r <= 8
                        && self.kernels.gemv_multi_bf16_stream.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 8 == 0)
                        && std::env::var("SMALLTIDE_GEMV_STREAM").map_or(true, |v| v.trim() != "0");
                    // The tensor-core form of it (8 output rows per warp, up to 16 rows).
                    let stream_on = std::env::var("SMALLTIDE_GEMV_STREAM").map_or(true, |v| v.trim() != "0" && v.trim() != "scalar");
                    let can_mstream = r <= 16
                        && stream_on
                        && self.kernels.gemv_multi_bf16_mstream.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0)
                        && chunk[..chunk.len() - 1].iter().all(|sg| sg.n_rows % 8 == 0);
                    // Up to 8 rows: activations staged in shared memory. Warps per block (8 output
                    // rows each) are chosen so the grid has about two blocks per SM: an SM streams
                    // weights at a limited rate, so every one of them should have a block.
                    let max_k = chunk.iter().map(|sg| sg.k_cols).max().unwrap_or(0);
                    let can_xstream = r <= 8
                        && stream_on
                        && self.kernels.gemv_multi_bf16_xstream.is_some()
                        && std::env::var_os("SMALLTIDE_GEMV_NO_XSTREAM").is_none()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0)
                        && (r as usize) * max_k * 2 <= 96 * 1024;
                    // f32 segments, at most 8 rows: activations in shared memory, 4 output rows per block.
                    let can_f32_few = r <= 8
                        && stream_on
                        && self.kernels.gemv_multi_f32_few.is_some()
                        && chunk.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0)
                        && (r as usize) * max_k * 4 <= 96 * 1024;
                    // 9..64 rows over BF16 weights: weights streamed per warp, the rows' activations
                    // (rounded to BF16 into a scratch here, once per distinct input) staged span by
                    // span (kernels/stream_ops.cuh, hstream).
                    let can_hstream = r > 8
                        && r <= 64
                        && stream_on
                        && self.kernels.gemv_multi_bf16_hstream.is_some()
                        && self.kernels.f32_to_bf16.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0);
                    if can_hstream {
                        let mut distinct: Vec<(u64, usize, usize)> = Vec::new(); // (x id + offset, k_cols, scratch offset)
                        let mut need = 0usize;
                        for sg in chunk {
                            let key = self.dev_ptr(sg.x)?;
                            if !distinct.iter().any(|d| d.0 == key && d.1 == sg.k_cols) {
                                distinct.push((key, sg.k_cols, need));
                                need += (r as usize * sg.k_cols * 2).next_multiple_of(256);
                            }
                        }
                        let target = 2 * self.summary.sm_count.max(1) as u32;
                        let mut warps = 8u32;
                        while warps > 1 && a.total_rows.div_ceil(8 * warps) < target {
                            warps /= 2;
                        }
                        let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(8 * warps)).sum();
                        let min_k = chunk.iter().map(|sg| sg.k_cols).min().unwrap_or(0);
                        let hsk_on = self.kernels.gemv_multi_bf16_hstream_sk.is_some()
                            && self.kernels.splitk_reduce_f32.is_some()
                            && std::env::var("SMALLTIDE_HSTREAM_SPLITK").map_or(true, |v| v.trim() != "0");
                        let hsk: u32 = std::env::var("SMALLTIDE_HSTREAM_SK")
                            .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8);
                        let use_hsk = hsk_on && warps == 1 && blocks <= 64 && a.total_rows <= 512 && min_k >= 2048;
                        let sk = hsk.clamp(2, 16);
                        let partials_off = need.next_multiple_of(256);
                        let total_need = if use_hsk {
                            partials_off + (sk as usize) * (r as usize) * (a.total_rows as usize) * 4
                        } else {
                            need
                        };
                        let xb = {
                            let mut g = self.gemm_x16.lock().unwrap();
                            if g.map_or(true, |buf| buf.size_bytes < total_need) {
                                if let Some(old) = g.take() {
                                    self.sync_stream(stream)?;
                                    self.free_device(old)?;
                                }
                                *g = Some(self.alloc_device(total_need.max(1 << 20))?);
                            }
                            g.unwrap()
                        };
                        let xb_base = self.dev_ptr(xb)?;
                        self.f32_to_bf16_inputs(&distinct, xb_base, r, stream)?;
                        let mut ah = ArgsC { seg: a.seg, n_seg: a.n_seg, total_rows: a.total_rows };
                        for (i, sg) in chunk.iter().enumerate() {
                            let key = self.dev_ptr(sg.x)?;
                            let d = distinct.iter().find(|d| d.0 == key && d.1 == sg.k_cols).unwrap();
                            ah.seg[i].x = xb_base + d.2 as u64;
                        }
                        if use_hsk {
                            let mut p_ptr = xb_base + partials_off as u64;
                            let mut sk_arg = sk;
                            let mut hargs = [arg(&mut ah), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                            self.launch_shared(self.kernels.gemv_multi_bf16_hstream_sk, (blocks, sk, 1), warps * 32, 2 * r * 512, &mut hargs, stream, "gemv_multi_bf16_hstream_sk")?;
                            let red_blocks = (r * a.total_rows).div_ceil(64);
                            let mut rargs = [arg(&mut ah), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                            self.launch(self.kernels.splitk_reduce_f32, (red_blocks, 1, 1), 64, &mut rargs, stream, "splitk_reduce_f32")?;
                        } else {
                            let mut hargs = [arg(&mut ah), arg(&mut rr)];
                            self.launch_shared(self.kernels.gemv_multi_bf16_hstream, (blocks, 1, 1), warps * 32, 2 * r * 512, &mut hargs, stream, "gemv_multi_bf16_hstream")?;
                        }
                    } else if can_f32_few {
                        let warps = 2u32;
                        let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(warps)).sum();
                        self.launch_shared(self.kernels.gemv_multi_f32_few, (blocks, 1, 1), warps * 32, r * max_k as u32 * 4, &mut args, stream, "gemv_multi_f32_few")?;
                    } else if can_xstream {
                        let target = 2 * self.summary.sm_count.max(1) as u32;
                        let mut warps = 16u32;
                        while warps > 1 && a.total_rows.div_ceil(8 * warps) < target {
                            warps /= 2;
                        }
                        let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(8 * warps)).sum();
                        let shared = (r * max_k as u32 * 2).next_multiple_of(16);
                        let use_f32_direct = self.kernels.gemv_multi_bf16_xstream_f32.is_some()
                            && match std::env::var("SMALLTIDE_XSTREAM_F32").ok().as_deref().map(str::trim) {
                                Some("1") => true,
                                Some("0") => false,
                                // For tiny-K projections (e.g. loop-controller gain/forget, k=64),
                                // activations are <= 4 KB and rounding inline saves a full launch.
                                _ => max_k <= 256,
                            };
                        if use_f32_direct {
                            self.launch_shared(self.kernels.gemv_multi_bf16_xstream_f32, (blocks, 1, 1), warps * 32, shared, &mut args, stream, "gemv_multi_bf16_xstream_f32")?;
                        } else {
                            // The rows' activations, rounded to BF16 once per distinct input (the
                            // kernel copies them into each block's shared memory).
                            let mut distinct: Vec<(u64, usize, usize)> = Vec::new(); // (x address, k_cols, scratch offset)
                            let mut need = 0usize;
                            for sg in chunk {
                                let key = self.dev_ptr(sg.x)?;
                                if !distinct.iter().any(|d| d.0 == key && d.1 == sg.k_cols) {
                                    distinct.push((key, sg.k_cols, need));
                                    need += (r as usize * sg.k_cols * 2).next_multiple_of(256);
                                }
                            }
                            let min_k = chunk.iter().map(|sg| sg.k_cols).min().unwrap_or(0);
                            let sk_on = self.kernels.gemv_multi_bf16_xstream_sk.is_some()
                                && self.kernels.splitk_reduce_f32.is_some()
                                && std::env::var("SMALLTIDE_XSTREAM_SPLITK").map_or(true, |v| v.trim() != "0");
                            let oproj_sk: u32 = std::env::var("SMALLTIDE_OPROJ_SK")
                                .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1);
                            let tiny_sk: u32 = std::env::var("SMALLTIDE_XSTREAM_SK")
                                .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8);
                            let sk = if sk_on && warps == 1 && blocks <= 64 && a.total_rows <= 512 && min_k >= 2048 {
                                tiny_sk.clamp(2, 16)
                            } else if sk_on && oproj_sk >= 2 && warps == 1 && blocks <= 320 && a.total_rows <= 2560 && min_k >= 2048 {
                                oproj_sk.clamp(2, 4)
                            } else {
                                1u32
                            };
                            let use_splitk = sk >= 2;
                            let partials_off = need.next_multiple_of(256);
                            let total_need = if use_splitk {
                                partials_off + (sk as usize) * (r as usize) * (a.total_rows as usize) * 4
                            } else {
                                need
                            };
                            let xb = {
                                let mut g = self.gemm_x16.lock().unwrap();
                                if g.map_or(true, |buf| buf.size_bytes < total_need) {
                                    if let Some(old) = g.take() {
                                        self.sync_stream(stream)?;
                                        self.free_device(old)?;
                                    }
                                    *g = Some(self.alloc_device(total_need.max(1 << 20))?);
                                }
                                g.unwrap()
                            };
                            let xb_base = self.dev_ptr(xb)?;
                            self.f32_to_bf16_inputs(&distinct, xb_base, r, stream)?;
                            let mut ax = ArgsC { seg: a.seg, n_seg: a.n_seg, total_rows: a.total_rows };
                            for (i, sg) in chunk.iter().enumerate() {
                                let key = self.dev_ptr(sg.x)?;
                                let d = distinct.iter().find(|d| d.0 == key && d.1 == sg.k_cols).unwrap();
                                ax.seg[i].x = xb_base + d.2 as u64;
                            }
                            if use_splitk {
                                let mut p_ptr = xb_base + partials_off as u64;
                                let mut sk_arg = sk;
                                let max_sp_per = ((max_k as u32) / 32).div_ceil(sk);
                                let sk_shared = (r * max_sp_per * 64).next_multiple_of(16);
                                let mut skargs = [arg(&mut ax), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                                self.launch_shared(self.kernels.gemv_multi_bf16_xstream_sk, (blocks, sk, 1), warps * 32, sk_shared, &mut skargs, stream, "gemv_multi_bf16_xstream_sk")?;
                                let red_blocks = (r * a.total_rows).div_ceil(64);
                                let mut rargs = [arg(&mut ax), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                                self.launch(self.kernels.splitk_reduce_f32, (red_blocks, 1, 1), 64, &mut rargs, stream, "splitk_reduce_f32")?;
                            } else {
                                let mut xargs = [arg(&mut ax), arg(&mut rr)];
                                self.launch_shared(self.kernels.gemv_multi_bf16_xstream, (blocks, 1, 1), warps * 32, shared, &mut xargs, stream, "gemv_multi_bf16_xstream")?;
                            }
                        }
                    } else if can_mstream {
                        self.launch(self.kernels.gemv_multi_bf16_mstream, (a.total_rows.div_ceil(32), 1, 1), 128, &mut args, stream, "gemv_multi_bf16_mstream")?;
                    } else if can_stream {
                        self.launch(self.kernels.gemv_multi_bf16_stream, (a.total_rows.div_ceil(16), 1, 1), 128, &mut args, stream, "gemv_multi_bf16_stream")?;
                    } else if can_wmma_fp8 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_m32
                        } else {
                            self.kernels.gemv_multi_wmma_m64
                        };
                        if r <= 16 {
                            let n_tiles = a.total_rows.div_ceil(16);
                            let all_k64 = chunk.iter().all(|sg| sg.k_cols % 64 == 0);
                            let min_k = chunk.iter().map(|sg| sg.k_cols as u32).min().unwrap_or(0);
                            let kw = if r <= 8 && all_k64 {
                                let want = if n_tiles <= 256 { 8u32 } else if n_tiles <= 1024 { 4u32 } else { 1u32 };
                                want.min((min_k / 64).max(1))
                            } else {
                                1u32
                            };
                            self.launch(kfn, (n_tiles, 1, 1), kw * 32, &mut args, stream, "gemv_multi_wmma")?;
                        } else {
                            self.launch(kfn, (a.total_rows.div_ceil(32), 1, 1), 64, &mut args, stream, "gemv_multi_wmma")?;
                        }
                    } else if can_wmma_bf16 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma_bf16
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_bf16_m32
                        } else {
                            self.kernels.gemv_multi_wmma_bf16_m64
                        };
                        let (cols_per_blk, bx) = if r <= 16 { (16u32, 32u32) } else { (32u32, 64u32) };
                        self.launch(kfn, (a.total_rows.div_ceil(cols_per_blk), 1, 1), bx, &mut args, stream, "gemv_multi_wmma_bf16")?;
                    } else {
                        self.launch(
                            self.kernels.gemv_multi_rows,
                            (a.total_rows.div_ceil(4), 1, 1),
                            128,
                            &mut args,
                            stream,
                            "gemv_multi_rows",
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl CudaBackend {
    /// Rounds the distinct inputs of a projection launch (`(address, k_cols, scratch offset)`, `r`
    /// rows each) to BF16 into the scratch at `xb_base`, in one launch when the cubin has the
    /// multi-buffer kernel.
    fn f32_to_bf16_inputs(&self, distinct: &[(u64, usize, usize)], xb_base: CuDevicePtr, r: u32, stream: Stream) -> Result<()> {
        if self.kernels.f32_to_bf16_multi.is_some() && distinct.len() <= 8 {
            #[repr(C)]
            struct F2bArgs {
                src: [CuDevicePtr; 8],
                dst: [CuDevicePtr; 8],
                n: [u32; 8],
                cnt: u32,
            }
            let mut a = F2bArgs { src: [0; 8], dst: [0; 8], n: [0; 8], cnt: distinct.len() as u32 };
            let mut blocks = 0u32;
            for (i, d) in distinct.iter().enumerate() {
                a.src[i] = d.0;
                a.dst[i] = xb_base + d.2 as u64;
                a.n[i] = r * d.1 as u32;
                blocks += a.n[i].div_ceil(1024);
            }
            let mut args = [arg(&mut a)];
            return self.launch(self.kernels.f32_to_bf16_multi, (blocks, 1, 1), 256, &mut args, stream, "f32_to_bf16_multi");
        }
        for d in distinct {
            let (mut xo, mut xi, mut nn) = (xb_base + d.2 as u64, d.0, r * d.1 as u32);
            let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
            self.launch(self.kernels.f32_to_bf16, (nn.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_bf16")?;
        }
        Ok(())
    }

    /// Staged prefill attention (kernels/attn_staged_ops.cuh) is in the cubin and not switched off
    /// with `SMALLTIDE_ATTN_STAGED=0`.
    fn attn_staged_on(&self) -> bool {
        self.kernels.attn_prefill_staged.is_some()
            && self.kernels.attn_prefill_staged_nv.is_some()
            && self.kernels.kv_tiles_frag.is_some()
            && self.kernels.f32_to_f16.is_some()
            && std::env::var("SMALLTIDE_ATTN_STAGED").map_or(true, |v| v.trim() != "0")
    }

    /// The f16 copy of a layer's `rel_proj` (`rel_extent` x 16), converted on first use.
    fn rel16_table(&self, rel_proj: DeviceBuf, rel_extent: usize, stream: Stream) -> Result<CuDevicePtr> {
        let key = self.dev_ptr(rel_proj)?;
        let mut map = self.rel16.lock().unwrap();
        if let Some(buf) = map.get(&key) {
            return self.dev_ptr(*buf);
        }
        let n = rel_extent * 16;
        let buf = self.alloc_device(n * 2)?;
        let (mut o, mut x, mut nn) = (self.dev_ptr(buf)?, key, n as u32);
        let mut args = [arg(&mut o), arg(&mut x), arg(&mut nn)];
        self.launch(self.kernels.f32_to_f16, (nn.div_ceil(1024), 1, 1), 256, &mut args, stream, "f32_to_f16")?;
        map.insert(key, buf);
        Ok(o)
    }

    /// Expert-grouped MoE of an NVFP4 layer on the block-scaled FP4 tensor cores: the rows' inputs
    /// and the pairs' mid activations are quantized to NVFP4 (the checkpoint's
    /// `required_activation_quantization`), and both projections multiply packed FP4 by packed FP4.
    /// Work items hold up to `NVF4_ITEM_PAIRS` pairs (`moe_grouped_item_pairs`).
    #[allow(clippy::too_many_arguments)]
    /// The quantized-activation scratch for `rows` rows (grown when a larger chunk comes).
    fn native_moe_scratch(&self, rows: usize, h: usize, i: usize, stream: Stream) -> Result<NativeMoeScratch> {
        let mut g = self.moe_native.lock().unwrap();
        if g.map_or(true, |sc| sc.rows < rows || sc.hidden != h || sc.inter != i) {
            if let Some(old) = g.take() {
                self.sync_stream(stream)?;
                for b in [old.xq, old.xs, old.xo, old.mq, old.ms, old.mo] {
                    self.free_device(b)?;
                }
            }
            let rows = rows.max(64); // decode / verify rows and small chunks share one allocation
            let pairs = rows * 8;
            *g = Some(NativeMoeScratch {
                rows,
                hidden: h,
                inter: i,
                xq: self.alloc_device(rows * h / 2)?,
                xs: self.alloc_device(rows * h / 16)?,
                xo: self.alloc_device(rows * 4)?,
                mq: self.alloc_device(pairs * i / 2)?,
                ms: self.alloc_device(pairs * i / 16)?,
                mo: self.alloc_device(pairs * 4)?,
            });
        }
        Ok(g.unwrap())
    }

    fn moe_grouped_nvf4(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, stream: Stream) -> Result<()> {
        let (h, i, rows) = (gp.hidden_size, gp.intermediate_size, gp.rows);
        if h % NVF4_BLOCK_OUTS != 0 || (2 * i) % NVF4_BLOCK_OUTS != 0 || h % 128 != 0 || i % 128 != 0 || h > 4096 {
            return Err(SmallTideError::Unsupported(format!(
                "native NVFP4 MoE needs hidden / intermediate sizes in whole pairs of 64-input steps and 128-output blocks (got {h} / {i}); set SMALLTIDE_MOE_NATIVE=0"
            )));
        }
        let sc = self.native_moe_scratch(rows, h, i, stream)?;
        let work = desc.slice(0, gp.n_work * 16);
        let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
        let (mut xq, mut xs, mut xo, mut mq, mut ms, mut mo) = (
            self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
        );
        let (mut pm, mut pt, mut px, mut pr, mut pp, mut pw, mut ppr) = (
            self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(route)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?,
        );
        let (mut st, mut hh, mut ii, mut gc, mut uc) = (gp.expert_stride_bytes as u64, h as u32, i as u32, 4.0f32, 25.0f32);
        let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
        // 1. rows' inputs -> NVFP4
        let mut args = [arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut px), arg(&mut hh), arg(&mut hh)];
        self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(h), &mut args, stream, "nvfp4_quant_rows")?;
        // 2. gate / up projection + SiTU -> mid [pairs][I]
        let mut args = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut pp), arg(&mut pw), arg(&mut ppr), arg(&mut st), arg(&mut hh), arg(&mut ii), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_nvf4, (gp.n_work as u32, (2 * i / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut args, stream, "moe_w13_nvf4")?;
        // 3. mid -> NVFP4
        let mut args = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut ii), arg(&mut ii)];
        self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(i), &mut args, stream, "nvfp4_quant_rows")?;
        // 4. down projection times the routing weight -> tmp [pairs][H]
        let mut args = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut pw), arg(&mut ppr), arg(&mut pr), arg(&mut st), arg(&mut hh), arg(&mut ii)];
        self.launch(self.kernels.moe_w2_nvf4, (gp.n_work as u32, (h / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut args, stream, "moe_w2_nvf4")
    }
}

impl CudaBackend {
    /// Issues the launches collected for `stream_id` (see "Auto graphs").
    fn flush_stream_id(&self, stream_id: u64) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let mut guard = self.auto_graph.lock().unwrap();
        let ag = &mut *guard;
        let Some(run) = ag.pending.get_mut(&stream_id) else { return Ok(()) };
        if run.items.is_empty() {
            return Ok(());
        }
        let mut run = std::mem::take(run);
        let res = self.issue_run(ag, &run, stream_id);
        run.clear();
        ag.pending.insert(stream_id, run); // keep the buffers
        res
    }

    fn flush_all_streams(&self) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let ids: Vec<u64> = {
            let g = self.auto_graph.lock().unwrap();
            g.pending.iter().filter(|(_, r)| !r.items.is_empty()).map(|(k, _)| *k).collect()
        };
        for id in ids {
            self.flush_stream_id(id)?;
        }
        Ok(())
    }

    fn issue_run(&self, ag: &mut AutoGraph, run: &PendingRun, stream_id: u64) -> Result<()> {
        self.bind();
        let s = self.raw_stream_nf(Stream(stream_id))?;
        ag.tick += 1;
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(32);
        let fill = |ptrs: &mut Vec<*mut c_void>, it: &DeferredLaunch, blob: &[u64], meta: &[(u32, u32)]| {
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = meta[it.arg0 as usize + k];
                ptrs.push(unsafe { blob.as_ptr().add(off as usize) } as *mut c_void);
            }
        };
        let graphs_ok = run.items.len() >= AUTO_GRAPH_MIN_RUN
            && self.rt.cu_graph_create.is_some()
            && self.rt.cu_graph_add_kernel_node.is_some()
            && self.rt.cu_graph_exec_kernel_node_set_params.is_some()
            && self.rt.cu_graph_instantiate.is_some()
            && self.rt.cu_graph_launch.is_some();
        if graphs_ok {
            let launch = self.rt.cu_graph_launch.unwrap();
            // Replay: same kernels, grids and argument sizes; update the arguments that changed.
            if let Some(e) = ag.cache.get_mut(&run.hash).filter(|e| e.nodes.len() == run.items.len() && e.arg_meta == run.arg_meta) {
                let set = self.rt.cu_graph_exec_kernel_node_set_params.unwrap();
                let mut updates = 0u64;
                for (i, it) in run.items.iter().enumerate() {
                    let (a0, n) = (it.arg0 as usize, it.n_args as usize);
                    let (w0, w1) = if n == 0 {
                        (0usize, 0usize)
                    } else {
                        let (last_off, last_sz) = run.arg_meta[a0 + n - 1];
                        (run.arg_meta[a0].0 as usize, last_off as usize + (last_sz as usize).div_ceil(8))
                    };
                    let dims = [it.grid.0, it.grid.1, it.grid.2, it.block, it.shared];
                    if run.blob[w0..w1] != e.blob[w0..w1] || e.dims[i] != dims {
                        e.dims[i] = dims;
                        fill(&mut ptrs, it, &run.blob, &run.arg_meta);
                        let p = CuKernelNodeParams {
                            func: it.func, grid_x: it.grid.0, grid_y: it.grid.1, grid_z: it.grid.2,
                            block_x: it.block, block_y: 1, block_z: 1, shared_mem_bytes: it.shared,
                            kernel_params: ptrs.as_mut_ptr(), extra: std::ptr::null_mut(), kern: std::ptr::null_mut(), ctx: std::ptr::null_mut(),
                        };
                        check_cu(unsafe { set(e.exec, e.nodes[i], &p) }, it.name)?;
                        e.blob[w0..w1].copy_from_slice(&run.blob[w0..w1]);
                        updates += 1;
                    }
                }
                e.last_used = ag.tick;
                ag.stat_graph_runs += 1;
                ag.stat_graph_nodes += run.items.len() as u64;
                ag.stat_updates += updates;
                check_cu(unsafe { launch(e.exec, s) }, "cuGraphLaunch")?;
                if !e.events.is_empty() {
                    // Dev timing: wait for the replay and read each kernel's time between its events.
                    check_cu(unsafe { (self.rt.cu_stream_synchronize)(s) }, "cuStreamSynchronize")?;
                    let events = e.events.clone();
                    for (i, it) in run.items.iter().enumerate() {
                        let mut ms = 0f32;
                        if unsafe { (self.rt.cu_event_elapsed_time)(&mut ms, events[i], events[i + 1]) } == 0 {
                            let t = ag.ktimes.entry(it.name).or_insert((0, 0.0));
                            t.0 += 1;
                            t.1 += ms as f64;
                        }
                    }
                }
                return Ok(());
            }
            // Second sighting of a shape: build its graph.
            let seen = ag.seen.entry(run.hash).or_insert(0);
            if *seen != u32::MAX {
                *seen += 1;
                if *seen >= 2 {
                    match self.build_graph(run, &mut ptrs) {
                        Some(mut e) => {
                            if ag.cache.len() >= AUTO_GRAPH_CACHE {
                                if let Some((&old, _)) = ag.cache.iter().min_by_key(|(_, e)| e.last_used) {
                                    if let Some(o) = ag.cache.remove(&old) {
                                        unsafe {
                                            if let Some(d) = self.rt.cu_graph_exec_destroy { let _ = d(o.exec); }
                                            if let Some(d) = self.rt.cu_graph_destroy { let _ = d(o.graph); }
                                        }
                                    }
                                }
                            }
                            e.last_used = ag.tick;
                            let exec = e.exec;
                            ag.cache.insert(run.hash, e);
                            ag.seen.remove(&run.hash);
                            ag.stat_builds += 1;
                            ag.stat_graph_runs += 1;
                            ag.stat_graph_nodes += run.items.len() as u64;
                            return check_cu(unsafe { launch(exec, s) }, "cuGraphLaunch");
                        }
                        None => {
                            ag.seen.insert(run.hash, u32::MAX);
                        }
                    }
                }
            }
        }
        ag.stat_eager += run.items.len() as u64;
        for it in &run.items {
            if it.detached {
                continue;
            }
            fill(&mut ptrs, it, &run.blob, &run.arg_meta);
            check_cu(
                unsafe { (self.rt.cu_launch_kernel)(it.func, it.grid.0, it.grid.1, it.grid.2, it.block, 1, 1, it.shared, s, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
                it.name,
            )?;
        }
        Ok(())
    }

    /// A linear graph of the run's kernels (each node depends on the one before it).
    fn build_graph(&self, run: &PendingRun, ptrs: &mut Vec<*mut c_void>) -> Option<AutoGraphEntry> {
        let (create, add, inst) = (self.rt.cu_graph_create?, self.rt.cu_graph_add_kernel_node?, self.rt.cu_graph_instantiate?);
        let mut graph: CuGraph = std::ptr::null_mut();
        if unsafe { create(&mut graph, 0) } != 0 {
            return None;
        }
        let destroy = |g: CuGraph| unsafe {
            if let Some(d) = self.rt.cu_graph_destroy { let _ = d(g); }
        };
        let mut nodes: Vec<CuGraphNode> = Vec::with_capacity(run.items.len());
        // Dev: `SMALLTIDE_GRAPH_KTIMING=1` puts an event record node between the kernels, so a
        // replay yields each kernel's time on the device as it runs in the real sequence
        // (timing with a sync per launch measures the host's launch gap for small kernels).
        let timing = std::env::var_os("SMALLTIDE_GRAPH_KTIMING").is_some() && self.rt.cu_graph_add_event_record_node.is_some();
        let mut events: Vec<CuEvent> = Vec::new();
        let mut last: Option<CuGraphNode> = None;
        let add_event = |last: &mut Option<CuGraphNode>, events: &mut Vec<CuEvent>| -> bool {
            let mut ev: CuEvent = std::ptr::null_mut();
            if unsafe { (self.rt.cu_event_create)(&mut ev, 0) } != 0 {
                return false;
            }
            let mut node: CuGraphNode = std::ptr::null_mut();
            let (dep, n_dep) = match last.as_ref() {
                Some(prev) => (prev as *const CuGraphNode, 1usize),
                None => (std::ptr::null(), 0usize),
            };
            if unsafe { (self.rt.cu_graph_add_event_record_node.unwrap())(&mut node, graph, dep, n_dep, ev) } != 0 {
                return false;
            }
            events.push(ev);
            *last = Some(node);
            true
        };
        if timing && !add_event(&mut last, &mut events) {
            destroy(graph);
            return None;
        }
        for it in &run.items {
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = run.arg_meta[it.arg0 as usize + k];
                ptrs.push(unsafe { run.blob.as_ptr().add(off as usize) } as *mut c_void);
            }
            let p = CuKernelNodeParams {
                func: it.func, grid_x: it.grid.0, grid_y: it.grid.1, grid_z: it.grid.2,
                block_x: it.block, block_y: 1, block_z: 1, shared_mem_bytes: it.shared,
                kernel_params: ptrs.as_mut_ptr(), extra: std::ptr::null_mut(), kern: std::ptr::null_mut(), ctx: std::ptr::null_mut(),
            };
            let mut node: CuGraphNode = std::ptr::null_mut();
            let (dep, n_dep) = match last.as_ref() {
                Some(prev) => (prev as *const CuGraphNode, 1usize),
                None => (std::ptr::null(), 0usize),
            };
            if unsafe { add(&mut node, graph, dep, n_dep, &p) } != 0 {
                destroy(graph);
                return None;
            }
            nodes.push(node);
            if !it.detached || timing {
                last = Some(node);
            }
            if timing && !add_event(&mut last, &mut events) {
                destroy(graph);
                return None;
            }
        }
        let mut exec: CuGraphExec = std::ptr::null_mut();
        if unsafe { inst(&mut exec, graph, 0) } != 0 {
            destroy(graph);
            return None;
        }
        let dims = run.items.iter().map(|it| [it.grid.0, it.grid.1, it.grid.2, it.block, it.shared]).collect();
        Some(AutoGraphEntry { graph, exec, nodes, arg_meta: run.arg_meta.clone(), blob: run.blob.clone(), dims, last_used: 0, events })
    }

    /// (graph replays, kernels replayed, argument updates, kernels launched eagerly, graphs built) since start.
    pub fn auto_graph_stats(&self) -> (u64, u64, u64, u64, u64) {
        let g = self.auto_graph.lock().unwrap();
        (g.stat_graph_runs, g.stat_graph_nodes, g.stat_updates, g.stat_eager, g.stat_builds)
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.bind();
        if let Ok(g) = self.auto_graph.lock() {
            if !g.ktimes.is_empty() {
                let mut kt: Vec<_> = g.ktimes.iter().map(|(n, v)| (*n, v.0, v.1)).collect();
                kt.sort_by(|a, b| b.2.total_cmp(&a.2));
                let total: f64 = kt.iter().map(|k| k.2).sum();
                eprintln!("[graph kernel times] {total:.1} ms on the device in {} replays", g.stat_graph_runs);
                for (name, cnt, ms) in kt.iter().take(48) {
                    eprintln!("  {:<34} {:>7}x  {:>9.2} ms  ({:>7.2} us avg)", name, cnt, ms, ms * 1000.0 / *cnt as f64);
                }
            }
        }
        if let Some(b) = self.d2h_bounce.get_mut().unwrap().take() {
            unsafe {
                let _ = (self.rt.cu_mem_free_host)(b.ptr as *mut c_void);
            }
        }
        if let Some(m) = self.module.take() {
            unsafe {
                let _ = (self.rt.cu_module_unload)(m);
            }
        }
        unsafe {
            let _ = (self.rt.cu_ctx_destroy)(self.ctx);
        }
    }
}

impl ComputeBackend for CudaBackend {
    fn device_info(&self) -> Result<DeviceInfo> {
        self.bind();
        let (mut free, mut total) = (0usize, 0usize);
        check_cu(unsafe { (self.rt.cu_mem_get_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok(DeviceInfo {
            backend_name: "cuda",
            device_name: self.summary.name.clone(),
            arch_name: self.summary.arch_name.clone(),
            total_vram_bytes: total,
            free_vram_bytes: free,
            supports_fp8_wmma: self.summary.cc_major >= 9
                || (self.summary.cc_major == 8 && self.summary.cc_minor >= 9),
            supports_graphs: self.rt.cu_stream_begin_capture.is_some(),
        })
    }

    fn alloc_device(&self, size_bytes: usize) -> Result<DeviceBuf> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        check_cu(unsafe { (self.rt.cu_mem_alloc)(&mut ptr, sz) }, "cuMemAlloc")?;
        let id = self.alloc_id();
        self.dev_bufs.lock().unwrap().insert(
            id,
            DevEntry { ptr, size: sz, vmm_reserved: false, host_mapped_view: false },
        );
        Ok(DeviceBuf { id, offset_bytes: 0, size_bytes: sz })
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<()> {
        self.flush_all_streams()?; // a collected launch may still use the buffer
        self.bind();
        if let Some(e) = self.dev_bufs.lock().unwrap().remove(&buf.id) {
            if e.host_mapped_view {
                return Ok(());
            }
            if e.vmm_reserved {
                if let Some(f) = self.rt.cu_mem_address_free {
                    check_cu(unsafe { f(e.ptr, e.size) }, "cuMemAddressFree")?;
                }
            } else {
                check_cu(unsafe { (self.rt.cu_mem_free)(e.ptr) }, "cuMemFree")?;
            }
        }
        Ok(())
    }

    fn alloc_pinned(&self, size_bytes: usize) -> Result<PinnedBuf> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check_cu(
            unsafe { (self.rt.cu_mem_host_alloc)(&mut ptr, sz, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc",
        )?;
        let id = self.alloc_id();
        self.pinned_bufs
            .lock()
            .unwrap()
            .insert(id, PinnedEntry { ptr: ptr as *mut u8, size: sz });
        Ok(PinnedBuf { id, size_bytes: sz })
    }

    fn alloc_host_mapped(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut hptr: *mut c_void = std::ptr::null_mut();
        check_cu(
            unsafe {
                (self.rt.cu_mem_host_alloc)(
                    &mut hptr,
                    sz,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            },
            "cuMemHostAlloc(DEVICEMAP)",
        )?;
        let mut dptr: CuDevicePtr = 0;
        check_cu(
            unsafe { (self.rt.cu_mem_host_get_device_pointer)(&mut dptr, hptr, 0) },
            "cuMemHostGetDevicePointer",
        )?;
        let pid = self.alloc_id();
        let did = self.alloc_id();
        self.pinned_bufs
            .lock()
            .unwrap()
            .insert(pid, PinnedEntry { ptr: hptr as *mut u8, size: sz });
        self.dev_bufs.lock().unwrap().insert(
            did,
            DevEntry { ptr: dptr, size: sz, vmm_reserved: false, host_mapped_view: true },
        );
        Ok((
            DeviceBuf { id: did, offset_bytes: 0, size_bytes: sz },
            PinnedBuf { id: pid, size_bytes: sz },
        ))
    }

    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> {
        self.bind();
        if let Some(e) = self.pinned_bufs.lock().unwrap().remove(&buf.id) {
            check_cu(unsafe { (self.rt.cu_mem_free_host)(e.ptr as *mut c_void) }, "cuMemFreeHost")?;
        }
        Ok(())
    }

    unsafe fn pinned_as_mut_slice(&self, buf: PinnedBuf) -> Result<&mut [u8]> {
        let (ptr, size) = self.pinned_ptr(buf)?;
        Ok(std::slice::from_raw_parts_mut(ptr, size))
    }

    fn vmm_granularity(&self) -> Option<usize> {
        if !self.summary.supports_vmm {
            return None;
        }
        if std::env::var("SMALLTIDE_KV_PAGED").map_or(false, |x| x.trim() == "0") {
            return None;
        }
        let f = self.rt.cu_mem_get_alloc_granularity?;
        self.bind();
        let prop = self.vmm_prop();
        let mut gran = 0usize;
        if unsafe { f(&mut gran, &prop, 0) } == 0 && gran > 0 {
            Some(gran)
        } else {
            None
        }
    }

    fn vmm_reserve(&self, size: usize) -> Result<DeviceBuf> {
        let f = self
            .rt
            .cu_mem_address_reserve
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm reserve".into()))?;
        self.bind();
        let mut ptr: CuDevicePtr = 0;
        check_cu(unsafe { f(&mut ptr, size, 0, 0, 0) }, "cuMemAddressReserve")?;
        let id = self.alloc_id();
        self.dev_bufs.lock().unwrap().insert(
            id,
            DevEntry { ptr, size, vmm_reserved: true, host_mapped_view: false },
        );
        Ok(DeviceBuf { id, offset_bytes: 0, size_bytes: size })
    }

    fn vmm_create(&self, size: usize) -> Result<u64> {
        let f = self
            .rt
            .cu_mem_create
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm create".into()))?;
        self.bind();
        let prop = self.vmm_prop();
        let mut handle: CuMemGenericAllocationHandle = 0;
        check_cu(unsafe { f(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
        let id = self.alloc_id();
        self.vmm_handles.lock().unwrap().insert(id, (handle, size));
        Ok(id)
    }

    fn vmm_map(&self, va: DeviceBuf, offset: usize, handle: u64) -> Result<()> {
        let f_map = self
            .rt
            .cu_mem_map
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm map".into()))?;
        let f_acc = self
            .rt
            .cu_mem_set_access
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm set access".into()))?;
        self.bind();
        let base = self.dev_ptr(va)?;
        let (h, size) = *self
            .vmm_handles
            .lock()
            .unwrap()
            .get(&handle)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid VMM handle {handle}"),
            })?;
        check_cu(unsafe { f_map(base + offset as u64, size, 0, h, 0) }, "cuMemMap")?;
        let desc = CuMemAccessDesc {
            location: CuMemLocation { loc_type: 1, id: self.device },
            flags: 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        };
        check_cu(unsafe { f_acc(base + offset as u64, size, &desc, 1) }, "cuMemSetAccess")
    }

    fn vmm_unmap(&self, va: DeviceBuf, offset: usize, size: usize) -> Result<()> {
        let f = self
            .rt
            .cu_mem_unmap
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm unmap".into()))?;
        self.bind();
        let base = self.dev_ptr(va)?;
        check_cu(unsafe { f(base + offset as u64, size) }, "cuMemUnmap")
    }

    fn stream_wait_value_ge(&self, stream: Stream, flag: DeviceBuf, value: u32) -> Result<()> {
        let f = self
            .rt
            .cu_stream_wait_value32
            .ok_or_else(|| SmallTideError::Unsupported("cuStreamWaitValue32".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let ptr = self.dev_ptr(flag)?;
        // CU_STREAM_WAIT_VALUE_GEQ = 0x0 (0x1 is EQ, which deadlocks if the ticket advances).
        check_cu(unsafe { f(s, ptr, value, 0x0) }, "cuStreamWaitValue32")
    }

    fn rescue_write_route(
        &self,
        dst: DeviceBuf,
        src: DeviceBuf,
        n_words: usize,
        sentinel_idx: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut d, mut s) = (self.dev_ptr(dst)?, self.dev_ptr(src)?);
        let (mut nw, mut si, mut tk) = (n_words as u32, sentinel_idx as u32, ticket);
        let mut args = [arg(&mut d), arg(&mut s), arg(&mut nw), arg(&mut si), arg(&mut tk)];
        self.launch(self.kernels.rescue_write_route, (1, 1, 1), 32, &mut args, stream, "rescue_write_route")
    }

    fn rescue_apply_patch(
        &self,
        slot_table: DeviceBuf,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut st, mut ph, mut ft, mut pr) = (
            self.dev_ptr(slot_table)?,
            self.dev_ptr(patch_hdr)?,
            self.dev_ptr(full_table)?,
            self.opt_dev_ptr(probe)?,
        );
        let (mut te, mut lid, mut tk) = (total_entries as u32, layer_id as u32, ticket);
        let mut args = [
            arg(&mut st),
            arg(&mut ph),
            arg(&mut ft),
            arg(&mut te),
            arg(&mut pr),
            arg(&mut lid),
            arg(&mut tk),
        ];
        self.launch(self.kernels.rescue_apply_patch, (1, 1, 1), 256, &mut args, stream, "rescue_apply_patch")
    }

    fn rescue_wait_and_patch(
        &self,
        slot_table: DeviceBuf,
        flag: DeviceBuf,
        ticket: u32,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut st, mut fl, mut ph, mut ft, mut pr) = (
            self.dev_ptr(slot_table)?,
            self.dev_ptr(flag)?,
            self.dev_ptr(patch_hdr)?,
            self.dev_ptr(full_table)?,
            self.opt_dev_ptr(probe)?,
        );
        let (mut tk, mut te, mut lid) = (ticket, total_entries as u32, layer_id as u32);
        let mut args = [
            arg(&mut st),
            arg(&mut fl),
            arg(&mut tk),
            arg(&mut ph),
            arg(&mut ft),
            arg(&mut te),
            arg(&mut pr),
            arg(&mut lid),
        ];
        self.launch(self.kernels.rescue_wait_and_patch, (1, 1, 1), 256, &mut args, stream, "rescue_wait_and_patch")
    }

    fn create_stream(&self, _kind: QueueKind) -> Result<Stream> {
        self.bind();
        let mut s: CuStream = std::ptr::null_mut();
        check_cu(unsafe { (self.rt.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        let id = self.alloc_id();
        self.streams.lock().unwrap().insert(id, StreamEntry(s));
        Ok(Stream(id))
    }

    fn destroy_stream(&self, stream: Stream) -> Result<()> {
        self.bind();
        if let Some(e) = self.streams.lock().unwrap().remove(&stream.0) {
            check_cu(unsafe { (self.rt.cu_stream_destroy)(e.0) }, "cuStreamDestroy")?;
        }
        Ok(())
    }

    fn create_event(&self) -> Result<Event> {
        self.bind();
        let mut ev: CuEvent = std::ptr::null_mut();
        check_cu(unsafe { (self.rt.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate")?;
        let id = self.alloc_id();
        self.events.lock().unwrap().insert(id, EventEntry(ev));
        Ok(Event(id))
    }

    fn destroy_event(&self, event: Event) -> Result<()> {
        self.bind();
        if let Some(e) = self.events.lock().unwrap().remove(&event.0) {
            check_cu(unsafe { (self.rt.cu_event_destroy)(e.0) }, "cuEventDestroy")?;
        }
        Ok(())
    }

    fn record_event(&self, event: Event, stream: Stream) -> Result<()> {
        self.bind();
        let (ev, s) = (self.raw_event(event)?, self.raw_stream(stream)?);
        check_cu(unsafe { (self.rt.cu_event_record)(ev, s) }, "cuEventRecord")
    }

    fn stream_wait_event(&self, stream: Stream, event: Event) -> Result<()> {
        self.bind();
        let (ev, s) = (self.raw_event(event)?, self.raw_stream(stream)?);
        check_cu(unsafe { (self.rt.cu_stream_wait_event)(s, ev, 0) }, "cuStreamWaitEvent")
    }

    fn sync_event(&self, event: Event) -> Result<()> {
        self.bind();
        let ev = self.raw_event(event)?;
        check_cu(unsafe { (self.rt.cu_event_synchronize)(ev) }, "cuEventSynchronize")
    }

    fn query_event(&self, event: Event) -> Result<bool> {
        self.bind();
        let ev = self.raw_event(event)?;
        let code = unsafe { (self.rt.cu_event_query)(ev) };
        match code {
            0 => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            other => check_cu(other, "cuEventQuery").map(|_| false),
        }
    }

    fn sync_stream(&self, stream: Stream) -> Result<()> {
        self.bind();
        let s = self.raw_stream(stream)?;
        let t0 = std::time::Instant::now();
        let r = check_cu(unsafe { (self.rt.cu_stream_synchronize)(s) }, "cuStreamSynchronize");
        self.stat_sync_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_syncs.fetch_add(1, Ordering::Relaxed);
        r
    }

    fn seg_mark(&self, label: &'static str, stream: Stream) {
        if !self.has_seg_timer.load(Ordering::Relaxed) {
            return;
        }
        let mut g = self.seg_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return };
        if t.marks.len() + 1 >= t.events.len() {
            self.flush_segments(t);
        }
        if let Ok(s) = self.raw_stream(stream) {
            let i = t.marks.len();
            unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
            t.marks.push(label);
        }
    }

    fn memcpy_d2h_async(
        &self,
        dst: PinnedBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let (hptr, _) = self.pinned_ptr(dst)?;
        let dptr = self.dev_ptr(src)? + src_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_d2h_async)(hptr.add(dst_offset) as *mut c_void, dptr, len, s) },
            "cuMemcpyDtoHAsync",
        )
    }

    fn memcpy_d2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let dp = self.dev_ptr(dst)? + dst_offset as u64;
        let sp = self.dev_ptr(src)? + src_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(unsafe { (self.rt.cu_memcpy_d2d_async)(dp, sp, len, s) }, "cuMemcpyDtoDAsync")
    }

    fn memcpy_h2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: PinnedBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let (hptr, _) = self.pinned_ptr(src)?;
        let dptr = self.dev_ptr(dst)? + dst_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_h2d_async)(dptr, hptr.add(src_offset) as *const c_void, len, s) },
            "cuMemcpyHtoDAsync",
        )
    }

    fn memcpy_d2h_sync(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        src_offset: usize,
        stream: Stream,
    ) -> Result<()> {
        if dst.is_empty() {
            return self.sync_stream(stream);
        }
        self.flush_all_streams()?;
        self.bind();
        let dptr = self.dev_ptr(src)? + src_offset as u64;
        const MAX_BOUNCE_BYTES: usize = 1 << 20;
        if dst.len() <= MAX_BOUNCE_BYTES {
            let s = self.raw_stream(stream)?;
            let mut guard = self.d2h_bounce.lock().unwrap();
            let need = dst.len().max(64 * 1024);
            if guard.as_ref().map_or(true, |b| b.cap < dst.len()) {
                let mut hptr: *mut c_void = std::ptr::null_mut();
                let r = unsafe { (self.rt.cu_mem_host_alloc)(&mut hptr, need, CU_MEMHOSTALLOC_PORTABLE) };
                if r == 0 && !hptr.is_null() {
                    if let Some(old) = guard.replace(D2hBounce { ptr: hptr as *mut u8, cap: need }) {
                        unsafe {
                            let _ = (self.rt.cu_mem_free_host)(old.ptr as *mut c_void);
                        }
                    }
                }
            }
            if let Some(b) = guard.as_ref().filter(|b| b.cap >= dst.len()) {
                check_cu(
                    unsafe { (self.rt.cu_memcpy_d2h_async)(b.ptr as *mut c_void, dptr, dst.len(), s) },
                    "cuMemcpyDtoHAsync(bounce)",
                )?;
                self.sync_stream(stream)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(b.ptr, dst.as_mut_ptr(), dst.len());
                }
                return Ok(());
            }
        }
        self.sync_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_d2h)(dst.as_mut_ptr() as *mut c_void, dptr, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    fn begin_graph_capture(&self, stream: Stream) -> Result<()> {
        let f = self
            .rt
            .cu_stream_begin_capture
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph capture".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        check_cu(unsafe { f(s, CU_STREAM_CAPTURE_MODE_GLOBAL) }, "cuStreamBeginCapture")
    }

    fn end_graph_capture(&self, stream: Stream) -> Result<Graph> {
        let f_end = self
            .rt
            .cu_stream_end_capture
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph end".into()))?;
        let f_inst = self
            .rt
            .cu_graph_instantiate
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph instantiate".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let mut graph = std::ptr::null_mut();
        check_cu(unsafe { f_end(s, &mut graph) }, "cuStreamEndCapture")?;
        let mut exec: CuGraphExec = std::ptr::null_mut();
        let res = check_cu(unsafe { f_inst(&mut exec, graph, 0) }, "cuGraphInstantiateWithFlags");
        if let Some(f_del) = self.rt.cu_graph_destroy {
            unsafe {
                let _ = f_del(graph);
            }
        }
        res?;
        let id = self.alloc_id();
        self.graphs.lock().unwrap().insert(id, GraphEntry(exec));
        Ok(Graph(id))
    }

    fn launch_graph(&self, graph: Graph, stream: Stream) -> Result<()> {
        let f = self
            .rt
            .cu_graph_launch
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph launch".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let exec = self
            .graphs
            .lock()
            .unwrap()
            .get(&graph.0)
            .map(|g| g.0)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid Graph id {}", graph.0),
            })?;
        self.launch_epoch.fetch_add(1, Ordering::Relaxed);
        check_cu(unsafe { f(exec, s) }, "cuGraphLaunch")
    }

    fn destroy_graph(&self, graph: Graph) -> Result<()> {
        self.bind();
        if let Some(e) = self.graphs.lock().unwrap().remove(&graph.0) {
            if let Some(f) = self.rt.cu_graph_exec_destroy {
                check_cu(unsafe { f(e.0) }, "cuGraphExecDestroy")?;
            }
        }
        Ok(())
    }

    fn device_address(&self, buf: DeviceBuf) -> Result<u64> {
        self.dev_ptr(buf)
    }

    fn rms_norm(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?);
        let (mut h, mut e) = (hidden as u32, eps);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut w), arg(&mut h), arg(&mut e)];
        let threads = if rows == 1 { 1024 } else { 256 };
        self.launch(self.kernels.rmsnorm_f32, (rows as u32, 1, 1), threads, &mut args, stream, "rmsnorm_f32")
    }

    fn matmul(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, weight_dtype: DType, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> {
        if m != 1 || weight_dtype != DType::FP8E4M3 {
            return Err(SmallTideError::Unsupported(format!(
                "CudaBackend::matmul currently implements m=1 FP8E4M3 (got m={m}, dtype={weight_dtype:?})"
            )));
        }
        let (mut y, mut xx, mut w, mut sc) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, 0u64);
        let (mut nn, mut kk) = (n as u32, k as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut sc), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_fp8_e4m3_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_e4m3_f32")
    }

    fn gemv_fp8(&self, out: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w, mut sc) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut sc), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_fp8_e4m3_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_e4m3_f32")
    }

    fn gemv_bf16(&self, out: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_bf16_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_bf16_f32")
    }

    fn gemv_f32(&self, out: DeviceBuf, x: DeviceBuf, w_f32: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_f32)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_f32")
    }

    fn moe_swiglu_indirect(
        &self, out: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf, slot_table: DeviceBuf,
        topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream,
    ) -> Result<()> {
        let mid_buf = self.alloc_device(params.top_k * params.intermediate_size * 4)?;
        let res = self.moe_swiglu_indirect_with_scratch(out, mid_buf, x, expert_pool, slot_table, topk_ids, topk_weights, params, stream);
        let _ = self.sync_stream(stream);
        let _ = self.free_device(mid_buf);
        res
    }

    fn moe_swiglu_indirect_with_scratch(
        &self, out: DeviceBuf, mid_scratch: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf,
        slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream,
    ) -> Result<()> {
        if params.batch_size != 1 {
            return Err(SmallTideError::Unsupported("moe_swiglu_indirect: batch_size != 1".into()));
        }
        let (mut mid, mut o, mut xx, mut pool, mut slots, mut ids, mut w) = (
            self.dev_ptr(mid_scratch)?, self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(expert_pool)?,
            self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?,
        );
        let (mut st, mut h, mut ff, mut gcap, mut ucap, mut k) = (
            params.expert_stride_bytes as u64, params.hidden_size as u32, params.intermediate_size as u32,
            4.0f32, 25.0f32, params.top_k as u32,
        );
        let mut p1 = [arg(&mut mid), arg(&mut xx), arg(&mut pool), arg(&mut slots), arg(&mut ids), arg(&mut st), arg(&mut h), arg(&mut ff), arg(&mut gcap), arg(&mut ucap)];
        self.launch(self.kernels.moe_w13_swiglu_indirect, (ff.div_ceil(4), k, 1), 128, &mut p1, stream, "moe_w13_swiglu_indirect")?;
        let mut p2 = [arg(&mut o), arg(&mut mid), arg(&mut pool), arg(&mut slots), arg(&mut ids), arg(&mut w), arg(&mut st), arg(&mut h), arg(&mut ff), arg(&mut k)];
        self.launch(self.kernels.moe_w2_accum_indirect, (h.div_ceil(4), 1, 1), 128, &mut p2, stream, "moe_w2_accum_indirect")
    }

    fn router_topk8(&self, topk_ids: DeviceBuf, topk_weights: DeviceBuf, x: DeviceBuf, gate_w: DeviceBuf, gate_b: Option<DeviceBuf>, hidden_size: usize, route_scale: f32, stream: Stream) -> Result<()> {
        let (mut ids, mut w, mut xx, mut gw, mut gb) = (
            self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?, self.dev_ptr(x)?, self.dev_ptr(gate_w)?, self.opt_dev_ptr(gate_b)?,
        );
        let (mut h, mut rs) = (hidden_size as u32, route_scale);
        let mut args = [arg(&mut ids), arg(&mut w), arg(&mut xx), arg(&mut gw), arg(&mut gb), arg(&mut h), arg(&mut rs)];
        self.launch(self.kernels.router_topk8_f32, (1, 1, 1), 128, &mut args, stream, "router_topk8_f32")
    }

    fn sconv_k4_decode(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, stream: Stream) -> Result<()> {
        let (mut o, mut st, mut xx, mut w, mut dyn_) = (
            self.dev_ptr(out)?, self.dev_ptr(state)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, self.opt_dev_ptr(dyn_taps)?,
        );
        let (mut d, mut hd) = (dim as u32, head_dim as u32);
        let mut args = [arg(&mut o), arg(&mut st), arg(&mut xx), arg(&mut w), arg(&mut dyn_), arg(&mut d), arg(&mut hd)];
        self.launch(self.kernels.sconv_k4_decode_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "sconv_k4_decode_f32")
    }

    fn head_l2_clip(&self, x: DeviceBuf, scale: Option<DeviceBuf>, n_heads: usize, head_dim: usize, threshold: f32, stream: Stream) -> Result<()> {
        let (mut xx, mut sc) = (self.dev_ptr(x)?, self.opt_dev_ptr(scale)?);
        let (mut nh, mut hd, mut thr) = (n_heads as u32, head_dim as u32, threshold);
        let mut args = [arg(&mut xx), arg(&mut sc), arg(&mut nh), arg(&mut hd), arg(&mut thr)];
        self.launch(self.kernels.head_l2_clip_f32, (nh, 1, 1), 128, &mut args, stream, "head_l2_clip_f32")
    }

    fn value_norm_no_gamma(&self, v: DeviceBuf, n_kv_heads: usize, head_dim: usize, eps: f32, stream: Stream) -> Result<()> {
        let mut vv = self.dev_ptr(v)?;
        let (mut nh, mut hd, mut e) = (n_kv_heads as u32, head_dim as u32, eps);
        let mut args = [arg(&mut vv), arg(&mut nh), arg(&mut hd), arg(&mut e)];
        self.launch(self.kernels.value_norm_no_gamma_f32, (nh, 1, 1), 128, &mut args, stream, "value_norm_no_gamma_f32")
    }

    fn rel_table(&self, table: DeviceBuf, r: DeviceBuf, rel_proj: DeviceBuf, n_heads: usize, rel_extent: usize, stream: Stream) -> Result<()> {
        let (mut t, mut rr, mut pr) = (self.dev_ptr(table)?, self.dev_ptr(r)?, self.dev_ptr(rel_proj)?);
        let (mut nh, mut ext) = (n_heads as u32, rel_extent as u32);
        let mut args = [arg(&mut t), arg(&mut rr), arg(&mut pr), arg(&mut nh), arg(&mut ext)];
        // kernels/inkling2_ops.cuh REL_ROWS = 256 row-heads per block
        self.launch(self.kernels.rel_table_f32, (ext.div_ceil(128), nh.div_ceil(256), 1), 128, &mut args, stream, "rel_table_f32")
    }

    fn kv_store_fp8_decode(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, slot_pos: usize, stream: Stream) -> Result<()> {
        let (mut kc, mut ks, mut vc, mut vs, mut ki, mut vi) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?, self.dev_ptr(k_in)?, self.dev_ptr(v_in)?,
        );
        let (mut nkv, mut ms, mut hd, mut sp) = (n_kv_heads as u32, max_seq as u32, head_dim as u32, slot_pos as u32);
        let mut args = [arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs), arg(&mut ki), arg(&mut vi), arg(&mut nkv), arg(&mut ms), arg(&mut hd), arg(&mut sp)];
        self.launch(self.kernels.kv_store_fp8_decode, (nkv, 1, 1), hd, &mut args, stream, "kv_store_fp8_decode")
    }

    fn flash_decode_fp8(&self, out: DeviceBuf, partial_out: DeviceBuf, partial_m: DeviceBuf, partial_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sink_logit: Option<DeviceBuf>, params: FlashDecodeParams, stream: Stream) -> Result<()> {
        let (mut o, mut po, mut pm, mut pl, mut qq) = (self.dev_ptr(out)?, self.dev_ptr(partial_out)?, self.dev_ptr(partial_m)?, self.dev_ptr(partial_l)?, self.dev_ptr(q)?);
        let (mut kc, mut ks, mut vc, mut vs, mut rel, mut sink, mut pt) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?,
            self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sink_logit)?, self.opt_dev_ptr(params.page_table)?,
        );
        let (mut nq, mut nkv, mut ms, mut qpos, mut rext, mut loc, mut splits, mut isd, mut win, mut vq4) = (
            params.n_q_heads as u32, params.n_kv_heads as u32, params.max_seq as u32, params.q_pos as u32,
            params.rel_extent as u32, params.is_local as u32, params.num_splits as u32, params.inv_sqrt_d,
            params.window as u32, params.v_q4 as u32,
        );
        let mut p1 = [
            arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs),
            arg(&mut rel), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut qpos), arg(&mut rext), arg(&mut loc),
            arg(&mut splits), arg(&mut isd), arg(&mut win), arg(&mut pt), arg(&mut vq4),
        ];
        self.launch(self.kernels.flash_decode_fp8_split, (nkv, splits, 1), 128, &mut p1, stream, "flash_decode_fp8_split")?;
        let mut p2 = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut sink), arg(&mut nq), arg(&mut splits)];
        self.launch(self.kernels.flash_decode_fp8_reduce, (nq, 1, 1), 32, &mut p2, stream, "flash_decode_fp8_reduce")
    }

    fn gate_attn_sigmoid_mul(&self, out: DeviceBuf, attn: DeviceBuf, gate: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut a, mut g, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(attn)?, self.dev_ptr(gate)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut a), arg(&mut g), arg(&mut nn)];
        let (gx, bx) = if nn % 4 == 0 { ((nn / 4).div_ceil(128), 128u32) } else { (nn.div_ceil(256), 256u32) };
        self.launch(self.kernels.gate_attn_sigmoid_mul_f32, (gx, 1, 1), bx, &mut args, stream, "gate_attn_sigmoid_mul_f32")
    }

    fn attn_res_mix(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, normalize_values: bool, stream: Stream) -> Result<()> {
        let (mut o, mut b, mut c, mut q) = (self.dev_ptr(out)?, self.opt_dev_ptr(blocks)?, self.dev_ptr(cur)?, self.dev_ptr(queries)?);
        let (mut nb, mut nq, mut h, mut e, mut nv) = (num_blocks as u32, num_queries as u32, hidden as u32, eps, normalize_values as u32);
        let mut args = [arg(&mut o), arg(&mut b), arg(&mut c), arg(&mut q), arg(&mut nb), arg(&mut nq), arg(&mut h), arg(&mut e), arg(&mut nv)];
        self.launch(self.kernels.attn_res_mix_f32, (nq, 1, 1), 256, &mut args, stream, "attn_res_mix_f32")
    }

    fn loop_control_prep(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut c, mut m, mut h, mut e) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, hidden as u32, eps);
        let mut args = [arg(&mut o), arg(&mut c), arg(&mut m), arg(&mut h), arg(&mut e)];
        self.launch(self.kernels.loop_control_prep_f32, (2, 1, 1), 256, &mut args, stream, "loop_control_prep_f32")
    }

    fn loop_control_apply(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, gain_raw: DeviceBuf, forget_raw: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut c, mut m, mut g, mut f, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, self.dev_ptr(gain_raw)?, self.dev_ptr(forget_raw)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut c), arg(&mut m), arg(&mut g), arg(&mut f), arg(&mut nn)];
        self.launch(self.kernels.loop_control_apply_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "loop_control_apply_f32")
    }

    fn vec_add(&self, out: DeviceBuf, a: DeviceBuf, b: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut aa, mut bb, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(a)?, self.dev_ptr(b)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut aa), arg(&mut bb), arg(&mut nn)];
        self.launch(self.kernels.vec_add_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "vec_add_f32")
    }

    fn vec_scale(&self, x: DeviceBuf, alpha: f32, n: usize, stream: Stream) -> Result<()> {
        let (mut xx, mut a, mut nn) = (self.dev_ptr(x)?, alpha, n as u32);
        let mut args = [arg(&mut xx), arg(&mut a), arg(&mut nn)];
        self.launch(self.kernels.vec_scale_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "vec_scale_f32")
    }

    fn vec_copy(&self, dst: DeviceBuf, src: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut d, mut s, mut nn) = (self.dev_ptr(dst)?, self.dev_ptr(src)?, n as u32);
        let mut args = [arg(&mut d), arg(&mut s), arg(&mut nn)];
        self.launch(self.kernels.vec_copy_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "vec_copy_f32")
    }

    fn zero_f32(&self, dst: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut d, mut nn) = (self.dev_ptr(dst)?, n as u32);
        let mut args = [arg(&mut d), arg(&mut nn)];
        self.launch(self.kernels.zero_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "zero_f32")
    }

    fn final_logit_softcap(&self, logits: DeviceBuf, vocab_size: usize, cap: f32, stream: Stream) -> Result<()> {
        let (mut l, mut v, mut c) = (self.dev_ptr(logits)?, vocab_size as u32, cap);
        let mut args = [arg(&mut l), arg(&mut v), arg(&mut c)];
        self.launch(self.kernels.final_logit_softcap_f32, (v.div_ceil(256), 1, 1), 256, &mut args, stream, "final_logit_softcap_f32")
    }

    fn argmax_partial_f32(&self, out_vals: DeviceBuf, out_idx: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut v, mut i, mut xx, mut nn) = (self.dev_ptr(out_vals)?, self.dev_ptr(out_idx)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut v), arg(&mut i), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_partial_f32, (64, 1, 1), 256, &mut args, stream, "argmax_partial_f32")
    }

    fn f32_to_f16(&self, out: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.f32_to_f16, (nn.div_ceil(1024), 1, 1), 256, &mut args, stream, "f32_to_f16")
    }

    fn silu_mul(&self, out: DeviceBuf, g: DeviceBuf, u: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut gg, mut uu, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(g)?, self.dev_ptr(u)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut gg), arg(&mut uu), arg(&mut nn)];
        self.launch(self.kernels.silu_mul, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "silu_mul")
    }

    fn gemm_fp8_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
        if k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_GEMM_SCALAR").is_none() {
            if rows <= 16 {
                let n_tiles = n.div_ceil(16);
                let kw = if rows <= 8 && k_cols % 64 == 0 {
                    let want = if n_tiles <= 256 { 8u32 } else if n_tiles <= 1024 { 4u32 } else { 1u32 };
                    want.min((k / 64).max(1))
                } else {
                    1u32
                };
                return self.launch(self.kernels.gemm_fp8_rows_wmma_small, (n_tiles, 1, 1), kw * 32, &mut args, stream, "gemm_fp8_rows_wmma_small");
            }
            if std::env::var_os("SMALLTIDE_GEMM_NO_X16").is_none() {
                let need = rows * k_cols * 2;
                let x16 = {
                    let mut g = self.gemm_x16.lock().unwrap();
                    if g.map_or(true, |buf| buf.size_bytes < need) {
                        if let Some(old) = g.take() {
                            self.sync_stream(stream)?;
                            self.free_device(old)?;
                        }
                        *g = Some(self.alloc_device(need)?);
                    }
                    g.unwrap()
                };
                self.f32_to_f16(x16, x, rows * k_cols, stream)?;
                let mut xh = self.dev_ptr(x16)?;
                let mut args16 = [arg(&mut a), arg(&mut xh), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
                if rows <= 32 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m32, (n.div_ceil(32), 1, 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m32");
                }
                if rows <= 64 || n_rows <= 512 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m64, (n.div_ceil(32), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m64");
                }
                return self.launch(self.kernels.gemm_fp8_rows_wmma_x16, (n.div_ceil(64), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16");
            }
            return self.launch(self.kernels.gemm_fp8_rows_wmma, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "gemm_fp8_rows_wmma");
        }
        self.launch(self.kernels.gemm_fp8_e4m3_batched_f32, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_fp8_rows")
    }

    fn gemm_fp8_rows_decode(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows > 8 || k_cols % 16 != 0 {
            return self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream);
        }
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
        if rows >= 4 && k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_NO_WMMA_DECODE").is_none() {
            let n_tiles = n.div_ceil(16);
            let kw = if rows <= 8 && k_cols % 64 == 0 {
                let want = if n_tiles <= 256 { 8u32 } else if n_tiles <= 1024 { 4u32 } else { 1u32 };
                want.min((k / 64).max(1))
            } else {
                1u32
            };
            return self.launch(self.kernels.gemm_fp8_rows_wmma_small, (n_tiles, 1, 1), kw * 32, &mut args, stream, "gemm_fp8_rows_wmma_small");
        }
        self.launch(self.kernels.gemv_fp8_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_rows")
    }

    fn gemm_bf16_rows(&self, y: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
        if (rows <= 8 && k_cols % 8 == 0 && self.kernels.gemv_multi_bf16_stream.is_some())
            || (rows <= 64 && k_cols % 32 == 0 && self.kernels.gemv_multi_bf16_hstream.is_some() && self.kernels.f32_to_bf16.is_some())
        {
            return self.gemv_multi_impl(
                &[GemvSegment { w: w_bf16, row_scales: None, x, y, n_rows, k_cols, is_bf16: true }],
                Some(rows as u32),
                stream,
            );
        }
        // More than 64 rows: staged tiles (kernels/gemm_staged_ops.cuh, the tile fitted to the call),
        // the same sums per row as the streaming kernels above. `SMALLTIDE_GEMM_STAGED=0` keeps
        // the kernels below.
        if rows > 64
            && k_cols % 32 == 0
            && self.kernels.gemm_bf16_staged.is_some()
            && self.kernels.f32_to_bf16.is_some()
            && std::env::var("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0")
        {
            let need = rows * k_cols * 2;
            let xb = {
                let mut g = self.gemm_x16.lock().unwrap();
                if g.map_or(true, |buf| buf.size_bytes < need) {
                    if let Some(old) = g.take() {
                        self.sync_stream(stream)?;
                        self.free_device(old)?;
                    }
                    *g = Some(self.alloc_device(need)?);
                }
                g.unwrap()
            };
            let (mut xo, mut xi, mut nn) = (self.dev_ptr(xb)?, self.dev_ptr(x)?, (rows * k_cols) as u32);
            let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
            self.launch(self.kernels.f32_to_bf16, (nn.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_bf16")?;
            let (mut yy, mut xx, mut ww) = (self.dev_ptr(y)?, self.dev_ptr(xb)?, self.dev_ptr(w_bf16)?);
            let (mut mm, mut nr, mut kc) = (rows as u32, n_rows as u32, k_cols as u32);
            let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
            let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, self.summary.sm_count.max(1) as usize, shared_max / 256);
            let mut sargs = [arg(&mut yy), arg(&mut xx), arg(&mut ww), arg(&mut mm), arg(&mut nr), arg(&mut kc), arg(&mut tr), arg(&mut tn)];
            return self.launch_shared(
                self.kernels.gemm_bf16_staged,
                (nr.div_ceil(tn), mm.div_ceil(tr), 1),
                512,
                2 * (tr + tn) * 128,
                &mut sargs,
                stream,
                "gemm_bf16_staged",
            );
        }
        let wmma_ok = k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_GEMM_SCALAR").is_none();
        if wmma_ok && rows >= 4 {
            if rows <= 16 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_small, (n.div_ceil(256), 1, 1), 256, &mut args, stream, "gemm_bf16_rows_wmma_small");
            }
            if rows <= 32 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m32, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "gemm_bf16_rows_wmma_m32");
            }
            if rows <= 64 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m64, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "gemm_bf16_rows_wmma_m64");
            }
            return self.launch(self.kernels.vit_gemm_bf16, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "vit_gemm_bf16");
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(8);
            let ys = y.slice(off * n_rows * 4, take * n_rows * 4);
            let xs = x.slice(off * k_cols * 4, take * k_cols * 4);
            let (mut a, mut b, mut c) = (self.dev_ptr(ys)?, self.dev_ptr(xs)?, self.dev_ptr(w_bf16)?);
            let (mut m, mut n, mut k) = (take as u32, n_rows as u32, k_cols as u32);
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
            self.launch(self.kernels.gemv_bf16_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_bf16_rows")?;
            off += take;
        }
        Ok(())
    }

    fn gemm_f32_rows(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
        if rows <= 8 && self.kernels.gemm_f32_rows_few.is_some() && rows * k_cols * 4 <= 96 * 1024 {
            // Keep many SMs active so cold router/projection weights stream at full DRAM bandwidth.
            let warps = if n_rows >= 64 { 2u32 } else { 1u32 };
            return self.launch_shared(self.kernels.gemm_f32_rows_few, (n.div_ceil(warps), 1, 1), warps * 32, (rows * k_cols * 4) as u32, &mut args, stream, "gemm_f32_rows_few");
        }
        if rows > 8 && self.kernels.gemm_f32_rows_wide.is_some() && std::env::var_os("SMALLTIDE_GEMM_F32_NARROW").is_none() {
            return self.launch(self.kernels.gemm_f32_rows_wide, (n.div_ceil(16), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_f32_rows_wide");
        }
        self.launch(self.kernels.gemm_f32_rows, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_f32_rows")
    }

    fn attn_res_mix_rows(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.opt_dev_ptr(blocks)?, self.dev_ptr(cur)?, self.dev_ptr(queries)?);
        let (mut nb, mut nq, mut h, mut e, mut nv, mut m) = (num_blocks as u32, num_queries as u32, hidden as u32, eps, 1u32, rows as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut nb), arg(&mut nq), arg(&mut h), arg(&mut e), arg(&mut nv), arg(&mut m)];
        let threads = if m == 1 { 1024 } else { 256 };
        self.launch(self.kernels.attn_res_mix_rows_f32, (nq, m, 1), threads, &mut args, stream, "attn_res_mix_rows_f32")
    }

    fn head_l2_clip_rows(&self, x: DeviceBuf, scale: Option<DeviceBuf>, total_heads: usize, head_dim: usize, heads_per_row: usize, threshold: f32, tau: Option<(usize, f32, f32)>, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(x)?, self.opt_dev_ptr(scale)?);
        let (pos0, alpha, floor) = tau.unwrap_or((0, 0.0, 1.0));
        let (mut th, mut hd, mut hpr, mut thr, mut p0, mut al, mut fl) =
            (total_heads as u32, head_dim as u32, heads_per_row as u32, threshold, pos0 as u32, alpha, floor);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut th), arg(&mut hd), arg(&mut hpr), arg(&mut thr), arg(&mut p0), arg(&mut al), arg(&mut fl)];
        self.launch(self.kernels.head_l2_clip_rows_f32, (th, 1, 1), 128, &mut args, stream, "head_l2_clip_rows_f32")
    }

    fn sconv_k4_rows(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, stream: Stream) -> Result<()> {
        self.sconv_k4_rows_hist(out, state, x, weight, dyn_taps, dim, head_dim, rows, dyn_stride, None, stream)
    }

    fn sconv_k4_rows_hist(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, hist: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut hi) = (
            self.dev_ptr(out)?, self.dev_ptr(state)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, self.opt_dev_ptr(dyn_taps)?, self.opt_dev_ptr(hist)?,
        );
        let (mut di, mut hd, mut m, mut ds) = (dim as u32, head_dim as u32, rows as u32, dyn_stride as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut di), arg(&mut hd), arg(&mut m), arg(&mut ds), arg(&mut hi)];
        let (gx, bx) = if di % 4 == 0 && hd % 4 == 0 {
            ((di / 4).div_ceil(64), 64u32)
        } else {
            (di.div_ceil(256), 256u32)
        };
        self.launch(self.kernels.sconv_k4_rows_f32, (gx, m.div_ceil(16), 1), bx, &mut args, stream, "sconv_k4_rows_f32")
    }

    fn sconv_rewind(&self, entries: DeviceBuf, n: usize, max_dim: usize, keep: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut a, mut k) = (self.dev_ptr(entries)?, keep as u32);
        let mut args = [arg(&mut a), arg(&mut k)];
        self.launch(self.kernels.sconv_rewind, (n as u32, (max_dim as u32).div_ceil(256), 1), 256, &mut args, stream, "sconv_rewind")
    }

    fn moe_rows_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("moe_rows_grouped: {rows} rows") });
        }
        let (mut w, mut pr, mut rt, mut stb, mut nr) = (
            self.dev_ptr(desc)?, self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?, self.dev_ptr(slot_table)?, rows as u32,
        );
        let n = (rows * mp.hidden_size) as u32;
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, n);
        let mut args = [arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut stb), arg(&mut nr), arg(&mut xo), arg(&mut xi), arg(&mut nn)];
        self.launch(self.kernels.moe_group_rows3, (1, 1, 1), 256, &mut args, stream, "moe_group_rows3")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 160u32 };
        // NVFP4 layers on the block-scaled FP4 tensor cores, like a prefill chunk's (the rows'
        // inputs and mid activations quantized to NVFP4): generated tokens and prompt tokens then
        // go through the same expert arithmetic, and an expert's weights are staged with
        // contiguous reads. `tmp` is unweighted (the epilogue weights and renormalizes the pairs).
        // Opt-in (`SMALLTIDE_MOE_NATIVE_ROWS=1`): for a handful of rows the tile kernel is slower than
        // the f16 kernels below (verify step 14.2 vs 13.5 ms at width 4).
        let (hs, is) = (mp.hidden_size, mp.intermediate_size);
        if self.moe_native_on
            && matches!(mp.weight_dtype, DType::NVFP4)
            && hs % 128 == 0
            && is % 128 == 0
            && hs <= 4096
            && std::env::var("SMALLTIDE_MOE_NATIVE_ROWS").map_or(false, |v| v.trim() == "1")
        {
            let sc = self.native_moe_scratch(rows, hs, is, stream)?;
            let (mut xq, mut xs, mut xo, mut mq, mut ms, mut mo) = (
                self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
            );
            let (mut pm, mut pt, mut px, mut pp, mut no_route) = (self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, 0u64);
            let (mut st, mut hh, mut ii, mut gc, mut uc) = (mp.expert_stride_bytes as u64, hs as u32, is as u32, 4.0f32, 25.0f32);
            let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
            let mut qa = [arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut px), arg(&mut hh), arg(&mut hh)];
            self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(hs), &mut qa, stream, "nvfp4_quant_rows")?;
            let mut a13 = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut st), arg(&mut hh), arg(&mut ii), arg(&mut gc), arg(&mut uc)];
            self.launch(self.kernels.moe_w13_nvf4, (n_work, (2 * is / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut a13, stream, "moe_w13_nvf4")?;
            let mut qm = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut ii), arg(&mut ii)];
            self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(is), &mut qm, stream, "nvfp4_quant_rows")?;
            let mut a2 = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut no_route), arg(&mut st), arg(&mut hh), arg(&mut ii)];
            return self.launch(self.kernels.moe_w2_nvf4, (n_work, (hs / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut a2, stream, "moe_w2_nvf4");
        }
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args, stream, "moe_w2_grouped_wmma2")
    }

    fn router_topk8_and_moe_rows_grouped(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        bias: Option<DeviceBuf>,
        route_scale: f32,
        row_stride_words: usize,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 64 || mp.hidden_size % 4 != 0 || self.kernels.router_topk8_group_rows.is_none()
            || std::env::var("SMALLTIDE_FUSE_ROUTER_GROUP").map_or(false, |v| v.trim() == "0")
        {
            self.router_topk8_rows(route, logits, bias, route_scale, rows, row_stride_words, stream)?;
            return self.moe_rows_grouped(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, mp, stream);
        }
        let (mut w, mut pr, mut rt, mut lg, mut bi) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.opt_dev_ptr(bias)?,
        );
        let (mut rs, mut rsw, mut stb, mut nr) = (route_scale, row_stride_words as u32, self.dev_ptr(slot_table)?, rows as u32);
        let (mut xo, mut xi, mut hh) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, mp.hidden_size as u32);
        let mut gargs = [
            arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut lg), arg(&mut bi),
            arg(&mut rs), arg(&mut rsw), arg(&mut stb), arg(&mut nr),
            arg(&mut xo), arg(&mut xi), arg(&mut hh),
        ];
        self.launch(self.kernels.router_topk8_group_rows, (nr + 1, 1, 1), 512, &mut gargs, stream, "router_topk8_group_rows")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 160u32 };
        let (hs, is) = (mp.hidden_size, mp.intermediate_size);
        let native_min: usize = std::env::var("SMALLTIDE_MOE_NATIVE_ROWS_MIN")
            .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(usize::MAX);
        let use_native_rows = std::env::var("SMALLTIDE_MOE_NATIVE_ROWS").map_or(false, |v| v.trim() == "1")
            || rows >= native_min;
        if self.moe_native_on
            && matches!(mp.weight_dtype, DType::NVFP4)
            && hs % 128 == 0
            && is % 128 == 0
            && hs <= 4096
            && use_native_rows
        {
            let sc = self.native_moe_scratch(rows, hs, is, stream)?;
            let (mut xq, mut xs, mut xo2, mut mq, mut ms, mut mo) = (
                self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
            );
            let (mut pm, mut pt, mut px, mut pp, mut no_route) = (self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, 0u64);
            let (mut st, mut h2, mut i2, mut gc, mut uc) = (mp.expert_stride_bytes as u64, hs as u32, is as u32, 4.0f32, 25.0f32);
            let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
            let mut qa = [arg(&mut xq), arg(&mut xs), arg(&mut xo2), arg(&mut px), arg(&mut h2), arg(&mut h2)];
            self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(hs), &mut qa, stream, "nvfp4_quant_rows")?;
            let mut a13 = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo2), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut st), arg(&mut h2), arg(&mut i2), arg(&mut gc), arg(&mut uc)];
            self.launch(self.kernels.moe_w13_nvf4, (n_work, (2 * is / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut a13, stream, "moe_w13_nvf4")?;
            let mut qm = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut i2), arg(&mut i2)];
            self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(is), &mut qm, stream, "nvfp4_quant_rows")?;
            let mut a2 = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut no_route), arg(&mut st), arg(&mut h2), arg(&mut i2)];
            return self.launch(self.kernels.moe_w2_nvf4, (n_work, (hs / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, &mut a2, stream, "moe_w2_nvf4");
        }
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args, stream, "moe_w2_grouped_wmma2")
    }

    fn moe_post_rows(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut h) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut h)];
        self.launch(self.kernels.moe_post_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "moe_post_rows")
    }

    fn moe_post_sconv_rows(&self, cur: DeviceBuf, ffn_inp: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, state: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) = (
            self.dev_ptr(cur)?, self.dev_ptr(ffn_inp)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?,
            self.dev_ptr(route)?, self.dev_ptr(state)?, self.dev_ptr(weight)?, self.opt_dev_ptr(hist)?,
        );
        let (mut hd, mut r) = (hidden as u32, rows as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut hh), arg(&mut hd), arg(&mut r)];
        self.launch(self.kernels.moe_post_sconv_rows, (hd.div_ceil(256), 1, 1), 256, &mut args, stream, "moe_post_sconv_rows")
    }

    fn sconv_k4_rows_multi(
        &self,
        weight: DeviceBuf,
        dim: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || dim % 4 != 0 || self.kernels.sconv_k4_rows_multi.is_none()
            || std::env::var("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(out, state, x, hist, rows) in items {
                self.sconv_k4_rows_hist(out, state, x, weight, None, dim, 0, rows, 0, hist, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        struct SconvMultiArgs {
            weight: CuDevicePtr,
            out: [CuDevicePtr; 8],
            state: [CuDevicePtr; 8],
            x: [CuDevicePtr; 8],
            hist: [CuDevicePtr; 8],
            rows: [u32; 8],
            dim: u32,
            n_slices: u32,
        }
        let w_ptr = self.dev_ptr(weight)?;
        for chunk in items.chunks(8) {
            let mut a = SconvMultiArgs {
                weight: w_ptr, out: [0; 8], state: [0; 8], x: [0; 8], hist: [0; 8],
                rows: [0; 8], dim: dim as u32, n_slices: chunk.len() as u32,
            };
            for (i, &(out, state, x, hist, rows)) in chunk.iter().enumerate() {
                a.out[i] = self.dev_ptr(out)?;
                a.state[i] = self.dev_ptr(state)?;
                a.x[i] = self.dev_ptr(x)?;
                a.hist[i] = self.opt_dev_ptr(hist)?;
                a.rows[i] = rows as u32;
            }
            let gx = ((dim as u32) / 4).div_ceil(64);
            let mut args = [arg(&mut a)];
            self.launch(self.kernels.sconv_k4_rows_multi, (gx, 1, chunk.len() as u32), 64, &mut args, stream, "sconv_k4_rows_multi")?;
        }
        Ok(())
    }

    fn moe_post_sconv_rows_multi(
        &self,
        slot_table: DeviceBuf,
        weight: DeviceBuf,
        hidden: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || hidden % 4 != 0 || self.kernels.moe_post_sconv_rows_multi.is_none()
            || std::env::var("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(cur, ffn_inp, tmp, route, state, hist, rows) in items {
                self.moe_post_sconv_rows(cur, ffn_inp, tmp, slot_table, route, state, weight, hist, hidden, rows, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        struct MoePostMultiArgs {
            slot_table: CuDevicePtr,
            weight: CuDevicePtr,
            cur: [CuDevicePtr; 8],
            ffn_inp: [CuDevicePtr; 8],
            tmp: [CuDevicePtr; 8],
            route: [CuDevicePtr; 8],
            state: [CuDevicePtr; 8],
            hist: [CuDevicePtr; 8],
            rows: [u32; 8],
            hidden: u32,
            n_slices: u32,
        }
        let (st_ptr, w_ptr) = (self.dev_ptr(slot_table)?, self.dev_ptr(weight)?);
        for chunk in items.chunks(8) {
            let mut a = MoePostMultiArgs {
                slot_table: st_ptr, weight: w_ptr,
                cur: [0; 8], ffn_inp: [0; 8], tmp: [0; 8], route: [0; 8], state: [0; 8], hist: [0; 8],
                rows: [0; 8], hidden: hidden as u32, n_slices: chunk.len() as u32,
            };
            for (i, &(cur, ffn_inp, tmp, route, state, hist, rows)) in chunk.iter().enumerate() {
                a.cur[i] = self.dev_ptr(cur)?;
                a.ffn_inp[i] = self.dev_ptr(ffn_inp)?;
                a.tmp[i] = self.dev_ptr(tmp)?;
                a.route[i] = self.dev_ptr(route)?;
                a.state[i] = self.dev_ptr(state)?;
                a.hist[i] = self.opt_dev_ptr(hist)?;
                a.rows[i] = rows as u32;
            }
            let gx = ((hidden as u32) / 4).div_ceil(64);
            let mut args = [arg(&mut a)];
            self.launch(self.kernels.moe_post_sconv_rows_multi, (gx, 1, chunk.len() as u32), 64, &mut args, stream, "moe_post_sconv_rows_multi")?;
        }
        Ok(())
    }

    fn attn_prep_rows_multi(
        &self,
        items: &[(AttnPrepParams, Option<(DeviceBuf, DeviceBuf)>, usize, usize)],
        is_local: bool,
        tau: Option<(f32, f32)>,
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || self.kernels.attn_prep_rows_multi.is_none()
            || std::env::var("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(p, hist, pos0, rows) in items {
                self.attn_prep_rows(p, hist, pos0, is_local, rows, tau, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct AttnPrepSlice {
            page_table: CuDevicePtr,
            q: CuDevicePtr,
            r: CuDevicePtr,
            k_raw: CuDevicePtr,
            v_raw: CuDevicePtr,
            k_dyn: CuDevicePtr,
            v_dyn: CuDevicePtr,
            sconv_k: CuDevicePtr,
            sconv_v: CuDevicePtr,
            rel_table: CuDevicePtr,
            k_cache: CuDevicePtr,
            k_scales: CuDevicePtr,
            v_cache: CuDevicePtr,
            v_scales: CuDevicePtr,
            hist_k: CuDevicePtr,
            hist_v: CuDevicePtr,
            max_seq: u32,
            pos0: u32,
            rows: u32,
            _pad: u32,
        }
        #[repr(C)]
        struct AttnPrepMultiArgs {
            k_w: CuDevicePtr,
            v_w: CuDevicePtr,
            q_scale: CuDevicePtr,
            r_scale: CuDevicePtr,
            rel_proj: CuDevicePtr,
            n_q: u32,
            n_kv: u32,
            rel_extent: u32,
            qk_thr: f32,
            rel_thr: f32,
            eps: f32,
            is_local: u32,
            v_q4: u32,
            tau_alpha: f32,
            tau_floor: f32,
            n_slices: u32,
            sl: [AttnPrepSlice; 8],
        }
        let (ta, tf) = tau.unwrap_or((0.0, 1.0));
        let p0 = items[0].0;
        for chunk in items.chunks(8) {
            let mut m = AttnPrepMultiArgs {
                k_w: self.dev_ptr(p0.k_w)?,
                v_w: self.dev_ptr(p0.v_w)?,
                q_scale: self.dev_ptr(p0.q_scale)?,
                r_scale: self.dev_ptr(p0.r_scale)?,
                rel_proj: self.dev_ptr(p0.rel_proj)?,
                n_q: p0.n_q_heads as u32,
                n_kv: p0.n_kv_heads as u32,
                rel_extent: p0.rel_extent as u32,
                qk_thr: p0.qk_threshold,
                rel_thr: p0.rel_threshold,
                eps: p0.eps,
                is_local: is_local as u32,
                v_q4: p0.v_q4 as u32,
                tau_alpha: ta,
                tau_floor: tf,
                n_slices: chunk.len() as u32,
                sl: [AttnPrepSlice::default(); 8],
            };
            let mut max_rows = 0usize;
            for (i, &(pp, hist, pos0, rows)) in chunk.iter().enumerate() {
                max_rows = max_rows.max(rows);
                m.sl[i] = AttnPrepSlice {
                    page_table: self.opt_dev_ptr(pp.page_table)?,
                    q: self.dev_ptr(pp.q)?,
                    r: self.dev_ptr(pp.r)?,
                    k_raw: self.dev_ptr(pp.k_raw)?,
                    v_raw: self.dev_ptr(pp.v_raw)?,
                    k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
                    v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
                    sconv_k: self.dev_ptr(pp.sconv_k)?,
                    sconv_v: self.dev_ptr(pp.sconv_v)?,
                    rel_table: self.dev_ptr(pp.rel_table)?,
                    k_cache: self.dev_ptr(pp.k_cache)?,
                    k_scales: self.dev_ptr(pp.k_scales)?,
                    v_cache: self.dev_ptr(pp.v_cache)?,
                    v_scales: self.dev_ptr(pp.v_scales)?,
                    hist_k: match hist { Some((k, _)) => self.dev_ptr(k)?, None => 0 },
                    hist_v: match hist { Some((_, v)) => self.dev_ptr(v)?, None => 0 },
                    max_seq: pp.max_seq as u32,
                    pos0: pos0 as u32,
                    rows: rows as u32,
                    _pad: 0,
                };
            }
            let blocks = (p0.n_kv_heads + 2 * p0.n_q_heads * max_rows) as u32;
            let mut args = [arg(&mut m)];
            self.launch(self.kernels.attn_prep_rows_multi, (blocks, chunk.len() as u32, 1), 128, &mut args, stream, "attn_prep_rows_multi")?;
        }
        Ok(())
    }

    fn attn_prefill_fp8_split_multi(
        &self,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, Option<DeviceBuf>, PrefillAttnParams, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1
            || self.kernels.attn_prefill_wmma_split_multi.is_none()
            || self.kernels.attn_prefill_wmma_reduce_multi.is_none()
            || std::env::var_os("SMALLTIDE_ATTN_NOSPLIT").is_some()
            || std::env::var("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(out, q, kc, ks, vc, vs, rt, sk, pp, _) in items {
                self.attn_prefill_fp8_split(out, part_o, part_m, part_l, q, kc, ks, vc, vs, rt, sk, pp, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct AttnSplitSlice {
            out: CuDevicePtr,
            q: CuDevicePtr,
            k_cache: CuDevicePtr,
            k_scales: CuDevicePtr,
            v_cache: CuDevicePtr,
            v_scales: CuDevicePtr,
            rel_table: CuDevicePtr,
            sinks: CuDevicePtr,
            page_table: CuDevicePtr,
            max_seq: u32,
            pos0: u32,
            rows: u32,
            row_off: u32,
        }
        #[repr(C)]
        struct AttnSplitMultiArgs {
            part_o: CuDevicePtr,
            part_m: CuDevicePtr,
            part_l: CuDevicePtr,
            n_q_heads: u32,
            n_kv_heads: u32,
            window: u32,
            rel_extent: u32,
            inv_sqrt_d: f32,
            num_splits: u32,
            v_q4: u32,
            n_slices: u32,
            _pad: u32,
            sl: [AttnSplitSlice; 8],
        }
        let per_split: usize = std::env::var("SMALLTIDE_ATTN_SPLIT_TILES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).max(1);
        let (po, pm, pl) = (self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let pp0 = items[0].8;
        let g = pp0.n_q_heads / pp0.n_kv_heads;
        for chunk in items.chunks(8) {
            let mut max_tiles = 1usize;
            let mut max_rows = 0usize;
            for &(_, _, _, _, _, _, _, _, pp, _) in chunk {
                let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
                let key_lo = lo0 & !15;
                let key_hi = pp.pos0 + pp.rows.saturating_sub(1);
                let n_tiles = (key_hi.saturating_sub(key_lo)) / 16 + 1;
                max_tiles = max_tiles.max(n_tiles);
                max_rows = max_rows.max(pp.rows);
            }
            // Cap splits when many lanes run together so the 188 SMs stay saturated without excessive reduce overhead.
            let num_splits = (max_tiles / per_split).clamp(1, 16) as u32;
            let mut a = AttnSplitMultiArgs {
                part_o: po, part_m: pm, part_l: pl,
                n_q_heads: pp0.n_q_heads as u32,
                n_kv_heads: pp0.n_kv_heads as u32,
                window: pp0.window as u32,
                rel_extent: pp0.rel_extent as u32,
                inv_sqrt_d: pp0.inv_sqrt_d,
                num_splits,
                v_q4: pp0.v_q4 as u32,
                n_slices: chunk.len() as u32,
                _pad: 0,
                sl: [AttnSplitSlice::default(); 8],
            };
            for (i, &(out, q, kc, ks, vc, vs, rt, sk, pp, row_off)) in chunk.iter().enumerate() {
                a.sl[i] = AttnSplitSlice {
                    out: self.dev_ptr(out)?,
                    q: self.dev_ptr(q)?,
                    k_cache: self.dev_ptr(kc)?,
                    k_scales: self.dev_ptr(ks)?,
                    v_cache: self.dev_ptr(vc)?,
                    v_scales: self.dev_ptr(vs)?,
                    rel_table: self.opt_dev_ptr(rt)?,
                    sinks: self.opt_dev_ptr(sk)?,
                    page_table: self.opt_dev_ptr(pp.page_table)?,
                    max_seq: pp.max_seq as u32,
                    pos0: pp.pos0 as u32,
                    rows: pp.rows as u32,
                    row_off: row_off as u32,
                };
            }
            let max_q_blks = (max_rows * g).div_ceil(16) as u32;
            let mut args1 = [arg(&mut a)];
            self.launch(
                self.kernels.attn_prefill_wmma_split_multi,
                (pp0.n_kv_heads as u32, max_q_blks, num_splits * chunk.len() as u32),
                128,
                &mut args1,
                stream,
                "attn_prefill_wmma_split_multi",
            )?;
            let mut args2 = [arg(&mut a)];
            self.launch(
                self.kernels.attn_prefill_wmma_reduce_multi,
                (pp0.n_q_heads as u32, max_rows as u32, chunk.len() as u32),
                32,
                &mut args2,
                stream,
                "attn_prefill_wmma_reduce_multi",
            )?;
        }
        Ok(())
    }

    fn mix_rows(&self, pp: MixRowsParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: CuDevicePtr, add_src: CuDevicePtr, residual: CuDevicePtr, blocks: CuDevicePtr,
            copy_out: CuDevicePtr, queries: CuDevicePtr, mix_out: CuDevicePtr,
            norm_w0: CuDevicePtr, norm_w1: CuDevicePtr, norm_w2: CuDevicePtr, norm_out: CuDevicePtr,
            nb: u32, boundary: u32, nq: u32, hidden: u32, rows: u32, eps: f32,
        }
        if pp.hidden > 3072 || pp.hidden % 4 != 0 || pp.nq == 0 || pp.nq > 3 || pp.nb + (pp.boundary as usize) > 8 || pp.rows == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "mix_rows: unsupported shape".into() });
        }
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?, add_src: self.opt_dev_ptr(pp.add_src)?, residual: self.opt_dev_ptr(pp.residual)?,
            blocks: self.opt_dev_ptr(pp.blocks)?, copy_out: self.opt_dev_ptr(pp.copy_out)?, queries: self.opt_dev_ptr(pp.queries)?,
            mix_out: self.opt_dev_ptr(pp.mix_out)?, norm_w0: self.opt_dev_ptr(pp.norm_w[0])?, norm_w1: self.opt_dev_ptr(pp.norm_w[1])?,
            norm_w2: self.opt_dev_ptr(pp.norm_w[2])?, norm_out: self.opt_dev_ptr(pp.norm_out)?,
            nb: pp.nb as u32, boundary: pp.boundary as u32, nq: pp.nq as u32, hidden: pp.hidden as u32, rows: pp.rows as u32, eps: pp.eps,
        };
        let mut args = [arg(&mut a)];
        let threads = ((pp.hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.mix_rows, (pp.rows as u32, 1, 1), threads.clamp(32, 256), &mut args, stream, "mix_rows")
    }

    fn ctrl_prep_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 || hidden > 3072 || hidden % 4 != 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "ctrl_prep_multi: 1..=4 items".into() });
        }
        for (i, &(o, c, m)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
        }
        let mut args = [arg(&mut a)];
        let threads = ((hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.ctrl_prep_multi, (2, rows as u32, items.len() as u32), threads.clamp(32, 256), &mut args, stream, "ctrl_prep_multi")
    }

    fn ctrl_apply_norm_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 || hidden > 3072 || hidden % 4 != 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "ctrl_apply_norm_multi: bad shape".into() });
        }
        for (i, &(o, c, m, g, f, n)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
            a.gain[i] = self.dev_ptr(g)?;
            a.forget[i] = self.dev_ptr(f)?;
            if let Some((w, no)) = n {
                a.norm_w[i] = self.dev_ptr(w)?;
                a.norm_out[i] = self.dev_ptr(no)?;
            }
        }
        let mut args = [arg(&mut a)];
        let threads = ((hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.ctrl_apply_norm_multi, (rows as u32, items.len() as u32, 1), threads.clamp(32, 256), &mut args, stream, "ctrl_apply_norm_multi")
    }

    fn vit_gemm_bf16(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut mm, mut nn, mut kk) = (m as u32, n as u32, k as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut mm), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.vit_gemm_bf16, (nn.div_ceil(64), mm.div_ceil(128), 1), 256, &mut args, stream, "vit_gemm_bf16")
    }

    fn vit_epilogue(&self, out: DeviceBuf, y: DeviceBuf, bias: Option<DeviceBuf>, gamma: Option<DeviceBuf>, residual: Option<DeviceBuf>, m: usize, n: usize, gelu: bool, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(y)?, self.opt_dev_ptr(bias)?, self.opt_dev_ptr(gamma)?, self.opt_dev_ptr(residual)?);
        let (mut mm, mut nn, mut g) = (m as u32, n as u32, gelu as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut mm), arg(&mut nn), arg(&mut g)];
        self.launch(self.kernels.vit_epilogue, (nn.div_ceil(256), mm, 1), 256, &mut args, stream, "vit_epilogue")
    }

    fn vit_ln(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, b: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut a, mut bb, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w)?, self.dev_ptr(b)?);
        let (mut r, mut nn, mut e) = (rows as u32, n as u32, eps);
        let mut args = [arg(&mut a), arg(&mut bb), arg(&mut c), arg(&mut d), arg(&mut r), arg(&mut nn), arg(&mut e)];
        self.launch(self.kernels.vit_ln, (r, 1, 1), 256, &mut args, stream, "vit_ln")
    }

    fn vit_rope(&self, qkv: DeviceBuf, rows: usize, heads: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut r), arg(&mut h), arg(&mut c), arg(&mut d)];
        self.launch(self.kernels.vit_rope, (r, 1, 1), 256, &mut args, stream, "vit_rope")
    }

    fn vit_attn(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.vit_attn, (r.div_ceil(64), h, 1), 64, &mut args, stream, "vit_attn")
    }

    fn dspark_mix_rms(&self, out: DeviceBuf, taps: DeviceBuf, tap_stride: usize, alpha: [f32; 4], w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut t, mut ts, mut a0, mut a1, mut a2, mut a3, mut ww, mut dd, mut e) = (
            self.dev_ptr(out)?, self.dev_ptr(taps)?, tap_stride as u32, alpha[0], alpha[1], alpha[2], alpha[3],
            self.dev_ptr(w)?, d as u32, eps,
        );
        let mut args = [arg(&mut o), arg(&mut t), arg(&mut ts), arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3), arg(&mut ww), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.dspark_mix_rms, (rows as u32, 1, 1), 1024, &mut args, stream, "dspark_mix_rms")
    }

    fn dspark_head_norm_rope(&self, x: DeviceBuf, w: DeviceBuf, nh: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> {
        let (mut xx, mut ww, mut n, mut p0, mut lt, mut e) = (self.dev_ptr(x)?, self.dev_ptr(w)?, nh as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [arg(&mut xx), arg(&mut ww), arg(&mut n), arg(&mut p0), arg(&mut lt), arg(&mut e)];
        self.launch(self.kernels.dspark_head_norm_rope, (nh as u32, rows as u32, 1), 64, &mut args, stream, "dspark_head_norm_rope")
    }

    fn dspark_ctx_store(&self, kc: DeviceBuf, vc: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, dim: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut p0, mut rg, mut dm) = (self.dev_ptr(kc)?, self.dev_ptr(vc)?, self.dev_ptr(k)?, self.dev_ptr(v)?, pos0 as u32, ring as u32, dim as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut p0), arg(&mut rg), arg(&mut dm)];
        self.launch(self.kernels.dspark_ctx_store, (rows as u32, 1, 1), 256, &mut args, stream, "dspark_ctx_store")
    }

    fn dspark_attn(&self, out: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, vc: DeviceBuf, rows: usize, pp: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, stream: Stream) -> Result<()> {
        let (mut o, mut qq, mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?, self.dev_ptr(vc)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut sc) = (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, scale);
        let mut args = [arg(&mut o), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut pv), arg(&mut lv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut sc)];
        self.launch(self.kernels.dspark_attn, (nh as u32, rows as u32, 1), 256, &mut args, stream, "dspark_attn")
    }

    fn dspark_markov_step(&self, z: DeviceBuf, raw: DeviceBuf, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, step: usize, anchor: u32, h: DeviceBuf, frnn: DeviceBuf, rnn_w: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold16: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, r: usize, d: usize, v: usize, cap: f32, stream: Stream) -> Result<()> {
        let (mut zz, mut st, mut w1p, mut dr, mut sp, mut an, mut hh, mut fr, mut rr, mut dd) = (
            self.dev_ptr(z)?, self.dev_ptr(state)?, self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor,
            self.dev_ptr(h)?, self.dev_ptr(frnn)?, r as u32, d as u32,
        );
        let nz = (2 * r + 2 * d) as u32;
        let mut args = [arg(&mut zz), arg(&mut st), arg(&mut w1p), arg(&mut dr), arg(&mut sp), arg(&mut an), arg(&mut hh), arg(&mut fr), arg(&mut rr), arg(&mut dd)];
        self.launch(self.kernels.dspark_z, (nz.div_ceil(256), 1, 1), 256, &mut args, stream, "dspark_z")?;
        self.gemv_f32(raw, z, rnn_w, 3 * r, 2 * r + 2 * d, stream)?;
        let (mut st2, mut la, mut rw, mut rb, mut r2) = (self.dev_ptr(state)?, self.dev_ptr(latent)?, self.dev_ptr(raw)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [arg(&mut st2), arg(&mut la), arg(&mut rw), arg(&mut rb), arg(&mut r2)];
        self.launch(self.kernels.dspark_cell, ((r as u32).div_ceil(256), 1, 1), 256, &mut args, stream, "dspark_cell")?;
        let nparts = (v as u32).div_ceil(256);
        let (mut pm, mut pi, mut bs, mut fb, mut f16p, mut la2, mut vv, mut r3, mut cp) = (
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(base)?, self.dev_ptr(fold_b)?,
            self.dev_ptr(fold16)?, self.dev_ptr(latent)?, v as u32, r as u32, cap,
        );
        let mut args = [arg(&mut pm), arg(&mut pi), arg(&mut bs), arg(&mut fb), arg(&mut f16p), arg(&mut la2), arg(&mut vv), arg(&mut r3), arg(&mut cp)];
        self.launch(self.kernels.dspark_logits_argmax, (nparts, 1, 1), 256, &mut args, stream, "dspark_logits_argmax")?;
        let (mut dr2, mut sp2, mut pm2, mut pi2, mut np) = (self.dev_ptr(drafts)?, step as u32, self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, nparts);
        let mut args = [arg(&mut dr2), arg(&mut sp2), arg(&mut pm2), arg(&mut pi2), arg(&mut np)];
        self.launch(self.kernels.dspark_argmax_final, (1, 1, 1), 1024, &mut args, stream, "dspark_argmax_final")
    }

    fn dspark_quant_fold_fp8(&self, dst: DeviceBuf, scales: DeviceBuf, src: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut d, mut sc, mut s, mut vv, mut vp) = (self.dev_ptr(dst)?, self.dev_ptr(scales)?, self.dev_ptr(src)?, v as u32, v_pad as u32);
        let mut args = [arg(&mut d), arg(&mut sc), arg(&mut s), arg(&mut vv), arg(&mut vp)];
        self.launch(self.kernels.dspark_quant_fold_fp8, (r as u32, 1, 1), 1024, &mut args, stream, "dspark_quant_fold_fp8")
    }

    fn dspark_markov_step_fast(&self, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, margins: DeviceBuf, step: usize, anchor: u32, w_dyn: DeviceBuf, frnn_proj: DeviceBuf, hb_proj: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold_fp8: DeviceBuf, fold_scales: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, pmax2: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut st, mut la, mut w1p, mut dr, mut sp, mut an) = (self.dev_ptr(state)?, self.dev_ptr(latent)?, self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor);
        let (mut wd, mut fp, mut hp, mut rb, mut rr) = (self.dev_ptr(w_dyn)?, self.dev_ptr(frnn_proj)?, self.dev_ptr(hb_proj)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [arg(&mut st), arg(&mut la), arg(&mut w1p), arg(&mut dr), arg(&mut sp), arg(&mut an), arg(&mut wd), arg(&mut fp), arg(&mut hp), arg(&mut rb), arg(&mut rr)];
        self.launch(self.kernels.dspark_rnn_step, (rr.div_ceil(8), 1, 1), 256, &mut args, stream, "dspark_rnn_step")?;

        let nparts = (v as u32).div_ceil(1024);
        let (mut pm, mut pi, mut pm2, mut bs, mut fb, mut ff, mut fs, mut la2, mut vv, mut vp, mut r2) = (
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(pmax2)?, self.dev_ptr(base)?,
            self.dev_ptr(fold_b)?, self.dev_ptr(fold_fp8)?, self.dev_ptr(fold_scales)?,
            self.dev_ptr(latent)?, v as u32, v_pad as u32, r as u32,
        );
        let mut args = [arg(&mut pm), arg(&mut pi), arg(&mut pm2), arg(&mut bs), arg(&mut fb), arg(&mut ff), arg(&mut fs), arg(&mut la2), arg(&mut vv), arg(&mut vp), arg(&mut r2)];
        self.launch(self.kernels.dspark_logits_argmax_fp8, (nparts, 1, 1), 256, &mut args, stream, "dspark_logits_argmax_fp8")?;

        let (mut dr2, mut mg, mut sp2, mut pm_b, mut pi_b, mut pm2_b, mut np) = (self.dev_ptr(drafts)?, self.dev_ptr(margins)?, step as u32, pm, pi, pm2, nparts);
        let mut args = [arg(&mut dr2), arg(&mut mg), arg(&mut sp2), arg(&mut pm_b), arg(&mut pi_b), arg(&mut pm2_b), arg(&mut np)];
        self.launch(self.kernels.dspark_argmax_final_margin, (1, 1, 1), 256, &mut args, stream, "dspark_argmax_final_margin")
    }

    fn argmax_rows(&self, out: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "argmax_rows")
    }

    fn argmax_rows_fast(&self, out: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (self.dev_ptr(scratch.slice(0, pbytes))?, self.dev_ptr(scratch.slice(pbytes, pbytes))?, self.dev_ptr(x)?, n as u32);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "argmax_rows_part")?;
        let (mut oo, mut pv2, mut pi2, mut np) = (self.dev_ptr(out)?, pv, pi, PARTS);
        let mut args2 = [arg(&mut oo), arg(&mut pv2), arg(&mut pi2), arg(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce, (rows as u32, 1, 1), 32, &mut args2, stream, "argmax_rows_reduce")
    }

    fn logits_filter_rows(&self, out_idx: DeviceBuf, out_val: DeviceBuf, counts: DeviceBuf, row_max: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, margin: f32, cap: usize, stream: Stream) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (self.dev_ptr(scratch.slice(0, pbytes))?, self.dev_ptr(scratch.slice(pbytes, pbytes))?, self.dev_ptr(x)?, n as u32);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "argmax_rows_part")?;
        let (mut rm, mut cnt, mut pv2, mut np) = (self.dev_ptr(row_max)?, self.dev_ptr(counts)?, pv, PARTS);
        let mut args2 = [arg(&mut rm), arg(&mut cnt), arg(&mut pv2), arg(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce_max, (rows as u32, 1, 1), 32, &mut args2, stream, "argmax_rows_reduce_max")?;
        let (mut oi, mut ov, mut cnt2, mut rm2, mut xx2, mut nn2, mut mg, mut cp) = (self.dev_ptr(out_idx)?, self.dev_ptr(out_val)?, cnt, rm, xx, n as u32, margin, cap as u32);
        let mut args3 = [arg(&mut oi), arg(&mut ov), arg(&mut cnt2), arg(&mut rm2), arg(&mut xx2), arg(&mut nn2), arg(&mut mg), arg(&mut cp)];
        self.launch(self.kernels.logits_filter_rows, ((n as u32).div_ceil(1024), rows as u32, 1), 256, &mut args3, stream, "logits_filter_rows")
    }

    fn kv_store_fp8_rows(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, pos0: usize, rows: usize, is_local: bool, page_table: Option<DeviceBuf>, v_q4: bool, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut pt) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?,
            self.dev_ptr(k_in)?, self.dev_ptr(v_in)?, self.opt_dev_ptr(page_table)?,
        );
        let (mut nkv, mut ms, mut hd, mut p0, mut loc, mut vq4) = (n_kv_heads as u32, max_seq as u32, head_dim as u32, pos0 as u32, is_local as u32, v_q4 as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut hd), arg(&mut p0), arg(&mut loc), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.kv_store_fp8_rows, (nkv, rows as u32, 1), hd, &mut args, stream, "kv_store_fp8_rows")
    }

    fn attn_prefill_fp8(&self, out: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h, mut pt) = (
            self.dev_ptr(out)?, self.dev_ptr(q)?, self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?, self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sinks)?, self.opt_dev_ptr(pp.page_table)?,
        );
        let (mut nq, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.v_q4 as u32,
        );
        // Every kernel here but the staged ones reads the relative bias from its table. A caller that
        // passed only the factors would get attention with no bias at all (a null table means "this
        // layer has none"), so that is an error, not a silent fallback.
        let need_table = |kernel: &'static str| -> Result<()> {
            if pp.rel_factors.is_some() && rel_table.is_none() {
                return Err(SmallTideError::Backend { backend: "cuda", message: format!("{kernel}: relative bias given as factors, but this kernel needs the table") });
            }
            Ok(())
        };
        if std::env::var_os("SMALLTIDE_ATTN_SCALAR").is_none() && pp.n_q_heads % pp.n_kv_heads == 0 {
            let mut rows = pp.rows as u32;
            let nqv = rows * (nq / nkv);
            // The staged kernels (kernels/attn_staged_ops.cuh) compute the relative bias from its
            // factors; a pass that only has the table gets the older kernels.
            let rel = match (pp.rel_factors, rel_table) {
                (Some(f), _) if pp.d_rel == 16 => Some(Some(f)),
                (None, None) => Some(None),
                _ => None,
            };
            let staged = self.attn_staged_on() && rel.is_some();
            let (mut rel_r, mut rel16): (CuDevicePtr, CuDevicePtr) = match rel {
                Some(Some((r, proj))) if staged => (self.dev_ptr(r)?, self.rel16_table(proj, pp.rel_extent, stream)?),
                _ => (0, 0),
            };
            if let Some(vt) = pp.v_tiles {
                let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
                let (mut key_lo, mut key_hi) = ((lo0 & !15) as u32, (pp.pos0 + pp.rows - 1) as u32);
                let n_tiles = (key_hi - key_lo) / 16 + 1;
                let mut vtp = self.dev_ptr(vt)?;
                if staged {
                    // Staged tiles (kernels/attn_staged_ops.cuh, AS_WARPS = 8, two warps each): 128 query
                    // rows share each key tile, decoded once for the pass in fragment order.
                    // `SMALLTIDE_ATTN_STAGED=0` keeps the 16-row kernel.
                    let mut kargs = [arg(&mut vtp), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut key_lo), arg(&mut key_hi), arg(&mut pt), arg(&mut vq4)];
                    self.launch(self.kernels.kv_tiles_frag, (nkv, n_tiles, 1), 544, &mut kargs, stream, "kv_tiles_frag")?;
                    let mut sargs = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut rel_r), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut vtp), arg(&mut rel16)];
                    return self.launch_shared(self.kernels.attn_prefill_staged, (nkv, nqv.div_ceil(128), 1), 512, ATTN_STAGED_DYN_SHARED as u32, &mut sargs, stream, "attn_prefill_staged");
                }
                need_table("attn_prefill_wmma_vt")?;
                let mut targs = [arg(&mut vtp), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut key_lo), arg(&mut key_hi), arg(&mut pt), arg(&mut vq4)];
                self.launch(self.kernels.kv_v_tiles_f16, (nkv, n_tiles, 1), 128, &mut targs, stream, "kv_v_tiles_f16")?;
                let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut vtp)];
                return self.launch(self.kernels.attn_prefill_wmma_vt, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "attn_prefill_wmma_vt");
            }
            // No V tiles (small chunks): the staged kernel decodes each tile's values itself, with
            // the same per-row arithmetic as the tiled one, so chunking does not change a prompt.
            if staged && !(pp.decode_rows && pp.rows <= 8) {
                let mut no_vt: CuDevicePtr = 0;
                let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut rel_r), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut no_vt), arg(&mut rel16)];
                return self.launch_shared(self.kernels.attn_prefill_staged_nv, (nkv, nqv.div_ceil(128), 1), 512, ATTN_STAGED_DYN_SHARED as u32, &mut args, stream, "attn_prefill_staged_nv");
            }
            need_table("attn_prefill_wmma")?;
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4)];
            return self.launch(self.kernels.attn_prefill_wmma, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "attn_prefill_wmma");
        }
        need_table("attn_prefill_fp8")?;
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.attn_prefill_fp8, (nkv, pp.rows as u32, 1), 128, &mut args, stream, "attn_prefill_fp8")
    }

    fn attn_prefill_fp8_split(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let g = pp.n_q_heads / pp.n_kv_heads;
        let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
        let key_lo = lo0 & !15;
        let key_hi = pp.pos0 + pp.rows.saturating_sub(1);
        let n_tiles = (key_hi.saturating_sub(key_lo)) / 16 + 1;
        let q_blks = (pp.rows * g).div_ceil(16);
        // Key tiles per split block. A block walks its tiles one after another (a memory round trip
        // and a chain of score mma each), so a few rows over a short context are bound by that
        // latency: measured on a draft-verify step of 5 rows, 8 / 4 / 2 / 1 tiles per split gave
        // 13.74 / 13.16 / 12.77 / 12.67 ms. The partial buffers hold 16 splits
        // (`SMALLTIDE_ATTN_SPLIT_TILES`).
        let per_split: usize = std::env::var("SMALLTIDE_ATTN_SPLIT_TILES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).max(1);
        let num_splits = (n_tiles / per_split).clamp(1, 16);
        // Prefill rows keep the staged kernel whatever their number, so a prompt reads the same
        // however it was cut into chunks (the split kernel folds a row's keys in another order).
        if pp.rows > 8 || num_splits <= 1 || std::env::var_os("SMALLTIDE_ATTN_NOSPLIT").is_some() || (!pp.decode_rows && self.attn_staged_on()) {
            return self.attn_prefill_fp8(out, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, pp, stream);
        }
        let (mut po, mut pm, mut pl) = (self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut kc, mut ks, mut vc, mut vs) = (self.dev_ptr(q)?, self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?);
        let (mut rt, mut pt) = (self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(pp.page_table)?);
        let (mut nqh, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut rr, mut ns, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.rows as u32, num_splits as u32, pp.v_q4 as u32,
        );
        let mut args1 = [arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs), arg(&mut rt), arg(&mut nqh), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rr), arg(&mut ns), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.attn_prefill_wmma_split, (nkv, q_blks as u32, ns), 128, &mut args1, stream, "attn_prefill_wmma_split")?;
        let (mut oo, mut po2, mut pm2, mut pl2, mut sk, mut nqh2, mut ns2) = (self.dev_ptr(out)?, po, pm, pl, self.opt_dev_ptr(sinks)?, pp.n_q_heads as u32, num_splits as u32);
        let mut args2 = [arg(&mut oo), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut sk), arg(&mut nqh2), arg(&mut ns2)];
        self.launch(self.kernels.attn_prefill_wmma_reduce, (nqh2, rr, 1), 32, &mut args2, stream, "attn_prefill_wmma_reduce")
    }

    fn dspark_ctx_store_fp8(&self, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, nkv: usize, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut kk, mut vv, mut pt) = (self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?, self.dev_ptr(k)?, self.dev_ptr(v)?, self.opt_dev_ptr(page_table)?);
        let (mut p0, mut rg, mut nk, mut vq4) = (pos0 as u32, ring as u32, nkv as u32, v_q4 as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut kk), arg(&mut vv), arg(&mut p0), arg(&mut rg), arg(&mut nk), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dspark_ctx_store_fp8, (rows as u32, nk, 1), 128, &mut args, stream, "dspark_ctx_store_fp8")
    }

    fn dspark_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let nctx = pp.saturating_sub(lo);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let num_splits = nctx.div_ceil(128).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds) = (self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) = (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32);
        let mut args = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut cs), arg(&mut d), arg(&mut ds), arg(&mut pv), arg(&mut lv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut ns), arg(&mut sc), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dspark_attn_fp8_split, (n2, ns, 1), 256, &mut args, stream, "dspark_attn_fp8_split")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [arg(&mut o2), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut n1b), arg(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "dspark_attn_reduce")?;
        }
        Ok(())
    }

    fn dspark_embed_prep(&self, res: DeviceBuf, xn: DeviceBuf, anchor_in: DeviceBuf, embed_norm: DeviceBuf, mask_embed: DeviceBuf, in_ln: DeviceBuf, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut ai, mut en, mut me, mut ln) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(anchor_in)?, self.dev_ptr(embed_norm)?, self.dev_ptr(mask_embed)?, self.dev_ptr(in_ln)?);
        let (mut dd, mut e) = (d as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut ai), arg(&mut en), arg(&mut me), arg(&mut ln), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.dspark_embed_prep, (8, 1, 1), 1024, &mut args, stream, "dspark_embed_prep")
    }

    fn add_rmsnorm_rows(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut ww, mut dd, mut e) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(tmp)?, self.dev_ptr(w)?, d as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut t), arg(&mut ww), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.add_rmsnorm_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "add_rmsnorm_rows")
    }

    fn dspark_qk_norm_rope(&self, q: DeviceBuf, k: DeviceBuf, qw: DeviceBuf, kw: DeviceBuf, hq: usize, hk: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> {
        let (mut qp, mut kp, mut qwp, mut kwp) = (self.dev_ptr(q)?, self.dev_ptr(k)?, self.dev_ptr(qw)?, self.dev_ptr(kw)?);
        let (mut nq, mut nk, mut p0, mut lt, mut e) = (hq as u32, hk as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [arg(&mut qp), arg(&mut kp), arg(&mut qwp), arg(&mut kwp), arg(&mut nq), arg(&mut nk), arg(&mut p0), arg(&mut lt), arg(&mut e)];
        self.launch(self.kernels.dspark_qk_norm_rope, (nq + nk, rows as u32, 1), 64, &mut args, stream, "dspark_qk_norm_rope")
    }

    fn dflash2_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, window: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let lo = pp.saturating_sub(window.saturating_sub(1));
        let nctx = pp.saturating_sub(lo);
        let num_splits = nctx.div_ceil(128).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds, mut pt) = (
            self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?,
            self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?, self.opt_dev_ptr(page_table)?,
        );
        let (mut pv, mut lv, mut wv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) = (
            pp as u32, lo as u32, window as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32,
        );
        let mut args = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut cs), arg(&mut d), arg(&mut ds), arg(&mut pv), arg(&mut lv), arg(&mut wv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut ns), arg(&mut sc), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dflash2_attn_fp8_split, (n2, ns, 1), 256, &mut args, stream, "dflash2_attn_fp8_split")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [arg(&mut o2), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut n1b), arg(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "dspark_attn_reduce")?;
        }
        Ok(())
    }

    fn dflash2_conv_prepare(&self, out: DeviceBuf, x: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, rows: usize, d: usize, group_size: usize, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut cc, mut bb) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?);
        let (mut dd, mut gs) = (d as u32, group_size as u32);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut cc), arg(&mut bb), arg(&mut dd), arg(&mut gs)];
        self.launch(self.kernels.dflash2_conv_prepare, (rows as u32, 1, 1), 256, &mut args, stream, "dflash2_conv_prepare")
    }

    fn dflash2_conv_finish_add_rmsnorm(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, group_size: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut cc, mut bb, mut ww) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(tmp)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?, self.dev_ptr(w)?);
        let (mut dd, mut gs, mut e) = (d as u32, group_size as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut t), arg(&mut cc), arg(&mut bb), arg(&mut ww), arg(&mut dd), arg(&mut gs), arg(&mut e)];
        self.launch(self.kernels.dflash2_conv_finish_add_rmsnorm, (rows as u32, 1, 1), 1024, &mut args, stream, "dflash2_conv_finish_add_rmsnorm")
    }

    fn topk16_rows(&self, out_val: DeviceBuf, out_idx: DeviceBuf, part_val: DeviceBuf, part_idx: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let num_blocks = n.div_ceil(4096).max(1) as u32;
        let (mut pv, mut pi, mut xx, mut nn, mut nb) = (self.dev_ptr(part_val)?, self.dev_ptr(part_idx)?, self.dev_ptr(x)?, n as u32, num_blocks);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn), arg(&mut nb)];
        self.launch(self.kernels.topk16_rows_part, (num_blocks, rows as u32, 1), 256, &mut args1, stream, "topk16_rows_part")?;
        let (mut ov, mut oi, mut pv2, mut pi2, mut nb2) = (self.dev_ptr(out_val)?, self.dev_ptr(out_idx)?, pv, pi, num_blocks);
        let mut args2 = [arg(&mut ov), arg(&mut oi), arg(&mut pv2), arg(&mut pi2), arg(&mut nb2)];
        self.launch(self.kernels.topk16_rows_reduce, (rows as u32, 1, 1), 256, &mut args2, stream, "topk16_rows_reduce")
    }

    fn router_topk8_rows(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>, route_scale: f32, rows: usize, row_stride_words: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(route)?, self.dev_ptr(logits)?, self.opt_dev_ptr(bias)?);
        let (mut rs, mut st) = (route_scale, row_stride_words as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut rs), arg(&mut st)];
        self.launch(self.kernels.router_topk8_rows, (rows as u32, 1, 1), 128, &mut args, stream, "router_topk8_rows")
    }

    fn loop_control_prep_rows(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut h, mut e) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, hidden as u32, eps);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut h), arg(&mut e)];
        let threads = if rows == 1 { 1024 } else { 256 };
        self.launch(self.kernels.loop_control_prep_rows_f32, (2, rows as u32, 1), threads, &mut args, stream, "loop_control_prep_rows_f32")
    }

    fn prefetch_weights(&self, bufs: &[DeviceBuf], stream: Stream) -> Result<()> {
        if !self.prefetch_on || self.kernels.prefetch.is_none() || bufs.is_empty() || bufs.len() > 8 {
            return Ok(());
        }
        #[repr(C)]
        struct PrefetchArgs {
            p: [CuDevicePtr; 8],
            units: [u32; 8],
            n: u32,
        }
        let mut a = PrefetchArgs { p: [0; 8], units: [0; 8], n: bufs.len() as u32 };
        let mut blocks = 0u32;
        for (i, bf) in bufs.iter().enumerate() {
            a.p[i] = self.dev_ptr(*bf)?;
            a.units[i] = (bf.size_bytes / 16) as u32;
            blocks += a.units[i].div_ceil(2048); // kernels/stream_ops.cuh PF_UNITS
        }
        if blocks == 0 {
            return Ok(());
        }
        let sink = {
            let mut g = self.prefetch_sink.lock().unwrap();
            if g.is_none() {
                *g = Some(self.alloc_device(256)?);
            }
            g.unwrap()
        };
        let mut sk = self.dev_ptr(sink)?;
        let mut args = [arg(&mut a), arg(&mut sk)];
        DETACH_NEXT.with(|d| d.set(true));
        let r = self.launch(self.kernels.prefetch, (blocks, 1, 1), 128, &mut args, stream, "prefetch");
        DETACH_NEXT.with(|d| d.set(false));
        r
    }

    fn attn_tile_bytes_per_key(&self) -> usize {
        // kernels/attn_staged_ops.cuh AS_TILE_UNITS * 16 bytes per 16 keys; the older kernel's V tiles are 256.
        if self.attn_staged_on() { 520 } else { 256 }
    }

    fn prefill_attn_inline_rel(&self, rows: usize, decode_rows: bool, d_rel: usize) -> bool {
        // Must name exactly the passes `attn_prefill_fp8` gives to a staged kernel: any other kernel
        // needs the table, so `SMALLTIDE_ATTN_SCALAR` (which bypasses them) turns this off too.
        self.attn_staged_on() && std::env::var_os("SMALLTIDE_ATTN_SCALAR").is_none() && d_rel == 16 && !(decode_rows && rows <= 8)
    }

    fn moe_grouped_item_pairs(&self, weight_dtype: DType) -> Option<usize> {
        (self.moe_native_on && matches!(weight_dtype, DType::NVFP4)).then_some(NVF4_ITEM_PAIRS)
    }

    fn moe_grouped(&self, out: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, reduce: bool, stream: Stream) -> Result<()> {
        if self.moe_native_on && matches!(gp.weight_dtype, DType::NVFP4) {
            if gp.n_work > 0 {
                self.moe_grouped_nvf4(mid, tmp, x, route, pool, desc, gp, stream)?;
            }
            if reduce {
                self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
            }
            return Ok(());
        }
        if gp.n_work > 0 {
            let work = desc.slice(0, gp.n_work * 16);
            let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
            let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?);
            let (mut st, mut h, mut i, mut gc, mut uc) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32, 4.0f32, 25.0f32);
            let wmma = std::env::var_os("SMALLTIDE_MOE_SCALAR").is_none();
            let v1 = std::env::var_os("SMALLTIDE_MOE_WMMA1").is_some();
            if wmma && !v1 {
                let n = (gp.rows * gp.hidden_size) as u32;
                let (mut xo, mut xi, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n);
                let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
                self.launch(self.kernels.f32_to_f16, (n.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_f16")?;
                let mut x16 = self.dev_ptr(out)?;
                let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
                let use_m64 = std::env::var_os("SMALLTIDE_MOE_M16").is_none();
                let (k_w13, n_w13, k_w2, n_w2) = if use_m64 {
                    (self.kernels.moe_w13_grouped_wmma_m64, "moe_w13_grouped_wmma_m64", self.kernels.moe_w2_grouped_wmma_m64, "moe_w2_grouped_wmma_m64")
                } else {
                    (self.kernels.moe_w13_grouped_wmma2, "moe_w13_grouped_wmma2", self.kernels.moe_w2_grouped_wmma2, "moe_w2_grouped_wmma2")
                };
                self.launch(k_w13, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, n_w13)?;
                let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
                let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
                self.launch(k_w2, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, n_w2)?;
                if reduce {
                    self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
                }
                return Ok(());
            }
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
            if wmma {
                self.launch(self.kernels.moe_w13_grouped_wmma, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "moe_w13_grouped_wmma")?;
            } else {
                self.launch(self.kernels.moe_w13_grouped, (gp.n_work as u32, i.div_ceil(64), 1), 256, &mut args, stream, "moe_w13_grouped")?;
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut st), arg(&mut h), arg(&mut i)];
            if wmma {
                self.launch(self.kernels.moe_w2_grouped_wmma, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, "moe_w2_grouped_wmma")?;
            } else {
                self.launch(self.kernels.moe_w2_grouped, (gp.n_work as u32, h.div_ceil(64), 1), 256, &mut args, stream, "moe_w2_grouped")?;
            }
        }
        if reduce {
            self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
        }
        Ok(())
    }

    fn moe_decode_experts(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        let (mut a, mut bx, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let k = mp.top_k as u32;
        let mut args = [arg(&mut a), arg(&mut bx), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        let v2 = std::env::var_os("SMALLTIDE_MOE_V3").is_none();
        if v2 {
            self.launch(self.kernels.moe_w13_decode, (i.div_ceil(8), k, 1), 256, &mut args, stream, "moe_w13_decode")?;
        } else {
            self.launch(self.kernels.moe_w13_decode3, (i.div_ceil(32), k, 1), 256, &mut args, stream, "moe_w13_decode3")?;
        }
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [arg(&mut a), arg(&mut bm), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i)];
        if v2 {
            self.launch(self.kernels.moe_w2_decode, (h.div_ceil(8), k, 1), 256, &mut args, stream, "moe_w2_decode")
        } else {
            self.launch(self.kernels.moe_w2_decode3, (h.div_ceil(32), k, 1), 256, &mut args, stream, "moe_w2_decode3")
        }
    }

    fn moe_decode_rows(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        if rows == 0 || rows > 8 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("moe_decode_rows: {rows} rows (1..=8)") });
        }
        let (mut a, mut bx, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?);
        let mut nr = rows as u32;
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let pairs = nr * 8;
        let mut args = [arg(&mut a), arg(&mut bx), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut nr), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_rows, (i.div_ceil(8), pairs, 1), 256, &mut args, stream, "moe_w13_rows")?;
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [arg(&mut a), arg(&mut bm), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut nr), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_rows, (h.div_ceil(8), pairs, 1), 256, &mut args, stream, "moe_w2_rows")
    }

    fn moe_decode_post(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, top_k: usize, sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>, hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut bt, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?);
        let (mut f, mut g, mut r) = match sconv {
            Some((state, w, residual)) => (self.dev_ptr(state)?, self.dev_ptr(w)?, self.dev_ptr(residual)?),
            None => (0u64, 0u64, 0u64),
        };
        let (mut k, mut h) = (top_k as u32, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut bt), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut k), arg(&mut f), arg(&mut g), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.moe_post_decode, (h.div_ceil(256), 1, 1), 256, &mut args, stream, "moe_post_decode")
    }

    fn attn_prep_decode(&self, pp: AttnPrepParams, stream: Stream) -> Result<()> {
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "attn_prep_decode: bad head counts".into() });
        }
        let mut a = self.attn_prep_args(pp)?;
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads) as u32;
        let mut args = [arg(&mut a)];
        self.launch(self.kernels.attn_prep_decode, (blocks, 1, 1), 128, &mut args, stream, "attn_prep_decode")
    }

    fn attn_prep_rows(&self, pp: AttnPrepParams, hist: Option<(DeviceBuf, DeviceBuf)>, pos0: usize, is_local: bool, rows: usize, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ExtC {
            hist_k: CuDevicePtr, hist_v: CuDevicePtr,
            pos0: u32, is_local: u32, rows: u32, tau_alpha: f32, tau_floor: f32,
        }
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "attn_prep_rows: bad head counts".into() });
        }
        let mut a = self.attn_prep_args(pp)?;
        let (ta, tf) = tau.unwrap_or((0.0, 1.0));
        let mut e = ExtC {
            hist_k: match hist { Some((k, _)) => self.dev_ptr(k)?, None => 0 },
            hist_v: match hist { Some((_, v)) => self.dev_ptr(v)?, None => 0 },
            pos0: pos0 as u32, is_local: is_local as u32, rows: rows as u32, tau_alpha: ta, tau_floor: tf,
        };
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads * rows) as u32;
        let mut args = [arg(&mut a), arg(&mut e)];
        self.launch(self.kernels.attn_prep_rows, (blocks, 1, 1), 128, &mut args, stream, "attn_prep_rows")
    }

    fn fused_mix_decode(&self, pp: FusedMixParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: CuDevicePtr, o_raw: CuDevicePtr, sconv_state: CuDevicePtr, sconv_w: CuDevicePtr,
            residual: CuDevicePtr, blocks: CuDevicePtr, copy_out: CuDevicePtr, queries: CuDevicePtr,
            mix_out: CuDevicePtr, norm_w0: CuDevicePtr, norm_w1: CuDevicePtr, norm_w2: CuDevicePtr,
            norm_out: CuDevicePtr, nb: u32, boundary: u32, nq: u32, hidden: u32, eps: f32,
        }
        if pp.hidden > 3 * 1024 || pp.nq == 0 || pp.nq > 3 || pp.nb + 1 >= 16 {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: format!("fused_mix_decode: unsupported hidden={} nq={} nb={}", pp.hidden, pp.nq, pp.nb),
            });
        }
        let (o_raw, st, w) = match pp.sconv {
            Some((x, st, w)) => (Some(x), Some(st), Some(w)),
            None => (None, None, None),
        };
        let nw = if pp.norm_w[0].is_some() { pp.norm_w } else { [None; 3] };
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?, o_raw: self.opt_dev_ptr(o_raw)?, sconv_state: self.opt_dev_ptr(st)?,
            sconv_w: self.opt_dev_ptr(w)?, residual: self.dev_ptr(pp.residual)?, blocks: self.dev_ptr(pp.blocks)?,
            copy_out: self.opt_dev_ptr(pp.copy_out)?, queries: self.opt_dev_ptr(pp.queries)?, mix_out: self.opt_dev_ptr(pp.mix_out)?,
            norm_w0: self.opt_dev_ptr(nw[0])?, norm_w1: self.opt_dev_ptr(nw[1])?, norm_w2: self.opt_dev_ptr(nw[2])?,
            norm_out: self.dev_ptr(pp.norm_out)?, nb: pp.nb as u32, boundary: pp.boundary as u32,
            nq: pp.nq as u32, hidden: pp.hidden as u32, eps: pp.eps,
        };
        let mut args = [arg(&mut a)];
        self.launch(self.kernels.fused_mix_decode, (1, 1, 1), 1024, &mut args, stream, "fused_mix_decode")
    }

    fn gemv_multi_rows(&self, segs: &[GemvSegment], rows: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("gemv_multi_rows: {rows} rows") });
        }
        let no_wmma = std::env::var_os("SMALLTIDE_NO_WMMA_MULTI").is_some();
        let all_wmma = rows >= 4
            && !no_wmma
            && (segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0)
                || segs.iter().all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0));
        let tile = if all_wmma { 64 } else { 8 };
        if rows <= tile {
            return self.gemv_multi_impl(segs, Some(rows as u32), stream);
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(tile);
            let sliced: Vec<GemvSegment> = segs
                .iter()
                .map(|sg| GemvSegment {
                    w: sg.w,
                    row_scales: sg.row_scales,
                    x: sg.x.slice(off * sg.k_cols * 4, take * sg.k_cols * 4),
                    y: sg.y.slice(off * sg.n_rows * 4, take * sg.n_rows * 4),
                    n_rows: sg.n_rows,
                    k_cols: sg.k_cols,
                    is_bf16: sg.is_bf16,
                })
                .collect();
            self.gemv_multi_impl(&sliced, Some(take as u32), stream)?;
            off += take;
        }
        Ok(())
    }

    fn gemv_multi(&self, segs: &[GemvSegment], stream: Stream) -> Result<()> {
        self.gemv_multi_impl(segs, None, stream)
    }

    fn moe_reduce_rows(&self, out: DeviceBuf, tmp: DeviceBuf, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut h) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut h)];
        self.launch(self.kernels.moe_reduce_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "moe_reduce_rows")
    }
}

#[cfg(test)]
mod tests {
    use super::EXPECTED_KERNEL_NAMES;
    use crate::ffi::EMBEDDED_CUBINS;

    #[test]
    fn embedded_sm120_cubin_contains_all_expected_kernel_symbols() {
        let (_, cubin) = EMBEDDED_CUBINS
            .iter()
            .find(|(arch, _)| *arch == "sm_120")
            .expect("sm_120 cubin table entry missing");
        if cubin.is_empty() {
            // Built in an environment without nvcc; nothing further to inspect.
            return;
        }
        assert!(
            cubin.starts_with(b"\x7fELF"),
            "sm_120 cubin does not start with ELF magic"
        );
        let mut missing = Vec::new();
        for &name in EXPECTED_KERNEL_NAMES {
            let mut needle = Vec::with_capacity(name.len() + 2);
            needle.push(0u8);
            needle.extend_from_slice(name.as_bytes());
            needle.push(0u8);
            if !cubin.windows(needle.len()).any(|w| w == needle.as_slice()) {
                missing.push(name);
            }
        }
        assert!(
            missing.is_empty(),
            "sm_120 cubin ({} bytes) is missing {} kernel symbols: {:?}",
            cubin.len(),
            missing.len(),
            missing
        );
    }
}

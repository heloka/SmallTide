//! Native GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) model graph for SmallTide:
//! - 45 text layers (34 KDA linear-attention + 11 DSA/MLA sparse-attention with KPool-4 & NoPE)
//! - 4-stream Manifold-Constrained Hyper-Connections (mHC) with 20-iter Sinkhorn-Knopp
//! - 3 dense FFN layers (`L0..2`, `I=12288`) + 42 sparse MoE layers (`L3..44`, 288 EXL3 4bpw routed
//!   experts + 1 BF16/FP8 shared expert, top-8 `noaux_tc` sigmoid router, `swiglu_limit=10.0`)
//! - Optional 1-layer MTP speculative drafter (`layers.45`)
//! - 3-tier TideLM paging (`VRAM -> RAM -> NVMe`) with parallel CPU RAM-tier fallback so full
//!   EXL3 4bpw quality runs on 96 GB VRAM + 64 GB RAM at up to 327K+ context.

pub mod config;
pub mod dflash2;
pub mod engine;
pub mod forward;
pub mod kv_pager;
pub mod mtp;
pub mod pager;
pub mod state;
pub mod weights;

pub use config::Glm5Config;
pub use dflash2::{DFlash2BatchReq, Glm5DFlash2Drafter, DFLASH_BLOCK};
pub use engine::{
    argmax_logits, sample_from_logits, Glm5BatchDecodeReq, Glm5BatchSpecReq, Glm5DrafterChoice,
    Glm5Engine, Glm5EngineConfig, Glm5PrefixCheckpoint, MAX_BATCH_VERIFY_ROWS, MAX_CONCURRENT_LANES,
};
pub use kv_pager::{Glm5KvPool, Glm5KvSnapshot, GLM5_KV_PAGE_POS, GLM5_KV_POOLS_PER_PAGE};
pub use mtp::{Glm5MtpDrafter, Glm5RollbackCommit, Glm5SpecRollback, Glm5SpecStats};
pub use pager::{
    ExpertTier, Glm5BulkRebalanceReport, Glm5ExpertDatabase, Glm5PagerStats, Glm5RescueMaxTier,
    Glm5RescueMode, Glm5TidePager, Glm5TidePagerConfig,
};
pub use state::{Glm5DsaLayerState, Glm5DsaTailState, Glm5KdaLayerState, Glm5KvFormat, Glm5Scratch};
pub use weights::{
    DensePrecision, Glm5DenseMlpWeights, Glm5DsaAttnWeights, Glm5KdaAttnWeights, Glm5LayerWeights,
    Glm5MhcWeights, Glm5ModelWeights, Glm5MtpWeights, Glm5RouterWeights, LinearWeight,
};

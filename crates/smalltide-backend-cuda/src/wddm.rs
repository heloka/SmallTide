//! WDDM video-memory budget / reservation via DXGI for NVIDIA CUDA GPUs (Windows only).
//!
//! On Windows, WDDM silently demotes device allocations past the process's resident local
//! video-memory budget to shared system memory (read over PCIe at ~28-55 GB/s instead of
//! ~900-1500 GB/s VRAM), even while `cuMemGetInfo` still reports them as VRAM.
//! This module queries `IDXGIAdapter3::QueryVideoMemoryInfo`, reserves the available local
//! budget via `SetVideoMemoryReservation`, and reads adapter-wide resident bytes via
//! `D3DKMTQueryStatistics` so 16 GB NVIDIA cards (e.g. RTX 5070 Ti) size their TideLM
//! expert pools accurately without spilling into system RAM.

use std::ffi::c_void;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct VideoMemoryInfo {
    pub budget: u64,
    pub current_usage: u64,
    pub available_for_reservation: u64,
    pub current_reservation: u64,
}

#[repr(C)]
struct AdapterDesc1 {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    adapter_luid: u64,
    flags: u32,
}

#[repr(C)]
struct Guid([u8; 16]);

const IID_IDXGI_FACTORY1: Guid = Guid([
    0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87,
]);
const IID_IDXGI_ADAPTER3: Guid = Guid([
    0xa4, 0x67, 0x59, 0x64, 0x92, 0x13, 0x10, 0x43, 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd,
]);

const NVIDIA_VENDOR_ID: u32 = 0x10DE;

type Hresult = i32;

unsafe fn vtbl(obj: *mut c_void, idx: usize) -> *const c_void {
    let table = *(obj as *const *const *const c_void);
    *table.add(idx)
}

unsafe fn release(obj: *mut c_void) {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(vtbl(obj, 2));
    f(obj);
}

/// An NVIDIA DXGI adapter (`IDXGIAdapter3*`) for WDDM budget & residency queries.
pub struct Adapter {
    _lib: libloading::Library,
    a3: *mut c_void,
    pub dedicated_bytes: usize,
    luid: u64,
}

unsafe impl Send for Adapter {}
unsafe impl Sync for Adapter {}

impl Adapter {
    /// Opens the NVIDIA adapter whose dedicated VRAM best matches `target_vram_bytes`
    /// (falling back to the NVIDIA adapter with the largest dedicated VRAM).
    pub fn open_nvidia(target_vram_bytes: usize) -> Option<Self> {
        unsafe {
            let lib = libloading::Library::new("dxgi.dll").ok()?;
            let create: libloading::Symbol<
                unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> Hresult,
            > = lib.get(b"CreateDXGIFactory1\0").ok()?;
            let mut fac: *mut c_void = std::ptr::null_mut();
            if create(&IID_IDXGI_FACTORY1, &mut fac) != 0 || fac.is_null() {
                return None;
            }
            let enum1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
                std::mem::transmute(vtbl(fac, 12));
            let mut best: Option<(*mut c_void, usize, u64, usize)> = None;
            let mut i = 0u32;
            loop {
                let mut ad: *mut c_void = std::ptr::null_mut();
                if enum1(fac, i, &mut ad) != 0 {
                    break;
                }
                let get_desc1: unsafe extern "system" fn(*mut c_void, *mut AdapterDesc1) -> Hresult =
                    std::mem::transmute(vtbl(ad, 10));
                let mut d: AdapterDesc1 = std::mem::zeroed();
                let ok = get_desc1(ad, &mut d) == 0 && d.vendor_id == NVIDIA_VENDOR_ID;
                if ok {
                    let diff = d.dedicated_video_memory.abs_diff(target_vram_bytes);
                    let better = match best {
                        None => true,
                        Some((_, prev_mem, _, prev_diff)) => {
                            if target_vram_bytes > 0 {
                                diff < prev_diff
                            } else {
                                d.dedicated_video_memory > prev_mem
                            }
                        }
                    };
                    if better {
                        if let Some((old, _, _, _)) = best.take() {
                            release(old);
                        }
                        best = Some((ad, d.dedicated_video_memory, d.adapter_luid, diff));
                    } else {
                        release(ad);
                    }
                } else {
                    release(ad);
                }
                i += 1;
            }
            release(fac);
            let (ad, dedicated, luid, _) = best?;
            let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult =
                std::mem::transmute(vtbl(ad, 0));
            let mut a3: *mut c_void = std::ptr::null_mut();
            let hr = qi(ad, &IID_IDXGI_ADAPTER3, &mut a3);
            release(ad);
            if hr != 0 || a3.is_null() {
                return None;
            }
            Some(Self { _lib: lib, a3, dedicated_bytes: dedicated, luid })
        }
    }

    pub fn local_info(&self) -> Option<VideoMemoryInfo> {
        unsafe {
            let q: unsafe extern "system" fn(*mut c_void, u32, i32, *mut VideoMemoryInfo) -> Hresult =
                std::mem::transmute(vtbl(self.a3, 14));
            let mut info = VideoMemoryInfo::default();
            (q(self.a3, 0, 0, &mut info) == 0).then_some(info)
        }
    }

    pub fn adapter_resident_bytes(&self) -> Option<u64> {
        const SIZE: usize = 0x328;
        const SEG_OFF: usize = 0x320;
        unsafe {
            let lib = libloading::Library::new("gdi32.dll").ok()?;
            let q: libloading::Symbol<unsafe extern "system" fn(*mut u8) -> i32> =
                lib.get(b"D3DKMTQueryStatistics\0").ok()?;
            let run = |ty: u32, seg: u32| -> Option<[u8; SIZE]> {
                let mut b = [0u8; SIZE];
                b[0..4].copy_from_slice(&ty.to_le_bytes());
                b[4..12].copy_from_slice(&self.luid.to_le_bytes());
                b[SEG_OFF..SEG_OFF + 4].copy_from_slice(&seg.to_le_bytes());
                (q(b.as_mut_ptr()) == 0).then_some(b)
            };
            let u64_at = |b: &[u8; SIZE], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
            let adapter = run(0, 0)?;
            let n_seg = u32::from_le_bytes(adapter[24..28].try_into().unwrap()).min(16);
            let ded = self.dedicated_bytes as u64;
            for sid in 0..n_seg {
                let r = run(3, sid)?;
                let limit = u64_at(&r, 24);
                if limit.abs_diff(ded) < (512 << 20) {
                    return Some(u64_at(&r, 40));
                }
            }
            None
        }
    }

    pub fn reserve_local(&self, bytes: u64) -> bool {
        unsafe {
            let f: unsafe extern "system" fn(*mut c_void, u32, i32, u64) -> Hresult =
                std::mem::transmute(vtbl(self.a3, 15));
            f(self.a3, 0, 0, bytes) == 0
        }
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        unsafe { release(self.a3) };
    }
}

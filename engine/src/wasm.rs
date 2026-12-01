//! C-ABI exports used by the extension's Web Worker.
use crate::search::*;

use std::sync::Mutex;

// ============================================================================
// WASM C-ABI EXPORTS (Zero external dependencies required!)
// ============================================================================

pub(crate) static ENGINE: Mutex<Option<Searcher>> = Mutex::new(None);

#[no_mangle]
pub extern "C" fn engine_init() {
    let mut guard = ENGINE.lock().unwrap();
    if guard.is_none() {
        *guard = Some(Searcher::new());
    }
}

#[no_mangle]
pub extern "C" fn set_hash_mb(mb: u32) {
    engine_init();
    let mut guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_mut() {
        engine.set_hash_mb(mb);
    }
}

#[no_mangle]
pub extern "C" fn set_depth_cap(cap: u8) {
    engine_init();
    let mut guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_mut() {
        engine.set_depth_cap(cap);
    }
}

#[no_mangle]
pub extern "C" fn alloc_buf(size: usize) -> *mut u8 {
    let mut buf = Vec::with_capacity(size);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn free_buf(ptr: *mut u8, size: usize) {
    if !ptr.is_null() && size > 0 {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, size);
        }
    }
}

#[no_mangle]
pub extern "C" fn search_fen(fen_ptr: *const u8, fen_len: usize, depth: u8) -> *const u8 {
    engine_init();
    let fen_slice = unsafe { std::slice::from_raw_parts(fen_ptr, fen_len) };
    let fen_str = std::str::from_utf8(fen_slice).unwrap_or("");
    let mut guard = ENGINE.lock().unwrap();
    let engine = guard.as_mut().unwrap();
    engine.search_position(fen_str, depth);
    engine.last_result_json.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_result_len() -> usize {
    let guard = ENGINE.lock().unwrap();
    if let Some(engine) = guard.as_ref() {
        engine.last_result_json.len()
    } else {
        0
    }
}

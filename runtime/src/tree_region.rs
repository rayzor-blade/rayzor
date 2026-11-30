//! Regions hold the nodes of one tree: allocation bumps through chunks, and
//! release returns every chunk at once.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::RefCell;

const ALIGN: usize = 16;
/// Size of a region's first chunk, the one kept for the next region.
const FIRST: usize = 4096;
const LARGEST: usize = 1 << 20;
const SPARES: usize = 16;

#[repr(C, align(16))]
struct Chunk {
    prev: *mut Chunk,
    size: usize,
}

/// A region's own state, at the start of its first chunk.
#[repr(C, align(16))]
struct Region {
    next: usize,
    end: usize,
    last: *mut Chunk,
}

const CHUNK_HEADER: usize = std::mem::size_of::<Chunk>();
const REGION_HEADER: usize = std::mem::size_of::<Region>();

thread_local! {
    static SPARE: RefCell<Vec<*mut Chunk>> = const { RefCell::new(Vec::new()) };
}

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size, ALIGN).expect("region chunk size")
}

fn new_chunk(size: usize, prev: *mut Chunk) -> *mut Chunk {
    let chunk = unsafe { alloc(layout(size)) } as *mut Chunk;
    if chunk.is_null() {
        handle_alloc_error(layout(size));
    }
    unsafe { chunk.write(Chunk { prev, size }) };
    chunk
}

/// Start an empty region.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_region_new() -> *mut u8 {
    let chunk = SPARE
        .with(|spare| spare.borrow_mut().pop())
        .unwrap_or_else(|| new_chunk(FIRST, std::ptr::null_mut()));
    let start = chunk as usize + CHUNK_HEADER;
    let region = start as *mut Region;
    unsafe {
        region.write(Region {
            next: start + REGION_HEADER,
            end: chunk as usize + FIRST,
            last: chunk,
        });
    }
    region as *mut u8
}

/// `size` bytes from `region`, aligned for any object and not zeroed.
///
/// # Safety
/// `region` came from [`haxe_region_new`] and is not yet released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_region_alloc(region: *mut u8, size: u64) -> *mut u8 {
    let region = unsafe { &mut *(region as *mut Region) };
    let size = (size as usize).max(1).next_multiple_of(ALIGN);
    if size > region.end - region.next {
        let doubled = unsafe { (*region.last).size }
            .saturating_mul(2)
            .min(LARGEST);
        let chunk = new_chunk(doubled.max(size + CHUNK_HEADER), region.last);
        region.last = chunk;
        region.next = chunk as usize + CHUNK_HEADER;
        region.end = chunk as usize + unsafe { (*chunk).size };
    }
    let ptr = region.next as *mut u8;
    region.next += size;
    if crate::object_pool::scribble_enabled() {
        unsafe { std::ptr::write_bytes(ptr, 0xAA, size) };
    }
    ptr
}

/// Release `region` and everything allocated from it.
///
/// # Safety
/// `region` came from [`haxe_region_new`], is not yet released, and nothing
/// reads from it afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_region_free(region: *mut u8) {
    let mut chunk = unsafe { (*(region as *mut Region)).last };
    while !chunk.is_null() {
        let Chunk { prev, size } = unsafe { chunk.read() };
        if crate::object_pool::scribble_enabled() {
            let body = (chunk as usize + CHUNK_HEADER) as *mut u8;
            unsafe { std::ptr::write_bytes(body, 0x55, size - CHUNK_HEADER) };
        }
        let kept = prev.is_null()
            && SPARE.with(|spare| {
                let mut spare = spare.borrow_mut();
                let room = spare.len() < SPARES;
                if room {
                    spare.push(chunk);
                }
                room
            });
        if !kept {
            unsafe { dealloc(chunk as *mut u8, layout(size)) };
        }
        chunk = prev;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_are_distinct_and_survive_growth() {
        let region = haxe_region_new();
        let blocks: Vec<*mut u64> = (0..100_000u64)
            .map(|i| {
                let ptr = unsafe { haxe_region_alloc(region, 32) } as *mut u64;
                assert_eq!(ptr as usize % ALIGN, 0);
                unsafe { ptr.write(i) };
                ptr
            })
            .collect();
        let big = unsafe { haxe_region_alloc(region, 3 * LARGEST as u64) };
        unsafe { std::ptr::write_bytes(big, 1, 3 * LARGEST) };
        for (i, ptr) in blocks.iter().enumerate() {
            assert_eq!(unsafe { ptr.read() }, i as u64);
        }
        unsafe { haxe_region_free(region) };
        assert_eq!(haxe_region_new(), region, "the first chunk is reused");
    }
}

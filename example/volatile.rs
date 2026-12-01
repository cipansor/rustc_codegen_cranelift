#![feature(core_intrinsics)]

use std::ptr::read_volatile;

// The copy is `#[no_mangle]` so the test can find its CLIF dump by name, and it
// has to stay a call: rewriting it into plain moves drops the fence that orders
// it, and lets the optimiser treat the copy as ordinary memory traffic.
#[no_mangle]
pub unsafe extern "C" fn volatile_copy(dst: *mut u8, src: *const u8) {
    std::intrinsics::volatile_copy_nonoverlapping_memory(dst, src, 16);
}

fn main() {
    static SRC: [u8; 16] = [7; 16];

    let mut dst = [0u8; 16];
    unsafe { volatile_copy(dst.as_mut_ptr(), SRC.as_ptr()) };

    for i in 0..16 {
        let got = unsafe { read_volatile(&dst[i]) };
        assert_eq!(got, 7, "the volatile copy did not write byte {i}");
    }
    println!("volatile ok");
}

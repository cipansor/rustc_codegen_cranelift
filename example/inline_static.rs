// A helper that reads a `static` gets inlined into callers that do not share
// its symbol names. Cranelift's inliner has to copy the referenced global into
// each caller's symbol table; the vendored inliner covers symbols that only
// exist in the user-name table, without an external-function entry.
static TABLE: [u8; 4] = [10, 20, 30, 40];

// `#[inline(never)]` keeps rustc's MIR inliner away, so the call survives into
// CLIF and Cranelift's inliner is the one that has to copy `TABLE` into the
// caller's symbol table.
#[inline(never)]
fn pick(i: usize) -> u8 {
    TABLE[i & 3]
}

#[inline(always)]
fn pair(a: usize, b: usize) -> u8 {
    pick(a) + pick(b)
}

#[inline(never)]
fn first_of(x: usize) -> u8 {
    // A second copy of `pick` in a function whose symbol table only gained the
    // global through inlining.
    pick(x)
}

fn main() {
    assert_eq!(pair(1, 3), 20 + 40);
    assert_eq!(first_of(2), 30);
    assert_eq!(pick(4), 10);
    println!("inline_static ok");
}

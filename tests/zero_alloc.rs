//! Invariant: the hot paths allocate nothing in steady state.
//!
//! The decode paths moved to `lattice-engine` with their counting-allocator
//! suite. What remains hot here is the dispatched real-vector kernel and the
//! materializing structural enumerations; this measures them directly.
//!
//! The counter is thread-local rather than global: the test harness allocates
//! on its own threads, and a global count would measure that noise instead of
//! the code under test. `Cell` with a `const` initializer keeps the counting
//! path itself allocation-free, so it cannot recurse into the allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

#[allow(unsafe_code)]
// SINCE: Counting delegates every allocation primitive to System unchanged, using a
// const-initialized thread-local Cell via try_with that performs no allocation itself.
// THUS: GlobalAlloc delegation preserves pointer validity, layout alignment, and
// non-reentrant, non-unwinding accounting.
unsafe impl GlobalAlloc for Counting {
    #[allow(unsafe_code)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump();
        // SINCE: layout satisfies GlobalAlloc preconditions (nonzero size / valid align).
        // THUS: forwarding unchanged to System preserves safety.
        unsafe { System.alloc(layout) }
    }

    #[allow(unsafe_code)]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SINCE: ptr and layout came from this allocator (`System`).
        // THUS: forwarding unchanged to System.dealloc preserves safety.
        unsafe { System.dealloc(ptr, layout) }
    }

    #[allow(unsafe_code)]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump();
        // SINCE: ptr, layout, and new_size satisfy GlobalAlloc::realloc preconditions.
        // THUS: forwarding unchanged to System.realloc preserves safety.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    #[allow(unsafe_code)]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump();
        // SINCE: layout satisfies GlobalAlloc preconditions.
        // THUS: forwarding unchanged to System.alloc_zeroed preserves safety.
        unsafe { System.alloc_zeroed(layout) }
    }
}

fn bump() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get().saturating_add(1)));
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `body` and returns how many allocations it made on this thread.
fn allocations_during<F: FnOnce()>(body: F) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    body();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn steady_state_transform_batches_allocate_nothing() {
    use lattica::kernel::transform_batch_soa;

    const DIMENSION: usize = 16;
    const VECTORS: usize = 257;
    // A column-major transform: the dispatched 16-output shape.
    let mut matrix = [0.0f64; DIMENSION * DIMENSION];
    for (index, slot) in matrix.iter_mut().enumerate() {
        *slot = f64::from(u32::try_from(index % 7).unwrap()) / 8.0 - 0.375;
    }
    let mut inputs = vec![0.0f64; DIMENSION * VECTORS];
    for (index, slot) in inputs.iter_mut().enumerate() {
        *slot = f64::from(u32::try_from(index % 31).unwrap()) / 16.0 - 0.9375;
    }
    let mut outputs = vec![0.0f64; DIMENSION * VECTORS];

    transform_batch_soa(
        &matrix,
        DIMENSION,
        DIMENSION,
        VECTORS,
        &inputs,
        &mut outputs,
    )
    .unwrap();
    let allocations = allocations_during(|| {
        transform_batch_soa(
            &matrix,
            DIMENSION,
            DIMENSION,
            VECTORS,
            &inputs,
            &mut outputs,
        )
        .unwrap();
    });
    assert_eq!(
        allocations, 0,
        "warm batch transform allocated {allocations} times"
    );
}

#[test]
fn materializing_enumerations_allocate_as_promised() {
    use lattica::named::d_n;
    use lattica::relevant::relevant_vectors;
    use lattica::shortvec::census;

    let gram = d_n::<i64>(4).unwrap();

    let relevant_allocations = allocations_during(|| {
        // D_4 has 24 Voronoi-relevant vectors, its root system.
        assert_eq!(relevant_vectors(&gram, 1 << 20).unwrap().len(), 24);
    });
    assert!(
        relevant_allocations > 0,
        "relevant-vector materialization did not allocate"
    );

    let census_allocations = allocations_during(|| {
        assert!(census(&gram, 1 << 20).unwrap().min_norm_sq.is_some());
    });
    assert!(census_allocations > 0, "cold exact census did not allocate");
}

#[test]
fn steady_state_coordinate_map_allocates_nothing() {
    use lattica::Basis;
    use lattica::error::{LatticeError, RangeError};

    let basis = Basis::<i64>::from_rows(2, 3, &[2, 0, 1, 0, 2, 1]).unwrap();
    let map = basis.coordinate_map().unwrap();
    let mut scratch = [0i64; 2];

    // Warm up cleanly before measuring.
    assert_eq!(
        map.coordinates_in(&[2, 2, 2], &mut scratch).unwrap(),
        Some([1, 1].as_slice())
    );
    assert_eq!(map.coordinates_in(&[1, 1, 1], &mut scratch).unwrap(), None);

    let allocs = allocations_during(|| {
        for _ in 0..100 {
            assert_eq!(
                map.coordinates_in(&[4, -2, 1], &mut scratch).unwrap(),
                Some([2, -1].as_slice())
            );
            assert_eq!(map.coordinates_in(&[2, 2, 1], &mut scratch).unwrap(), None);
            assert_eq!(map.coordinates_in(&[1, 1, 1], &mut scratch).unwrap(), None);
            assert_eq!(
                map.coordinates_in(&[1, 2], &mut scratch),
                Err(LatticeError::Range(RangeError::Shape {
                    expected: 3,
                    found: 2,
                }))
            );
        }
    });
    assert_eq!(
        allocs, 0,
        "warm CoordinateMap::coordinates_in allocated {allocs} times"
    );

    // Specialized Z^8 and E_8 maps allocate nothing in steady state too.
    let zn = lattica::named::zn_basis::<i64>(8).unwrap();
    let zn_map = zn.coordinate_map().unwrap();
    let e8_scaled = lattica::named::e8_scaled::<i64>().unwrap();
    let e8_map = e8_scaled.numerator().coordinate_map().unwrap();
    let mut s8 = [0i64; 8];
    let e8_pt: [i64; 8] = [2, -2, 0, 0, 0, 0, 0, 0];
    assert!(zn_map.coordinates_in(&e8_pt, &mut s8).unwrap().is_some());
    assert!(e8_map.coordinates_in(&e8_pt, &mut s8).unwrap().is_some());
    let spec_allocs = allocations_during(|| {
        for _ in 0..100 {
            assert!(zn_map.coordinates_in(&e8_pt, &mut s8).unwrap().is_some());
            assert!(e8_map.coordinates_in(&e8_pt, &mut s8).unwrap().is_some());
        }
    });
    assert_eq!(spec_allocs, 0, "specialized CoordinateMap allocated");
}

#[test]
fn steady_state_nested_reduce_into_allocates_nothing() {
    use lattica::Nested;
    use lattica::int::IntMatrix;
    use lattica::named::zn;

    let transform = IntMatrix::<i64>::from_rows(
        8,
        8,
        &[
            1, 2, 0, 0, 0, 0, 0, 0, //
            0, 5, 1, 0, 0, 0, 0, 0, //
            0, 0, 3, 2, 0, 0, 0, 0, //
            0, 0, 0, 4, 1, 0, 0, 0, //
            0, 0, 0, 0, 3, 0, 0, 0, //
            0, 0, 0, 0, 0, 2, 1, 0, //
            0, 0, 0, 0, 0, 0, 5, 0, //
            0, 0, 0, 0, 0, 0, 0, 7,
        ],
    )
    .unwrap();
    let pair = Nested::new(zn(8).unwrap(), transform).unwrap();
    let input = [7i64, -3, 11, -9, 5, 4, -8, 15];
    let mut out = [0i64; 8];
    pair.reduce_into(&input, &mut out).unwrap();
    let _ = pair.contains(&input).unwrap();
    let _ = pair.coset_index(&input).unwrap();

    let allocs = allocations_during(|| {
        for _ in 0..100 {
            pair.reduce_into(&input, &mut out).unwrap();
            let _ = pair.contains(&input).unwrap();
            let _ = pair.coset_index(&input).unwrap();
        }
    });
    assert_eq!(
        allocs, 0,
        "warm Nested::reduce_into/contains/coset_index allocated {allocs} times"
    );
}

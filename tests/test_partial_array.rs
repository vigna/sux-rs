/*
 * SPDX-FileCopyrightText: 2025 Sebastiano Vigna
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

use sux::array::partial_array;

#[test]
fn test_empty_array() {
    let builder = partial_array::new_sparse::<i32>(0, 0);
    let array = builder.build();

    assert_eq!(array.len(), 0);
    assert!(array.is_empty());
    assert_eq!(array.num_values(), 0);

    let builder = partial_array::new_dense::<i32>(0);
    let array = builder.build();

    assert_eq!(array.len(), 0);
    assert!(array.is_empty());
    assert_eq!(array.num_values(), 0);
}

#[test]
fn test_associated_constructors() {
    use sux::array::{DensePartialArray, PartialArrayBuilder, SparsePartialArray};

    let mut builder = PartialArrayBuilder::dense(10);
    builder.extend([(1, "foo"), (7, "bar")]);
    let array: DensePartialArray<&str> = builder.build();
    assert_eq!(array.len(), 10);
    assert_eq!(array.get(1), Some(&"foo"));
    assert_eq!(array.get(2), None);
    assert_eq!(array.get(7), Some(&"bar"));

    let mut builder = PartialArrayBuilder::sparse(10, 2);
    builder.extend([(1, "foo"), (7, "bar")]);
    let array: SparsePartialArray<&str> = builder.build();
    assert_eq!(array.len(), 10);
    assert_eq!(array.get(1), Some(&"foo"));
    assert_eq!(array.get(2), None);
    assert_eq!(array.get(7), Some(&"bar"));
}

#[test]
fn test_basic_operations() {
    let mut builder = partial_array::new_sparse(10, 3);

    builder.set(1, "foo");
    builder.set(2, "hello");
    builder.set(7, "world");

    let array = builder.build();

    assert_eq!(array.len(), 10);
    assert_eq!(array.num_values(), 3);

    assert_eq!(array.get(0), None);
    assert_eq!(array.get(1), Some(&"foo"));
    assert_eq!(array.get(2), Some(&"hello"));
    assert_eq!(array.get(3), None);
    assert_eq!(array.get(4), None);
    assert_eq!(array.get(5), None);
    assert_eq!(array.get(6), None);
    assert_eq!(array.get(7), Some(&"world"));
    assert_eq!(array.get(8), None);
    assert_eq!(array.get(9), None);

    let mut builder = partial_array::new_dense(10);

    builder.set(1, "foo");
    builder.set(2, "hello");
    builder.set(7, "world");

    let array = builder.build();

    assert_eq!(array.len(), 10);
    assert_eq!(array.num_values(), 3);

    assert_eq!(array.get(0), None);
    assert_eq!(array.get(1), Some(&"foo"));
    assert_eq!(array.get(2), Some(&"hello"));
    assert_eq!(array.get(3), None);
    assert_eq!(array.get(4), None);
    assert_eq!(array.get(5), None);
    assert_eq!(array.get(6), None);
    assert_eq!(array.get(7), Some(&"world"));
    assert_eq!(array.get(8), None);
    assert_eq!(array.get(9), None);
}

#[test]
#[should_panic(expected = "Positions must be set in increasing order: got 2 after 2")]
fn test_replacement_sparse() {
    let mut builder = partial_array::new_sparse(5, 1);

    builder.set(2, "first");
    builder.set(2, "second");
}

#[test]
#[should_panic(expected = "Positions must be set in increasing order: got 2 after 2")]
fn test_replacement_dense() {
    let mut builder = partial_array::new_dense(5);

    builder.set(2, "first");
    builder.set(2, "second");
}

#[test]
#[should_panic(expected = "Too many values")]
fn test_sparse_builder_too_many_values() {
    let mut builder = partial_array::new_sparse(10, 1);

    builder.set(2, "first");
    builder.set(5, "second");
}

#[test]
#[should_panic]
fn test_sparse_builder_too_few_values() {
    // The documented panic on building with fewer values than declared is
    // enforced indirectly by the Elias–Fano builder.
    let mut builder = partial_array::new_sparse(10, 2);

    builder.set(2, "only");
    let _ = builder.build();
}

#[test]
fn test_sparse_builder_exact_capacity() {
    let mut builder = partial_array::new_sparse(10, 1);

    builder.set(2, "only");

    let array = builder.build();

    assert_eq!(array.len(), 10);
    assert_eq!(array.num_values(), 1);
    assert_eq!(array.get(2), Some(&"only"));
    assert_eq!(array.get(5), None);
}

#[test]
#[should_panic(expected = "must not exceed array length")]
fn sparse_builder_rejects_impossible_capacity() {
    let _ = partial_array::new_sparse::<u8>(0, 1);
}

#[test]
#[should_panic(expected = "Index out of bounds: 10 >= 10")]
fn test_builder_bounds_check_sparse() {
    let mut builder = partial_array::new_sparse::<&str>(10, 1);
    builder.set(10, "oops");
}

#[test]
#[should_panic(expected = "Index out of bounds: 10 >= 10")]
fn test_builder_bounds_check_dense() {
    let mut builder = partial_array::new_dense::<&str>(10);
    builder.set(10, "oops");
}

#[test]
#[should_panic(expected = "Index out of bounds: 5 >= 5")]
fn test_array_bounds_check_sparse() {
    let builder = partial_array::new_sparse::<usize>(5, 0);
    let array = builder.build();
    array.get(5);
}

#[test]
#[should_panic(expected = "Index out of bounds: 5 >= 5")]
fn test_array_bounds_check_dense() {
    let builder = partial_array::new_dense::<usize>(5);
    let array = builder.build();
    array.get(5);
}

#[test]
fn test_single_element() {
    let mut builder = partial_array::new_sparse(1000, 1);
    builder.set(500, "middle");

    let array = builder.build();

    assert_eq!(array.len(), 1000);
    assert_eq!(array.num_values(), 1);
    assert_eq!(array.get(500), Some(&"middle"));

    for i in 0..1000 {
        if i != 500 {
            assert_eq!(array.get(i), None);
        }
    }

    let mut builder = partial_array::new_dense(1000);
    builder.set(500, "middle");

    let array = builder.build();

    assert_eq!(array.len(), 1000);
    assert_eq!(array.num_values(), 1);
    assert_eq!(array.get(500), Some(&"middle"));

    for i in 0..1000 {
        if i != 500 {
            assert_eq!(array.get(i), None);
        }
    }
}

#[test]
fn test_strings() {
    let mut builder = partial_array::new_sparse(10, 3);
    builder.set(0, String::from("hello"));
    builder.set(5, String::from("world"));
    builder.set(9, String::from("!"));

    let array = builder.build();

    assert_eq!(array.len(), 10);
    assert_eq!(array.num_values(), 3);
    assert_eq!(array.get(0), Some(&String::from("hello")));
    assert_eq!(array.get(5), Some(&String::from("world")));
    assert_eq!(array.get(9), Some(&String::from("!")));
    for i in [1, 2, 3, 4, 6, 7, 8] {
        assert_eq!(array.get(i), None);
    }

    let mut builder = partial_array::new_dense(10);
    builder.set(0, String::from("hello"));
    builder.set(5, String::from("world"));
    builder.set(9, String::from("!"));

    let array = builder.build();

    assert_eq!(array.len(), 10);
    assert_eq!(array.num_values(), 3);
    assert_eq!(array.get(0), Some(&String::from("hello")));
    assert_eq!(array.get(5), Some(&String::from("world")));
    assert_eq!(array.get(9), Some(&String::from("!")));
    for i in [1, 2, 3, 4, 6, 7, 8] {
        assert_eq!(array.get(i), None);
    }
}

#[cfg(feature = "epserde")]
#[test]
fn test_serialize_strings() {
    use epserde::prelude::Aligned64;
    use epserde::utils::AlignedCursor;

    // Sparse
    let mut builder = partial_array::new_sparse(10, 3);
    builder.set(0, String::from("hello"));
    builder.set(5, String::from("world"));
    builder.set(9, String::from("!"));

    let array = builder.build();

    let mut cursor = <AlignedCursor<Aligned64>>::new();
    {
        use epserde::ser::Serialize;
        array
            .serialize_checked(&mut cursor)
            .expect("Could not serialize")
    };

    cursor.set_position(0);
    let array2 = {
        use epserde::deser::Deserialize;
        <partial_array::SparsePartialArray<String>>::deserialize_full_checked(&mut cursor)
            .expect("Could not deserialize")
    };

    assert_eq!(array.len(), array2.len());
    assert_eq!(array.num_values(), array2.num_values());
    for i in 0..10 {
        assert_eq!(array.get(i), array2.get(i), "Mismatch at index {i}");
    }

    // Dense
    let mut builder = partial_array::new_dense(10);
    builder.set(0, String::from("hello"));
    builder.set(5, String::from("world"));
    builder.set(9, String::from("!"));

    let array = builder.build();

    let mut cursor = <AlignedCursor<Aligned64>>::new();
    {
        use epserde::ser::Serialize;
        array
            .serialize_checked(&mut cursor)
            .expect("Could not serialize")
    };

    cursor.set_position(0);
    let array2 = {
        use epserde::deser::Deserialize;
        <partial_array::DensePartialArray<String>>::deserialize_full_checked(&mut cursor)
            .expect("Could not deserialize")
    };

    assert_eq!(array.len(), array2.len());
    assert_eq!(array.num_values(), array2.num_values());
    for i in 0..10 {
        assert_eq!(array.get(i), array2.get(i), "Mismatch at index {i}");
    }
}

#[cfg(feature = "epserde")]
#[test]
fn test_serialize() {
    use epserde::prelude::Aligned64;
    use epserde::utils::AlignedCursor;

    let mut builder = partial_array::new_sparse(10, 3);

    builder.set(1, 123u32);
    builder.set(2, 45678);
    builder.set(7, 90);

    let array = builder.build();

    let mut cursor = <AlignedCursor<Aligned64>>::new();
    {
        use epserde::ser::Serialize;
        array
            .serialize_checked(&mut cursor)
            .expect("Could not serialize")
    };

    let len = cursor.len();
    cursor.set_position(0);
    let array2 = {
        use epserde::deser::Deserialize;
        <partial_array::SparsePartialArray<u32>>::read_mem_checked(&mut cursor, len)
            .expect("Could not deserialize")
    };
    let array2 = array2.uncase();

    assert_eq!(array.len(), array2.len());
    assert_eq!(array.num_values(), array2.num_values());
    for i in 0..10 {
        assert_eq!(array.get(i), array2.get(i), "Mismatch at index {i}");
    }

    let mut builder = partial_array::new_dense(10);

    builder.set(1, 123u32);
    builder.set(2, 45678);
    builder.set(7, 90);

    let array = builder.build();

    let mut cursor = <AlignedCursor<Aligned64>>::new();
    {
        use epserde::ser::Serialize;
        array
            .serialize_checked(&mut cursor)
            .expect("Could not serialize")
    };

    let len = cursor.len();
    cursor.set_position(0);
    let array2 = {
        use epserde::deser::Deserialize;
        <partial_array::DensePartialArray<u32>>::read_mem_checked(&mut cursor, len)
            .expect("Could not deserialize")
    };
    let array2 = array2.uncase();

    assert_eq!(array.len(), array2.len());
    assert_eq!(array.num_values(), array2.num_values());
    for i in 0..10 {
        assert_eq!(array.get(i), array2.get(i), "Mismatch at index {i}");
    }
}

/// `new_sparse` must panic (rather than silently overflow) when the underlying
/// Elias–Fano structures would exceed `usize` in length. `usize::MAX` overflows
/// the high-bit length computation before any allocation, so the test is cheap
/// and portable to 32-bit targets.
#[test]
#[should_panic(expected = "is too large")]
fn test_new_sparse_length_overflow_panics() {
    let _ = partial_array::new_sparse::<()>(usize::MAX, usize::MAX);
}

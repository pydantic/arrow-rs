// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tests for the predicate look ahead of [`RequestGranularity::Batch`].
//!
//! With a [`RowFilter`], the decoder evaluates the predicates over the next
//! windows until the rows that pass fill a batch. Then it requests the
//! output pages of all these rows at once. The tests here check the exact
//! request sequence.
//!
//! The files have the columns `id` and `blob`, with data pages of 20 rows.
//! The predicates read `id` and the output reads `id` and `blob`. Thus the
//! `id` requests are predicate requests, and the `blob` requests are output
//! requests.

use super::push_decoder_batch_bytes::{
    BATCH_SIZE, BLOB, ID, NUM_ROWS, SKEWED, UNIFORM, blob_len, builder, expected_batches, id_is,
    len, load, mask, pages_of, predicate, run, write_file,
};
use arrow_array::RecordBatch;
use bytes::Bytes;
use parquet::arrow::arrow_reader::RowFilter;
use parquet::arrow::push_decoder::RequestGranularity;
use parquet::file::metadata::PageIndexPolicy;
use std::collections::HashSet;
use std::ops::Range;
use std::sync::LazyLock;

/// Two row groups of 150 rows, and a blob of 16 bytes in each row.
static TWO_ROW_GROUPS: LazyLock<Bytes> = LazyLock::new(|| write_file(150, |_| 16));

/// A predicate on `id` that passes the rows of `rows`.
fn id_in(file: &Bytes, rows: &[usize]) -> RowFilter {
    let rows: HashSet<i64> = rows.iter().map(|row| *row as i64).collect();
    predicate(file, ID, move |batch: &RecordBatch, row| {
        id_is(batch, row, |id| rows.contains(&id))
    })
}

/// The windows of [`BATCH_SIZE`] rows of one row group of [`NUM_ROWS`] rows.
fn windows() -> Vec<Vec<usize>> {
    let rows: Vec<usize> = (0..NUM_ROWS).collect();
    rows.chunks(BATCH_SIZE).map(<[usize]>::to_vec).collect()
}

/// For each group of rows, the pages of `column` that hold a row of the
/// group, without the pages of the group before it.
fn new_pages(file: &Bytes, column: usize, groups: &[&[usize]]) -> Vec<Vec<Range<u64>>> {
    let mut held = vec![];
    groups
        .iter()
        .map(|rows| {
            let pages = pages_of(file, &[column], rows);
            let new = pages
                .iter()
                .filter(|p| !held.contains(*p))
                .cloned()
                .collect();
            held = pages;
            new
        })
        .collect()
}

/// The `(row group, column)` of each request. A request reads one column
/// chunk in these tests.
fn request_columns(file: &Bytes, requests: &[Vec<Range<u64>>]) -> Vec<(usize, usize)> {
    let metadata = load(file, PageIndexPolicy::Skip);
    let chunks: Vec<(usize, usize, Range<u64>)> = metadata
        .metadata()
        .row_groups()
        .iter()
        .enumerate()
        .flat_map(|(row_group, meta)| {
            meta.columns()
                .iter()
                .enumerate()
                .map(move |(column, chunk)| {
                    let (start, length) = chunk.byte_range();
                    (row_group, column, start..start + length)
                })
        })
        .collect();
    requests
        .iter()
        .map(|request| {
            let of = |range: &Range<u64>| {
                chunks
                    .iter()
                    .find(|(_, _, chunk)| chunk.start <= range.start && range.end <= chunk.end)
                    .map(|(row_group, column, _)| (*row_group, *column))
                    .unwrap()
            };
            let first = of(&request[0]);
            assert!(request.iter().all(|range| of(range) == first));
            first
        })
        .collect()
}

/// A selective filter: the decoder evaluates the predicate over all windows
/// of a row group, and requests the output pages of the rows that pass once
/// for each row group.
#[test]
fn test_sparse_filter_requests_the_output_once_per_row_group() {
    let passed = [10, 100, 140, 160, 290];
    for max_batch_page_bytes in [None, Some(12_000)] {
        let mut builder = builder(&TWO_ROW_GROUPS).with_row_filter(id_in(&TWO_ROW_GROUPS, &passed));
        if let Some(max_batch_page_bytes) = max_batch_page_bytes {
            builder = builder.with_max_batch_page_bytes(max_batch_page_bytes);
        }
        let run = run(&TWO_ROW_GROUPS, builder);
        // One batch for each row group
        assert_eq!(run.batches, [vec![10, 100, 140], vec![160, 290]]);
        // Windows: 0..64, 64..128, 128..150 and 150..214, 214..278, 278..300
        let row_group_0 = [(0, ID), (0, ID), (0, ID), (0, BLOB)];
        let row_group_1 = [(1, ID), (1, ID), (1, ID), (1, BLOB)];
        assert_eq!(
            request_columns(&TWO_ROW_GROUPS, &run.requests),
            [row_group_0, row_group_1].concat(),
            "{max_batch_page_bytes:?}"
        );
    }

    // The exact requests in one row group
    let passed = [10, 100, 290];
    let run = run(
        &UNIFORM,
        builder(&UNIFORM).with_row_filter(id_in(&UNIFORM, &passed)),
    );
    assert_eq!(run.batches, [passed.to_vec()]);
    let windows = windows();
    let windows: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
    let mut expected = new_pages(&UNIFORM, ID, &windows);
    expected.push(pages_of(&UNIFORM, &[BLOB], &passed));
    assert_eq!(run.requests, expected);
}

/// A column that only the predicate reads: the decoder releases its pages
/// after each window, also while it looks ahead. It holds the predicate
/// pages of about one window, and not the column chunk.
#[test]
fn test_look_ahead_releases_the_pages_of_predicate_only_columns() {
    let passed = [10, 100, 290];
    // The rows that pass have a blob of 17 bytes, the others of 16
    let file = write_file(NUM_ROWS, |row| 16 + usize::from(passed.contains(&row)));
    let run = run(
        &file,
        builder(&file)
            .with_projection(mask(&file, [ID]))
            .with_row_filter(predicate(&file, BLOB, |batch, row| {
                blob_len(batch, row) > 16
            })),
    );
    assert_eq!(run.batches, [passed.to_vec()]);
    // One output request, after the predicate requests of all windows
    assert_eq!(run.requests.last(), Some(&pages_of(&file, &[ID], &passed)));
    assert_eq!(run.requests.len(), windows().len() + 1);

    let window_bytes = windows()
        .iter()
        .map(|window| len(&pages_of(&file, &[BLOB], window)))
        .max()
        .unwrap();
    let all_rows: Vec<usize> = (0..NUM_ROWS).collect();
    let chunk_bytes = len(&pages_of(&file, &[BLOB], &all_rows));
    let output_bytes = len(&pages_of(&file, &[ID], &passed));
    assert!(
        run.peak_buffered <= window_bytes + output_bytes,
        "{} > {window_bytes} + {output_bytes} (column chunk: {chunk_bytes})",
        run.peak_buffered
    );
}

/// A filter that passes half of the rows: the look ahead ends when the rows
/// that pass fill a batch. Each output request holds the pages of one batch.
#[test]
fn test_dense_filter_requests_the_output_of_one_batch() {
    let filter = || {
        predicate(&UNIFORM, ID, |batch, row| {
            id_is(batch, row, |id| id % 2 == 0)
        })
    };
    let run = run(&UNIFORM, builder(&UNIFORM).with_row_filter(filter()));
    let passed: Vec<usize> = (0..NUM_ROWS).step_by(2).collect();
    let batches: Vec<Vec<usize>> = passed.chunks(BATCH_SIZE).map(<[usize]>::to_vec).collect();
    assert_eq!(run.batches, batches);

    // Two windows fill a batch
    let windows = windows();
    let windows: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
    let batches: Vec<&[usize]> = batches.iter().map(Vec::as_slice).collect();
    let predicate_requests = new_pages(&UNIFORM, ID, &windows);
    let output_requests = new_pages(&UNIFORM, BLOB, &batches);
    let expected = [
        &predicate_requests[0],
        &predicate_requests[1],
        &output_requests[0],
        &predicate_requests[2],
        &predicate_requests[3],
        &output_requests[1],
        &predicate_requests[4],
        &output_requests[2],
    ];
    assert_eq!(run.requests.iter().collect::<Vec<_>>(), expected);
}

/// The last windows of the row group pass no row. The decoder still
/// requests the output pages of the rows that passed before, and returns
/// them.
#[test]
fn test_last_window_without_rows_returns_the_pending_rows() {
    let passed = [10, 100];
    for max_batch_page_bytes in [None, Some(12_000)] {
        let mut builder = builder(&UNIFORM).with_row_filter(id_in(&UNIFORM, &passed));
        if let Some(max_batch_page_bytes) = max_batch_page_bytes {
            builder = builder.with_max_batch_page_bytes(max_batch_page_bytes);
        }
        let run = run(&UNIFORM, builder);
        assert_eq!(run.batches, [passed.to_vec()], "{max_batch_page_bytes:?}");
        let windows = windows();
        let windows: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
        let mut expected = new_pages(&UNIFORM, ID, &windows);
        expected.push(pages_of(&UNIFORM, &[BLOB], &passed));
        assert_eq!(run.requests, expected, "{max_batch_page_bytes:?}");
    }
}

/// `id` is a predicate column and an output column. The decoder holds its
/// pages from the first row that passed on. With a byte limit, the look
/// ahead ends when these pages reach the limit.
#[test]
fn test_column_of_a_predicate_and_the_output_ends_the_look_ahead() {
    let max_batch_page_bytes = 1_000;
    let passed = [0, 299];
    let run = run(
        &UNIFORM,
        builder(&UNIFORM)
            .with_row_filter(id_in(&UNIFORM, &passed))
            .with_max_batch_page_bytes(max_batch_page_bytes),
    );
    // The output pages of the two rows do not fit in one batch
    assert_eq!(run.batches, [[0], [299]]);
    assert_eq!(
        run.batches,
        expected_batches(&UNIFORM, &[ID, BLOB], &passed, max_batch_page_bytes)
    );

    // The windows of 64 rows fit in the limit
    let all_rows: Vec<usize> = (0..NUM_ROWS).collect();
    let windows = expected_batches(&UNIFORM, &[ID], &all_rows, max_batch_page_bytes);
    assert_eq!(windows, self::windows());
    let windows: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
    // The `id` pages of rows 0..64 fit in the limit, and those of rows
    // 0..128 do not
    assert!(len(&pages_of(&UNIFORM, &[ID], windows[0])) <= max_batch_page_bytes);
    let first_two: Vec<usize> = (0..128).collect();
    assert!(len(&pages_of(&UNIFORM, &[ID], &first_two)) > max_batch_page_bytes);

    // The look ahead ends before the third window
    let predicate_requests = new_pages(&UNIFORM, ID, &windows);
    let expected = [
        &predicate_requests[0],
        &predicate_requests[1],
        &pages_of(&UNIFORM, &[BLOB], &[0]),
        &predicate_requests[2],
        &predicate_requests[3],
        &predicate_requests[4],
        &pages_of(&UNIFORM, &[BLOB], &[299]),
    ];
    assert_eq!(run.requests.iter().collect::<Vec<_>>(), expected);
    assert!(
        run.peak_buffered <= 2 * max_batch_page_bytes,
        "{}",
        run.peak_buffered
    );

    // With a large limit, the look ahead holds all `id` pages of the row
    // group, and requests the output pages once
    let run = self::run(
        &UNIFORM,
        builder(&UNIFORM)
            .with_row_filter(id_in(&UNIFORM, &passed))
            .with_max_batch_page_bytes(1_000_000),
    );
    let output_requests = request_columns(&UNIFORM, &run.requests)
        .into_iter()
        .filter(|column| *column == (0, BLOB))
        .count();
    assert_eq!(output_requests, 1);
}

/// The look ahead changes the requests, not the rows. Without a byte limit,
/// the batches are equal to those of [`RequestGranularity::RowGroup`].
#[test]
fn test_look_ahead_returns_the_row_group_output() {
    type Filter = fn(&Bytes) -> RowFilter;
    let filters: [Filter; 4] = [
        |file| id_in(file, &[10, 100, 140, 160, 290]),
        |file| id_in(file, &[0, 1, 2, 3]),
        |file| predicate(file, ID, |batch, row| id_is(batch, row, |id| id % 3 == 0)),
        |file| predicate(file, ID, |batch, row| id_is(batch, row, |id| id % 50 < 7)),
    ];
    for file in [&*UNIFORM, &*SKEWED, &*TWO_ROW_GROUPS] {
        for (idx, filter) in filters.iter().enumerate() {
            let row_group = run(
                file,
                builder(file)
                    .with_request_granularity(RequestGranularity::RowGroup)
                    .with_row_filter(filter(file)),
            );
            let batch = run(file, builder(file).with_row_filter(filter(file)));
            assert_eq!(batch.batches, row_group.batches, "filter {idx}");
            for max_batch_page_bytes in [0, 1_000, 12_000] {
                let limited = run(
                    file,
                    builder(file)
                        .with_row_filter(filter(file))
                        .with_max_batch_page_bytes(max_batch_page_bytes),
                );
                assert_eq!(
                    limited.batches.concat(),
                    row_group.batches.concat(),
                    "filter {idx}, {max_batch_page_bytes}"
                );
            }
        }
    }
}

/// With a byte limit, the look ahead ends when the output pages of the rows
/// that passed reach the limit, and not only at `batch_size` rows. `id` is
/// a predicate column and an output column, so the decoder holds its pages
/// while it looks ahead. On [`SKEWED`], the sparse filter passes rows 100,
/// 102 and 104 in the second window. Their `blob` pages reach the limit, so
/// the look ahead ends there and the decoder holds fewer `id` pages. Without
/// this rule, the decoder looks ahead to the end of the row group: one
/// request less, but a peak of 13,150 bytes.
#[test]
fn test_output_pages_end_the_look_ahead() {
    let max_batch_page_bytes = 12_000;
    let sparse_rows = [10, 100, 102, 104, 106, 205, 290];
    let cases = [
        (
            predicate(&SKEWED, ID, |batch, row| {
                id_is(batch, row, |id| id % 2 == 0)
            }),
            (0..NUM_ROWS).step_by(2).collect::<Vec<_>>(),
            11_181,
            11,
        ),
        (
            id_in(&SKEWED, &sparse_rows),
            sparse_rows.to_vec(),
            11_718,
            9,
        ),
    ];
    for (filter, passed, peak, requests) in cases {
        let run = run(
            &SKEWED,
            builder(&SKEWED)
                .with_row_filter(filter)
                .with_max_batch_page_bytes(max_batch_page_bytes),
        );
        assert_eq!(run.batches.concat(), passed);
        assert_eq!(
            (run.peak_buffered, run.requests.len()),
            (peak, requests),
            "{:?}",
            passed.first()
        );
    }
}

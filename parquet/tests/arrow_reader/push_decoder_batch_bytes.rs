// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tests for [`ParquetPushDecoderBuilder::with_max_batch_page_bytes`]: the byte
//! limit of a batch of [`RequestGranularity::Batch`].
//!
//! The fuzz tests in [`push_decoder_equivalence`](super::push_decoder_equivalence)
//! check that a decoder with a byte limit returns the same rows. The tests
//! here check where the batches end and which ranges the decoder requests.

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use bytes::Bytes;
use parquet::DecodeResult;
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, RowFilter, RowSelection, RowSelector,
};
use parquet::arrow::push_decoder::{ParquetPushDecoderBuilder, PlannedRange, RequestGranularity};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::properties::WriterProperties;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

pub(super) const BATCH_SIZE: usize = 64;
pub(super) const NUM_ROWS: usize = 300;
/// Leaf column indexes.
pub(super) const ID: usize = 0;
pub(super) const BLOB: usize = 1;

/// [`NUM_ROWS`] rows in row groups of `row_group_rows` rows, without
/// dictionary pages and without compression. Columns: `id` (Int64, the row
/// number) and `blob` (Utf8, of `blob_len(row)` bytes). A data page ends
/// after 20 rows, or after the row that makes it larger than 1000 bytes.
pub(super) fn write_file(row_group_rows: usize, blob_len: impl Fn(usize) -> usize) -> Bytes {
    let id: ArrayRef = Arc::new(Int64Array::from_iter_values(0..NUM_ROWS as i64));
    let blob: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..NUM_ROWS).map(|row| "x".repeat(blob_len(row))),
    ));
    let batch = RecordBatch::try_from_iter(vec![("id", id), ("blob", blob)]).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(20)
        .set_data_page_size_limit(1000)
        // The writer checks the page limits after each write batch
        .set_write_batch_size(1)
        .set_max_row_group_row_count(Some(row_group_rows))
        .build();
    let mut buffer = vec![];
    let mut writer = ArrowWriter::try_new(&mut buffer, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buffer)
}

/// Rows 100..110 and row 205 have a blob of 5000 bytes, each in a page of
/// its own. The other rows have a blob of 16 bytes, 20 rows in a page.
pub(super) static SKEWED: LazyLock<Bytes> = LazyLock::new(|| {
    write_file(NUM_ROWS, |row| match row {
        100..110 | 205 => 5000,
        _ => 16,
    })
});

/// Each row has a blob of 16 bytes.
pub(super) static UNIFORM: LazyLock<Bytes> = LazyLock::new(|| write_file(NUM_ROWS, |_| 16));

pub(super) fn load(file: &Bytes, policy: PageIndexPolicy) -> ArrowReaderMetadata {
    let options = ArrowReaderOptions::new().with_page_index_policy(policy);
    ArrowReaderMetadata::load(file, options).unwrap()
}

pub(super) fn builder(file: &Bytes) -> ParquetPushDecoderBuilder {
    ParquetPushDecoderBuilder::new_with_metadata(load(file, PageIndexPolicy::Required))
        .with_request_granularity(RequestGranularity::Batch)
        .with_batch_size(BATCH_SIZE)
}

pub(super) fn mask(file: &Bytes, leaves: impl IntoIterator<Item = usize>) -> ProjectionMask {
    let metadata = load(file, PageIndexPolicy::Skip);
    ProjectionMask::leaves(metadata.metadata().file_metadata().schema_descr(), leaves)
}

/// The data pages of a column of the only row group: the rows and the byte
/// range of each page.
pub(super) fn pages(file: &Bytes, column: usize) -> Vec<(Range<usize>, Range<u64>)> {
    let metadata = load(file, PageIndexPolicy::Required);
    let page_index = metadata.metadata().page_index_for_row_group(0);
    let locations = page_index.page_locations(column).unwrap();
    locations
        .iter()
        .enumerate()
        .map(|(idx, page)| {
            let end = locations
                .get(idx + 1)
                .map_or(NUM_ROWS, |next| next.first_row_index as usize);
            let offset = page.offset as u64;
            (
                page.first_row_index as usize..end,
                offset..offset + page.compressed_page_size as u64,
            )
        })
        .collect()
}

/// The byte ranges of the pages of `columns` that hold a row of `rows`.
pub(super) fn pages_of(file: &Bytes, columns: &[usize], rows: &[usize]) -> Vec<Range<u64>> {
    let mut ranges: Vec<Range<u64>> = columns
        .iter()
        .flat_map(|column| pages(file, *column))
        .filter(|(page_rows, _)| rows.iter().any(|row| page_rows.contains(row)))
        .map(|(_, range)| range)
        .collect();
    ranges.sort_by_key(|range| range.start);
    ranges
}

pub(super) fn len(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|range| range.end - range.start).sum()
}

/// The batches that a byte limit gives for `rows` without predicates, by
/// the definition: a batch is the longest run of at most [`BATCH_SIZE`] rows
/// whose pages fit in `max_batch_page_bytes`, or that needs no more pages than
/// its first row.
pub(super) fn expected_batches(
    file: &Bytes,
    columns: &[usize],
    rows: &[usize],
    max_batch_page_bytes: u64,
) -> Vec<Vec<usize>> {
    let mut batches = vec![];
    let mut rows = rows;
    while !rows.is_empty() {
        let bytes = |n: usize| len(&pages_of(file, columns, &rows[..n]));
        let n = (1..=rows.len().min(BATCH_SIZE))
            .take_while(|n| bytes(*n) <= max_batch_page_bytes || bytes(*n) == bytes(1))
            .last()
            .unwrap();
        batches.push(rows[..n].to_vec());
        rows = &rows[n..];
    }
    batches
}

/// What a decode run did.
#[derive(Debug, Default)]
pub(super) struct Run {
    /// The `id` values of each batch.
    pub(super) batches: Vec<Vec<usize>>,
    /// The ranges of each `NeedsData`, sorted.
    pub(super) requests: Vec<Vec<Range<u64>>>,
    /// The most bytes that the decoder buffered.
    pub(super) peak_buffered: u64,
}

impl Run {
    pub(super) fn batch_rows(&self) -> Vec<usize> {
        self.batches.iter().map(Vec::len).collect()
    }
}

/// Decode `file`, pushing exactly the requested ranges. The output must
/// have the `id` column first.
pub(super) fn run(file: &Bytes, builder: ParquetPushDecoderBuilder) -> Run {
    let mut decoder = builder.build().unwrap();
    let mut run = Run::default();
    loop {
        match decoder.try_decode().unwrap() {
            DecodeResult::NeedsData(mut ranges) => {
                let data = ranges
                    .iter()
                    .map(|r| file.slice(r.start as usize..r.end as usize))
                    .collect();
                decoder.push_ranges(ranges.clone(), data).unwrap();
                run.peak_buffered = run.peak_buffered.max(decoder.buffered_bytes());
                ranges.sort_by_key(|range| range.start);
                run.requests.push(ranges);
            }
            DecodeResult::Data(batch) => {
                let ids = batch.column(0).as_primitive::<Int64Type>();
                run.batches
                    .push(ids.values().iter().map(|id| *id as usize).collect());
            }
            DecodeResult::Finished => break,
        }
    }
    assert_eq!(decoder.buffered_bytes(), 0);
    run
}

/// A predicate on one column that passes the rows where `keep(value)`.
pub(super) fn predicate(
    file: &Bytes,
    column: usize,
    keep: impl Fn(&RecordBatch, usize) -> bool + Send + 'static,
) -> RowFilter {
    RowFilter::new(vec![Box::new(ArrowPredicateFn::new(
        mask(file, [column]),
        move |batch: RecordBatch| {
            Ok((0..batch.num_rows())
                .map(|row| Some(keep(&batch, row)))
                .collect::<BooleanArray>())
        },
    ))])
}

pub(super) fn id_is(batch: &RecordBatch, row: usize, keep: impl Fn(i64) -> bool) -> bool {
    keep(batch.column(0).as_primitive::<Int64Type>().value(row))
}

pub(super) fn blob_len(batch: &RecordBatch, row: usize) -> usize {
    batch.column(0).as_string::<i32>().value(row).len()
}

#[test]
fn test_file_layout() {
    // 15 pages of 20 rows
    let id_pages = pages(&SKEWED, ID);
    assert_eq!(id_pages.len(), 15);
    assert!(
        id_pages
            .iter()
            .all(|(rows, range)| rows.len() == 20 && range.end - range.start < 250)
    );
    // A large row ends its page
    let blob_rows: Vec<_> = pages(&SKEWED, BLOB)
        .into_iter()
        .map(|(rows, _)| rows)
        .collect();
    let mut expected = vec![0..20, 20..40, 40..60, 60..80, 80..100];
    expected.extend((100..110).map(|row| row..row + 1));
    expected.extend([110..130, 130..150, 150..170, 170..190, 190..206]);
    expected.extend([206..226, 226..246, 246..266, 266..286, 286..300]);
    assert_eq!(blob_rows, expected);
    for (rows, range) in pages(&SKEWED, BLOB) {
        let bytes = range.end - range.start;
        match rows.start {
            100..110 | 190 => assert!((5000..5500).contains(&bytes), "{rows:?}: {bytes}"),
            _ => assert!(bytes < 500, "{rows:?}: {bytes}"),
        }
    }
}

/// Mostly small rows and some large rows: only the batches with large rows
/// have fewer rows.
#[test]
fn test_skewed_rows_end_a_batch_at_the_byte_limit() {
    let all_rows: Vec<usize> = (0..NUM_ROWS).collect();
    for max_batch_page_bytes in [12_000, 6_000, 1_000] {
        let run = run(
            &SKEWED,
            builder(&SKEWED).with_max_batch_page_bytes(max_batch_page_bytes),
        );
        let expected = expected_batches(&SKEWED, &[ID, BLOB], &all_rows, max_batch_page_bytes);
        assert_eq!(
            run.batches, expected,
            "max_batch_page_bytes = {max_batch_page_bytes}"
        );
        // Each request holds the pages of the batch that the decoder does
        // not hold yet: the pages of the batch, without the pages of the
        // batch before it.
        let mut held: Vec<Range<u64>> = vec![];
        let mut requests = run.requests.iter();
        for batch in &expected {
            let pages = pages_of(&SKEWED, &[ID, BLOB], batch);
            let new: Vec<_> = pages
                .iter()
                .filter(|p| !held.contains(p))
                .cloned()
                .collect();
            if !new.is_empty() {
                assert_eq!(requests.next(), Some(&new), "batch {:?}", batch.first());
            }
            held = pages;
        }
        assert_eq!(requests.next(), None);
    }

    let run = run(&SKEWED, builder(&SKEWED).with_max_batch_page_bytes(12_000));
    // 20 small rows are a page of about 200 bytes of `id` and one of about
    // 400 bytes of `blob`. A large row is a page of about 5000 bytes, so
    // two of them fit in a batch.
    //
    // | Batch | Rows | Ends because |
    // |---|---|---|
    // | 0 | 0..64 | 64 rows |
    // | 1 | 64..102 | row 102 is the third large row |
    // | 2 to 4 | 102..104, 104..106, 106..108 | two large rows |
    // | 5 | 108..160 | two large rows, and row 160 needs a new page of `id` |
    // | 6, 7 | 160..224, 224..288 | 64 rows. Row 205 is one large row |
    // | 8 | 288..300 | end of the row group |
    assert_eq!(run.batch_rows(), [64, 38, 2, 2, 2, 52, 64, 64, 12]);
    // The decoder holds the pages of one batch, and the page of each column
    // that also holds rows of the next batch.
    assert!(run.peak_buffered <= 12_000 + 500, "{}", run.peak_buffered);
}

/// The same scan without the limit requests the pages of the ten large rows
/// at once.
#[test]
fn test_skewed_rows_without_a_limit() {
    let run = run(&SKEWED, builder(&SKEWED));
    assert_eq!(run.batch_rows(), [64, 64, 64, 64, 44]);
    assert!(run.peak_buffered > 50_000, "{}", run.peak_buffered);
}

/// Small rows: the limit changes nothing.
#[test]
fn test_uniform_small_rows_keep_the_batch_size() {
    let without = run(&UNIFORM, builder(&UNIFORM));
    let with = run(
        &UNIFORM,
        builder(&UNIFORM).with_max_batch_page_bytes(12_000),
    );
    assert_eq!(with.batch_rows(), [64, 64, 64, 64, 44]);
    assert_eq!(with.batches, without.batches);
    assert_eq!(with.requests, without.requests);
}

/// A limit smaller than one page: a batch holds the pages of its first row
/// and all rows of these pages, and not one row.
#[test]
fn test_one_page_larger_than_the_limit() {
    let run = run(&UNIFORM, builder(&UNIFORM).with_max_batch_page_bytes(100));
    // A page has 20 rows in both columns
    assert_eq!(run.batch_rows(), [20; 15]);
    let expected: Vec<Vec<Range<u64>>> = (0..15)
        .map(|page| pages_of(&UNIFORM, &[ID, BLOB], &[page * 20]))
        .collect();
    assert_eq!(run.requests, expected);
    assert!(expected.iter().all(|request| len(request) > 100));

    // A limit of 0 is the same
    let zero = self::run(&UNIFORM, builder(&UNIFORM).with_max_batch_page_bytes(0));
    assert_eq!(zero.batches, run.batches);
    assert_eq!(zero.requests, run.requests);

    // One row that is larger than the limit is a batch of one row
    let run = self::run(&SKEWED, builder(&SKEWED).with_max_batch_page_bytes(1_000));
    assert_eq!(
        run.batches[5..15],
        (100..110).map(|row| vec![row]).collect::<Vec<_>>()
    );
    assert!(run.peak_buffered < 5_500 + 250, "{}", run.peak_buffered);
}

/// A predicate on a small column and an output of large rows. The windows
/// have `batch_size` rows, and the limit ends the batches at the output
/// pages of the rows that pass.
#[test]
fn test_row_filter_limits_the_output_pages() {
    let max_batch_page_bytes = 12_000;
    let filter = || {
        predicate(&SKEWED, ID, |batch, row| {
            id_is(batch, row, |id| id % 2 == 0)
        })
    };
    let run = run(
        &SKEWED,
        builder(&SKEWED)
            .with_row_filter(filter())
            .with_max_batch_page_bytes(max_batch_page_bytes),
    );
    let passed: Vec<usize> = (0..NUM_ROWS).filter(|row| row % 2 == 0).collect();
    assert_eq!(run.batches.concat(), passed);
    // Rows 100, 102, 104, 106 and 108 are large. A batch ends before the
    // third of them: rows 0..=100, 102..=104, 106..=158. Then the batches
    // have 64 rows again.
    assert_eq!(run.batch_rows(), [51, 2, 27, 64, 6]);
    assert_eq!(run.batches[1], [102, 104]);
    for batch in &run.batches {
        let bytes = len(&pages_of(&SKEWED, &[ID, BLOB], batch));
        assert!(
            bytes <= max_batch_page_bytes,
            "{:?}: {bytes}",
            batch.first()
        );
    }
    assert!(
        run.requests
            .iter()
            .all(|request| len(request) <= max_batch_page_bytes)
    );
    assert!(
        run.peak_buffered <= max_batch_page_bytes + 500,
        "{}",
        run.peak_buffered
    );
}

/// A predicate on a column of large rows that passes few rows, and a small
/// output column. The limit ends the windows at the predicate pages. The
/// batches have the rows of many windows.
#[test]
fn test_row_filter_limits_the_predicate_pages() {
    let max_batch_page_bytes = 12_000;
    let filter = || predicate(&SKEWED, BLOB, |batch, row| blob_len(batch, row) > 1000);
    let run = run(
        &SKEWED,
        builder(&SKEWED)
            .with_projection(mask(&SKEWED, [ID]))
            .with_row_filter(filter())
            .with_max_batch_page_bytes(max_batch_page_bytes),
    );
    // The 11 large rows are one batch
    let large: Vec<usize> = (100..110).chain([205]).collect();
    assert_eq!(run.batches, [large]);

    // The windows, by the definition of the limit for the predicate column
    let all_rows: Vec<usize> = (0..NUM_ROWS).collect();
    let windows = expected_batches(&SKEWED, &[BLOB], &all_rows, max_batch_page_bytes);
    assert_eq!(
        windows.iter().map(Vec::len).collect::<Vec<_>>(),
        [64, 38, 2, 2, 2, 64, 64, 64]
    );
    // The decoder requests the predicate pages of each window that it does
    // not hold yet
    let blob_pages: Vec<Range<u64>> = pages(&SKEWED, BLOB).into_iter().map(|(_, r)| r).collect();
    let mut predicate_requests = run
        .requests
        .iter()
        .filter(|request| blob_pages.contains(&request[0]));
    let mut held: Vec<Range<u64>> = vec![];
    for window in &windows {
        let pages = pages_of(&SKEWED, &[BLOB], window);
        let new: Vec<_> = pages
            .iter()
            .filter(|p| !held.contains(p))
            .cloned()
            .collect();
        if !new.is_empty() {
            assert_eq!(
                predicate_requests.next(),
                Some(&new),
                "{:?}",
                window.first()
            );
        }
        held = pages;
    }
    assert_eq!(predicate_requests.next(), None);
    assert!(
        run.requests
            .iter()
            .all(|request| len(request) <= max_batch_page_bytes)
    );
    // The predicate pages of one window, and one page of `id`
    assert!(
        run.peak_buffered <= max_batch_page_bytes + 250,
        "{}",
        run.peak_buffered
    );

    // Without the limit, the first window holds all ten large rows
    let unlimited = self::run(
        &SKEWED,
        builder(&SKEWED)
            .with_projection(mask(&SKEWED, [ID]))
            .with_row_filter(filter()),
    );
    assert_eq!(unlimited.batches, run.batches);
    assert!(
        unlimited.peak_buffered > 50_000,
        "{}",
        unlimited.peak_buffered
    );
}

/// A predicate on a column of large rows that is also in the output. The
/// predicate cache reads a column in batches of `batch_size` rows, so the
/// decoder does not use it for a row group whose cached columns are larger
/// than the limit.
#[test]
fn test_row_filter_on_an_output_column() {
    let max_batch_page_bytes = 12_000;
    let filter = || predicate(&SKEWED, BLOB, |batch, row| blob_len(batch, row) > 1000);
    let builder = || {
        builder(&SKEWED)
            .with_projection(mask(&SKEWED, [ID, BLOB]))
            .with_row_filter(filter())
    };
    let run = self::run(
        &SKEWED,
        builder().with_max_batch_page_bytes(max_batch_page_bytes),
    );
    assert_eq!(run.batch_rows(), [2, 2, 2, 2, 2, 1]);
    assert!(
        run.requests
            .iter()
            .all(|request| len(request) <= max_batch_page_bytes)
    );
    // While the decoder looks ahead, it holds the `blob` pages of the rows
    // that passed, up to the limit, and the predicate pages of one window.
    assert!(
        run.peak_buffered <= 2 * max_batch_page_bytes + 500,
        "{}",
        run.peak_buffered
    );

    // With a row selection, the windows do not start at a multiple of
    // `batch_size` rows. The first window holds rows 10..74.
    let builder = || {
        builder().with_row_selection(RowSelection::from(vec![
            RowSelector::skip(10),
            RowSelector::select(NUM_ROWS - 10),
        ]))
    };
    let chunk = load(&SKEWED, PageIndexPolicy::Skip)
        .metadata()
        .row_group(0)
        .column(BLOB)
        .byte_range()
        .1;
    // The cached column chunk fits in the limit: the decoder uses the
    // cache, and requests the pages of the cache batches of the window:
    // rows 0..64 and 64..128.
    let run = self::run(&SKEWED, builder().with_max_batch_page_bytes(chunk));
    let cache_batches: Vec<usize> = (0..2 * BATCH_SIZE).collect();
    assert_eq!(run.requests[0], pages_of(&SKEWED, &[BLOB], &cache_batches));
    // One byte less: no cache, and only the pages of the window
    let run = self::run(&SKEWED, builder().with_max_batch_page_bytes(chunk - 1));
    let window: Vec<usize> = (10..74).collect();
    assert_eq!(run.requests[0], pages_of(&SKEWED, &[BLOB], &window));
}

/// Without an offset index, the decoder has no page sizes. It requests the
/// column chunks, as without the limit.
#[test]
fn test_without_offset_index_the_limit_does_not_apply() {
    let builder = || {
        ParquetPushDecoderBuilder::new_with_metadata(load(&SKEWED, PageIndexPolicy::Skip))
            .with_request_granularity(RequestGranularity::Batch)
            .with_batch_size(BATCH_SIZE)
    };
    let without = run(&SKEWED, builder());
    let with = run(&SKEWED, builder().with_max_batch_page_bytes(1_000));
    assert_eq!(with.batch_rows(), [64, 64, 64, 64, 44]);
    assert_eq!(with.batches, without.batches);
    assert_eq!(with.requests.len(), 1);
    assert_eq!(with.requests, without.requests);
}

/// A row selection, an offset and a limit remove rows before the decoder
/// counts bytes.
#[test]
fn test_selection_offset_and_limit() {
    let max_batch_page_bytes = 12_000;
    // Rows 90..104 and 108..220
    let selection = RowSelection::from(vec![
        RowSelector::skip(90),
        RowSelector::select(14),
        RowSelector::skip(4),
        RowSelector::select(112),
        RowSelector::skip(80),
    ]);
    let run = run(
        &SKEWED,
        builder(&SKEWED)
            .with_row_selection(selection)
            .with_offset(5)
            .with_limit(100)
            .with_max_batch_page_bytes(max_batch_page_bytes),
    );
    // The offset removes rows 90..95, and the limit the rows from 199 on
    let rows: Vec<usize> = (95..104).chain(108..199).collect();
    assert_eq!(rows.len(), 100);
    assert_eq!(run.batches.concat(), rows);
    assert_eq!(
        run.batches,
        expected_batches(&SKEWED, &[ID, BLOB], &rows, max_batch_page_bytes)
    );
    // Rows 95..102, 102..104, 108..160 and 160..199
    assert_eq!(run.batch_rows(), [7, 2, 52, 39]);
    // The decoder does not request the pages of rows 104..108
    let requested: Vec<Range<u64>> = run.requests.concat();
    for skipped in pages_of(&SKEWED, &[BLOB], &[104, 105, 106, 107]) {
        assert!(!requested.contains(&skipped));
    }
}

/// `scan_plan` lists the ranges of each stage in the order of the requests,
/// also if the limit makes windows of different lengths. The decoder looks
/// ahead with the predicates, so it can request the predicate pages of a
/// later window before the output pages of an earlier one.
#[test]
fn test_scan_plan_has_the_order_of_the_requests() {
    let filters: [(usize, fn() -> RowFilter); 2] = [
        (BLOB, || {
            predicate(&SKEWED, BLOB, |batch, row| blob_len(batch, row) > 0)
        }),
        (ID, || {
            predicate(&SKEWED, ID, |batch, row| {
                id_is(batch, row, |id| id % 2 == 0)
            })
        }),
    ];
    for (idx, (predicate_column, filter)) in filters.into_iter().enumerate() {
        for projection in [vec![ID], vec![BLOB], vec![ID, BLOB]] {
            let builder = || {
                builder(&SKEWED)
                    .with_projection(mask(&SKEWED, projection.clone()))
                    .with_row_filter(filter())
                    .with_max_batch_page_bytes(12_000)
            };
            let plan: Vec<PlannedRange> = builder().build().unwrap().scan_plan().collect();
            let mut decoder = builder().build().unwrap();
            let mut requested = vec![];
            loop {
                match decoder.try_decode().unwrap() {
                    DecodeResult::NeedsData(ranges) => {
                        let data = ranges
                            .iter()
                            .map(|r| SKEWED.slice(r.start as usize..r.end as usize))
                            .collect();
                        requested.extend(ranges.clone());
                        decoder.push_ranges(ranges, data).unwrap();
                    }
                    DecodeResult::Data(_) => {}
                    DecodeResult::Finished => break,
                }
            }
            let positions: Vec<usize> = requested
                .iter()
                .map(|range| {
                    plan.iter()
                        .position(|planned| planned.range == *range)
                        .unwrap()
                })
                .collect();
            for predicate_stage in [true, false] {
                let of_stage: Vec<usize> = positions
                    .iter()
                    .copied()
                    .filter(|position| {
                        (plan[*position].column == predicate_column) == predicate_stage
                    })
                    .collect();
                assert!(
                    of_stage.is_sorted(),
                    "filter {idx}, {projection:?}: {of_stage:?}"
                );
            }
            if idx == 0 {
                // The predicate passes all rows, so the decoder requests
                // all planned ranges
                let mut sorted = positions.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..plan.len()).collect::<Vec<_>>());
            }
        }
    }
}

/// A rebuilt decoder keeps the limit.
#[test]
fn test_into_builder_keeps_the_limit() {
    let decoder = builder(&SKEWED)
        .with_max_batch_page_bytes(12_000)
        .build()
        .unwrap();
    let rebuilt = decoder.into_builder().unwrap();
    let run = run(&SKEWED, rebuilt);
    assert_eq!(run.batch_rows(), [64, 38, 2, 2, 2, 52, 64, 64, 12]);
}

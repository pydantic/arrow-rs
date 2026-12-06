// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The byte limit of [`RequestGranularity::Batch`]. See
//! [`ParquetPushDecoderBuilder::with_max_batch_page_bytes`].
//!
//! The decoder and the [`ScanPlan`] both cut the rows of a row group with
//! the functions of this module, so they agree on the windows.
//!
//! [`RequestGranularity::Batch`]: crate::arrow::push_decoder::RequestGranularity::Batch
//! [`ParquetPushDecoderBuilder::with_max_batch_page_bytes`]: crate::arrow::push_decoder::ParquetPushDecoderBuilder::with_max_batch_page_bytes
//! [`ScanPlan`]: crate::arrow::push_decoder::ScanPlan

use super::{StageSchedule, take_rows};
use crate::arrow::ProjectionMask;
use crate::file::metadata::RowGroupMetaData;
use crate::file::page_index::offset_index::PageLocation;
use std::collections::VecDeque;
use std::ops::Range;

/// The first rows of a list of row ranges whose data pages fit in a number
/// of bytes. See [`rows_within`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Prefix {
    /// The number of rows.
    pub(crate) rows: usize,
    /// The compressed size of the data pages that hold these rows.
    pub(crate) bytes: u64,
}

/// The data pages of one column chunk that hold rows of a list of row
/// ranges, in page order.
struct PageCursor<'a> {
    locations: &'a [PageLocation],
    /// The next page of `locations`.
    page: usize,
    /// The first row range that can have rows in page `page`.
    range: usize,
    /// The page that holds this row does not count.
    counted_row: Option<usize>,
}

impl PageCursor<'_> {
    /// The next page that holds a row of `rows`: the first such row and the
    /// size of the page. Does not pass the page.
    fn peek(&mut self, rows: &[Range<usize>], row_count: usize) -> Option<(usize, u64)> {
        loop {
            let page = self.locations.get(self.page)?;
            let start = page.first_row_index as usize;
            let end = self
                .locations
                .get(self.page + 1)
                .map_or(row_count, |next| next.first_row_index as usize);
            while rows.get(self.range)?.end <= start {
                self.range += 1;
            }
            let range = &rows[self.range];
            if range.start < end {
                let size = match self.counted_row {
                    Some(counted) if (start..end).contains(&counted) => 0,
                    _ => page.compressed_page_size as u64,
                };
                return Some((range.start.max(start), size));
            }
            // Go to the page that holds the first row of `range`
            let passed = self.locations[self.page..]
                .partition_point(|page| page.first_row_index as usize <= range.start);
            self.page += passed.checked_sub(1).filter(|passed| *passed > 0)?;
        }
    }
}

/// Returns the longest prefix of `rows` whose data pages have at most
/// `max_bytes` bytes. `rows` are sorted row ranges of a row group of
/// `row_count` rows. `columns` are the page locations of the column chunks
/// to count.
///
/// A row needs one page of each column, and a page serves all of its rows.
/// Thus the prefix ends before the first row that needs a new page that
/// does not fit:
///
/// ```text
/// max_bytes = 100
///
/// rows:      0     10    20    30    40
/// a pages:   ├── 30 B ───┼── 30 B ───┤
/// b pages:   ├ 20 B ┼ 20 B ┼ 20 B ┼ 20 B ┤
/// bytes:     50     70    120   140
/// prefix:    ████████████  (rows 0..20, 70 bytes)
/// ```
///
/// With `at_least_one_row`, the prefix holds the pages of the first row even
/// if they are larger than `max_bytes`. It then also holds the other rows of
/// these pages, because they need no more bytes.
///
/// `counted_row` is a row before `rows` whose pages the caller counted
/// before. These pages do not count again.
///
/// Dictionary pages do not count. A column chunk needs its dictionary page
/// for all rows, so the size of a prefix does not change it.
pub(crate) fn rows_within<'a>(
    rows: &[Range<usize>],
    row_count: usize,
    columns: impl IntoIterator<Item = &'a [PageLocation]>,
    max_bytes: u64,
    at_least_one_row: bool,
    counted_row: Option<usize>,
) -> Prefix {
    let mut cursors: Vec<PageCursor<'a>> = columns
        .into_iter()
        .map(|locations| PageCursor {
            page: rows.first().map_or(0, |first| {
                locations
                    .partition_point(|page| page.first_row_index as usize <= first.start)
                    .saturating_sub(1)
            }),
            locations,
            range: 0,
            counted_row,
        })
        .collect();
    let mut heads: Vec<Option<(usize, u64)>> = cursors
        .iter_mut()
        .map(|cursor| cursor.peek(rows, row_count))
        .collect();

    let mut bytes = 0;
    let mut required = at_least_one_row;
    // Each turn adds the pages that the next row with a new page needs
    while let Some(row) = heads.iter().flatten().map(|(row, _)| *row).min() {
        let needed: u64 = heads
            .iter()
            .flatten()
            .filter(|(first, _)| *first == row)
            .map(|(_, size)| *size)
            .sum();
        if bytes + needed > max_bytes && !required {
            let rows = rows
                .iter()
                .map(|range| range.end.min(row).saturating_sub(range.start))
                .sum();
            return Prefix { rows, bytes };
        }
        bytes += needed;
        required = false;
        for (cursor, head) in cursors.iter_mut().zip(&mut heads) {
            if head.is_some_and(|(first, _)| first == row) {
                cursor.page += 1;
                *head = cursor.peek(rows, row_count);
            }
        }
    }
    Prefix {
        rows: rows.iter().map(|range| range.end - range.start).sum(),
        bytes,
    }
}

/// The first `n` rows of `ranges`.
pub(crate) fn first_rows(ranges: &VecDeque<Range<usize>>, n: usize) -> Vec<Range<usize>> {
    let mut rows = vec![];
    let mut remaining = n;
    for range in ranges {
        if remaining == 0 {
            break;
        }
        let len = (range.end - range.start).min(remaining);
        rows.push(range.start..range.start + len);
        remaining -= len;
    }
    rows
}

/// Remove and return the rows of the next window of a row group that is
/// decoded with [`RequestGranularity::Batch`].
///
/// A window has `batch_size` rows. With a byte limit, it ends earlier if the
/// data pages of `columns` reach `max_batch_page_bytes`. It has at least one row.
/// `columns` are the page locations of the columns that the first stage of
/// the window reads, for the columns that have an offset index: the columns
/// of the predicates, or the output columns if there are no predicates.
///
/// [`RequestGranularity::Batch`]: crate::arrow::push_decoder::RequestGranularity::Batch
pub(crate) fn take_window<'a>(
    remaining: &mut VecDeque<Range<usize>>,
    row_count: usize,
    batch_size: usize,
    max_batch_page_bytes: Option<u64>,
    columns: impl IntoIterator<Item = &'a [PageLocation]>,
) -> Vec<Range<usize>> {
    let Some(max_bytes) = max_batch_page_bytes else {
        return take_rows(remaining, batch_size);
    };
    let rows = first_rows(remaining, batch_size);
    let window = rows_within(&rows, row_count, columns, max_bytes, true, None);
    take_rows(remaining, window.rows)
}

/// Returns the columns that a row group decoded with
/// [`RequestGranularity::Batch`] reads through the predicate cache, if any.
///
/// The predicate cache reads a cached column in full batches of `batch_size`
/// rows, so the decoder requests all pages of such a batch at once. With a
/// byte limit, the row group uses the cache only if all of its cached column
/// chunks fit in the limit. Then the pages of one cache batch also fit.
///
/// [`RequestGranularity::Batch`]: crate::arrow::push_decoder::RequestGranularity::Batch
pub(crate) fn window_cache_projection<'a>(
    stages: &'a StageSchedule,
    row_group: &RowGroupMetaData,
    max_batch_page_bytes: Option<u64>,
) -> Option<&'a ProjectionMask> {
    let cache_projection = stages.cache_projection()?;
    let Some(max_bytes) = max_batch_page_bytes else {
        return Some(cache_projection);
    };
    let cached_bytes: u64 = row_group
        .columns()
        .iter()
        .enumerate()
        .filter(|(column_idx, _)| cache_projection.leaf_included(*column_idx))
        .map(|(_, column)| column.byte_range().1)
        .sum();
    (cached_bytes <= max_bytes).then_some(cache_projection)
}

#[cfg(test)]
#[expect(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    /// Pages of `rows_per_page` rows and `size` bytes for `row_count` rows.
    fn pages(row_count: usize, rows_per_page: usize, size: i32) -> Vec<PageLocation> {
        (0..row_count)
            .step_by(rows_per_page)
            .enumerate()
            .map(|(idx, first_row)| PageLocation {
                offset: idx as i64 * size as i64,
                compressed_page_size: size,
                first_row_index: first_row as i64,
            })
            .collect()
    }

    fn prefix(rows: usize, bytes: u64) -> Prefix {
        Prefix { rows, bytes }
    }

    #[test]
    fn prefix_ends_before_the_row_whose_pages_do_not_fit() {
        let a = pages(40, 20, 30);
        let b = pages(40, 10, 20);
        let columns = || [a.as_slice(), b.as_slice()];
        // The example of `rows_within`
        assert_eq!(
            rows_within(&[0..40], 40, columns(), 100, true, None),
            prefix(20, 70)
        );
        assert_eq!(
            rows_within(&[0..40], 40, columns(), 69, true, None),
            prefix(10, 50)
        );
        assert_eq!(
            rows_within(&[0..40], 40, columns(), 120, true, None),
            prefix(30, 120)
        );
        assert_eq!(
            rows_within(&[0..40], 40, columns(), 140, true, None),
            prefix(40, 140)
        );
        // The pages of row 20 are a1 and b2
        assert_eq!(
            rows_within(&[20..40], 40, columns(), 50, true, None),
            prefix(10, 50)
        );
    }

    #[test]
    fn prefix_holds_the_first_row_only_if_required() {
        let a = pages(40, 10, 30);
        // One page is larger than the limit. The prefix holds all rows of
        // the page.
        assert_eq!(
            rows_within(&[5..40], 40, [a.as_slice()], 10, true, None),
            prefix(5, 30)
        );
        assert_eq!(
            rows_within(&[5..40], 40, [a.as_slice()], 10, false, None),
            prefix(0, 0)
        );
        assert_eq!(
            rows_within(&[5..40], 40, [a.as_slice()], 0, true, None),
            prefix(5, 30)
        );
    }

    #[test]
    fn prefix_counts_only_the_pages_of_the_rows() {
        let a = pages(100, 10, 30);
        // Rows 0..5 are in page 0, rows 55..60 in page 5, rows 95..100 in
        // page 9. The pages between them do not count.
        let rows = [0..5, 55..60, 95..100];
        assert_eq!(
            rows_within(&rows, 100, [a.as_slice()], 90, true, None),
            prefix(15, 90)
        );
        assert_eq!(
            rows_within(&rows, 100, [a.as_slice()], 89, true, None),
            prefix(10, 60)
        );
        // A range that starts in the middle of a page and ends in another
        assert_eq!(
            rows_within(&[5..25], 100, [a.as_slice()], 60, true, None),
            prefix(15, 60)
        );
    }

    #[test]
    fn prefix_does_not_count_the_page_of_a_counted_row() {
        let a = pages(40, 10, 30);
        // Row 14 is in page 1, which holds rows 15..20
        let rows = [15..40];
        assert_eq!(
            rows_within(&rows, 40, [a.as_slice()], 30, false, Some(14)),
            prefix(15, 30)
        );
        assert_eq!(
            rows_within(&rows, 40, [a.as_slice()], 29, false, Some(14)),
            prefix(5, 0)
        );
        assert_eq!(
            rows_within(&rows, 40, [a.as_slice()], 29, false, None),
            prefix(0, 0)
        );
    }

    #[test]
    fn prefix_without_page_locations_holds_all_rows() {
        assert_eq!(
            rows_within(&[0..5, 7..9], 10, [], 0, false, None),
            prefix(7, 0)
        );
    }

    #[test]
    fn window_has_at_most_batch_size_rows() {
        let a = pages(100, 10, 30);
        let mut remaining: VecDeque<_> = [0..100].into();
        let window = take_window(&mut remaining, 100, 25, Some(1000), [a.as_slice()]);
        assert_eq!(window, vec![0..25]);
        // Rows 25..30 are in page 2, which the limit requires. Page 3 fits.
        let window = take_window(&mut remaining, 100, 25, Some(60), [a.as_slice()]);
        assert_eq!(window, vec![25..40]);
        let window = take_window(&mut remaining, 100, 25, None, [a.as_slice()]);
        assert_eq!(window, vec![40..65]);
        assert_eq!(remaining, VecDeque::from([65..100]));
    }
}

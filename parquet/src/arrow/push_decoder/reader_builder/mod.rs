// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

mod data;
mod filter;
mod stages;
mod window;

use crate::arrow::ProjectionMask;
use crate::arrow::array_reader::{ArrayReader, ArrayReaderBuilder, CacheOptions, RowGroupCache};
use crate::arrow::arrow_reader::metrics::ArrowReaderMetrics;
use crate::arrow::arrow_reader::selection::{LoadedRowRanges, RowSelectionStrategy};
use crate::arrow::arrow_reader::{
    ParquetRecordBatchReader, PredicateOptions, ReadPlanBuilder, RowFilter, RowSelection,
    RowSelectionPolicy, consume_record_batch,
};
use crate::arrow::in_memory_row_group::{ColumnChunkData, InMemoryRowGroup};
use crate::arrow::push_decoder::RequestGranularity;
use crate::arrow::push_decoder::reader_builder::data::DataRequestBuilder;
use crate::arrow::push_decoder::reader_builder::filter::CacheInfo;
use crate::arrow::push_decoder::scan_plan::{
    BudgetedReadPlan, RowBudget, RowGroupFrontier, ScanPlanBuilder,
};
use crate::arrow::schema::ParquetField;
use crate::errors::ParquetError;
use crate::file::metadata::page_index::RowGroupPageIndex;
use crate::file::metadata::{ColumnChunkMetaData, ParquetMetaData};
use crate::util::push_buffers::{PushBuffers, SharedPushBuffers};
use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBufferBuilder;
use arrow_select::filter::{filter_record_batch, prep_null_mask_filter};
use bytes::Bytes;
use data::DataRequest;
use filter::AdvanceResult;
use filter::FilterInfo;
pub(crate) use stages::{Stage, StageSchedule};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, RwLock};
use window::{first_rows, rows_within};
pub(crate) use window::{take_window, window_cache_projection};

/// The current row group being read, its read plan, and its offset/limit budget.
#[derive(Debug)]
struct RowGroupInfo {
    row_group_idx: usize,
    row_count: usize,
    plan_builder: ReadPlanBuilder,
    budget: RowBudget,
    /// `Some` with [`RequestGranularity::Batch`], from the first window on.
    /// Then `plan_builder` holds the selection of the current window only.
    windows: Option<Box<Windows>>,
}

/// This is the inner state machine for reading a single row group.
#[derive(Debug)]
enum RowGroupDecoderState {
    Start {
        row_group_info: RowGroupInfo,
    },
    /// Planning filters, but haven't yet requested data to evaluate them
    Filters {
        row_group_info: RowGroupInfo,
        /// Any previously read column chunk data from prior filters
        column_chunks: Option<Vec<Option<Arc<ColumnChunkData>>>>,
        filter_info: FilterInfo,
    },
    /// Needs data to evaluate current filter
    WaitingOnFilterData {
        row_group_info: RowGroupInfo,
        filter_info: FilterInfo,
        data_request: DataRequest,
    },
    /// Know what data to actually read, after all predicates
    StartData {
        row_group_info: RowGroupInfo,
        /// Any previously read column chunk data from the filtering phase
        column_chunks: Option<Vec<Option<Arc<ColumnChunkData>>>>,
        /// Any cached filter results
        cache_info: Option<CacheInfo>,
    },
    /// Needs data to proceed with reading the output
    ///
    /// With [`RequestGranularity::Batch`], `data_request` holds only the
    /// output pages of the current window. See [`Windows`].
    WaitingOnData {
        row_group_info: RowGroupInfo,
        data_request: DataRequest,
        /// Any cached filter results
        cache_info: Option<CacheInfo>,
    },
    /// Finished (or not yet started) reading this group
    Finished,
}

impl RowGroupDecoderState {
    /// The index of the row group, if one is active.
    fn row_group_idx(&self) -> Option<usize> {
        match self {
            Self::Start { row_group_info }
            | Self::Filters { row_group_info, .. }
            | Self::WaitingOnFilterData { row_group_info, .. }
            | Self::StartData { row_group_info, .. }
            | Self::WaitingOnData { row_group_info, .. } => Some(row_group_info.row_group_idx),
            Self::Finished => None,
        }
    }
}

/// The state of a row group that is decoded with [`RequestGranularity::Batch`].
///
/// The decoder splits the selected rows of the row group into windows of
/// `batch_size` rows. Each window runs the same states as a full row group,
/// and requests only its own pages:
///
/// ```text
/// Start ──► Filters ──► WaitingOnFilterData ──► StartData ──► WaitingOnData
///   ▲ ▲        ▲                │  (one loop per predicate)  │       │
///   │ │        └────────────────┘                            │       │
///   │ └──────── look ahead: the passed rows fit in a batch ──┘       │
///   └──────────────────────── next window ───────────────────────────┘
/// ```
///
/// With predicates, `StartData` adds the rows that pass to
/// [`Windows::output_rows`]. It requests their output pages only when these
/// rows fill a batch, or when the row group ends. Thus a selective filter
/// costs one output request for each batch, and not one for each window. A
/// batch is full at `batch_size` rows, or when the output pages reach the
/// byte limit, or when the held pages of the columns that the predicates and
/// the output both read reach it. See [`RowGroupReaderBuilder::start_window`].
///
/// The array readers live for the full row group. They read
/// [`ColumnChunkData::Shared`], so they see the pages that the caller pushes
/// for later windows. A predicate can leave fewer than `batch_size` rows in a
/// window. The output reader keeps those rows until `batch_size` rows are
/// ready, so the batches are the same as with
/// [`RequestGranularity::RowGroup`].
///
/// With a byte limit ([`RowGroupReaderBuilder::max_batch_page_bytes`]), a window
/// and a batch can have fewer rows:
///
/// | Unit | Ends at `batch_size` rows, or when | Function |
/// |---|---|---|
/// | Window | the pages of the predicate columns reach the limit (without predicates: of the output columns, so a window is a batch) | [`take_window`] |
/// | Output step | the pages of the output columns, with those of the earlier steps of the batch, reach the limit | [`RowGroupReaderBuilder::next_output_step`] |
/// | Batch | the next output step has no rows | [`RowGroupReaderBuilder::next_output_step`] |
struct Windows {
    /// The selected rows that are not in a window yet, sorted.
    remaining: VecDeque<Range<usize>>,
    /// The predicate cache of the row group, if there are predicates.
    cache_info: Option<CacheInfo>,
    /// The row group uses the predicate cache. See
    /// [`window_cache_projection`].
    use_cache: bool,
    /// One reader for each predicate, built when its first pages are pushed.
    predicate_readers: Vec<Option<StepReader>>,
    /// The output reader, built when its first pages are pushed.
    output_reader: Option<StepReader>,
    /// The rows that passed the predicates and that the output reader must
    /// still read, sorted. With predicates, they can be rows of several
    /// windows.
    output_rows: VecDeque<Range<usize>>,
    /// The number of rows of `output_rows` before the first output step.
    queued_rows: usize,
    /// The size of the output data pages of `output_rows` before the first
    /// output step, without the pages that `pending_bytes` counts, if there
    /// is a byte limit.
    queued_bytes: u64,
    /// The first rows of `output_rows`, removed from it: the rows that the
    /// output reader reads next. The decoder waits on their pages.
    step_rows: Vec<Range<usize>>,
    /// How the output reader passes the rows between `output_rows`.
    output_gaps: Gaps,
    /// The rows that the output reader read and did not return yet.
    pending_rows: usize,
    /// The size of the data pages of `step_rows`, if there is a byte limit.
    step_bytes: u64,
    /// The size of the data pages of the output steps of `pending_rows`, if
    /// there is a byte limit.
    pending_bytes: u64,
    /// The last row of `pending_rows`, if any. `pending_bytes` counts its
    /// pages.
    pending_last_row: Option<usize>,
    /// The pages that end at or before this row are released. See
    /// [`RowGroupReaderBuilder::release_passed_pages`].
    released_before: usize,
}

impl Windows {
    fn new(
        selection: Option<&RowSelection>,
        row_count: usize,
        num_predicates: usize,
        use_cache: bool,
    ) -> Self {
        let remaining = match selection {
            Some(selection) => selection_to_ranges(selection).into(),
            None if row_count == 0 => VecDeque::new(),
            None => std::iter::once(0..row_count).collect(),
        };
        Self {
            remaining,
            cache_info: None,
            use_cache,
            predicate_readers: (0..num_predicates).map(|_| None).collect(),
            output_reader: None,
            output_rows: VecDeque::new(),
            queued_rows: 0,
            queued_bytes: 0,
            step_rows: vec![],
            output_gaps: Gaps::Skip,
            pending_rows: 0,
            step_bytes: 0,
            pending_bytes: 0,
            pending_last_row: None,
            released_before: 0,
        }
    }
}

impl std::fmt::Debug for Windows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Windows")
            .field("remaining", &self.remaining)
            .field("output_rows", &self.output_rows)
            .field("pending_rows", &self.pending_rows)
            .finish_non_exhaustive()
    }
}

/// How a [`StepReader`] passes the unselected rows between two selected
/// ranges of a window. This is the [`RowSelectionPolicy`] of the scan,
/// resolved for one window.
enum Gaps {
    /// Skip the rows. The reader does not need their pages.
    Skip,
    /// Decode the rows, and remove them from the batch with a mask. This is
    /// faster than many short skips. It needs the pages of the rows, so it
    /// applies only inside the loaded row ranges. `None`: all rows of the
    /// window are loaded.
    Decode(Option<LoadedRowRanges>),
}

impl Gaps {
    /// Returns true if the reader decodes the rows of `gap`. The row before
    /// `gap` is a selected row.
    fn decodes(&self, gap: &Range<usize>) -> bool {
        match self {
            Self::Skip => false,
            Self::Decode(None) => true,
            Self::Decode(Some(loaded)) => loaded
                .end_containing(gap.start - 1)
                .is_some_and(|end| end >= gap.end),
        }
    }
}

/// An array reader that reads a row group in steps, and its position.
struct StepReader {
    reader: Box<dyn ArrayReader>,
    /// The first row of the row group that the reader did not pass yet.
    position: usize,
    /// One bit for each row that the reader decoded since the last batch:
    /// true for a selected row.
    mask: BooleanBufferBuilder,
    /// `mask` has a false bit.
    decoded_gap: bool,
}

impl StepReader {
    /// Read the rows of `ranges`, which are sorted. [`Self::take_batch`]
    /// returns the rows.
    fn read_rows(&mut self, ranges: &[Range<usize>], gaps: &Gaps) -> Result<(), ParquetError> {
        // The reader decodes the selected rows and the decoded gaps between
        // them with one `read_records` call. A dense filter selects many runs
        // of a few rows, and one call per run costs much more than the rows
        // it decodes.
        let mut run: Option<Range<usize>> = None;
        for range in ranges {
            match run.as_mut() {
                Some(run) if run.end == range.start => run.end = range.end,
                Some(run) if run.end < range.start && gaps.decodes(&(run.end..range.start)) => {
                    self.mask.append_n(range.start - run.end, false);
                    self.decoded_gap = true;
                    run.end = range.end;
                }
                _ => {
                    if let Some(run) = run.replace(range.clone()) {
                        self.decode(run)?;
                    }
                }
            }
            self.mask.append_n(range.end - range.start, true);
        }
        if let Some(run) = run {
            self.decode(run)?;
        }
        Ok(())
    }

    /// Decode the rows of `range`, and skip the rows before it.
    fn decode(&mut self, range: Range<usize>) -> Result<(), ParquetError> {
        let to_skip = range.start - self.position;
        if to_skip > 0 {
            let skipped = self.reader.skip_records(to_skip)?;
            if skipped != to_skip {
                return Err(general_err!(
                    "failed to skip rows, expected {to_skip}, got {skipped}"
                ));
            }
        }
        let to_read = range.end - range.start;
        let read = self.reader.read_records(to_read)?;
        if read != to_read {
            return Err(general_err!(
                "failed to read rows, expected {to_read}, got {read}"
            ));
        }
        self.position = range.end;
        Ok(())
    }

    /// The selected rows that the reader read since the last batch.
    fn take_batch(&mut self) -> Result<RecordBatch, ParquetError> {
        let batch = consume_record_batch(self.reader.as_mut())?;
        let mask = self.mask.finish();
        if !std::mem::take(&mut self.decoded_gap) {
            return Ok(batch);
        }
        Ok(filter_record_batch(&batch, &BooleanArray::new(mask, None))?)
    }
}

/// The result of [`RowGroupReaderBuilder::try_build_incremental`].
#[derive(Debug)]
pub(crate) enum IncrementalResult {
    /// The bytes that the next batch needs.
    NeedsData(Vec<Range<u64>>),
    /// The next output batch. `remaining_budget` is `Some` if this batch
    /// finishes the row group.
    Batch {
        batch: RecordBatch,
        remaining_budget: Option<RowBudget>,
    },
    /// The row group is finished, without more batches.
    Finished { remaining_budget: RowBudget },
}

/// The byte range of a column chunk in the file.
pub(crate) fn column_chunk_range(column: &ColumnChunkMetaData) -> Range<u64> {
    let (start, length) = column.byte_range();
    start..start + length
}

#[derive(Debug)]
pub(crate) enum RowGroupBuildResult {
    /// The active row group is complete without producing a reader.
    Finished {
        /// Budget remaining after applying this row group's selection.
        remaining_budget: RowBudget,
    },
    /// More bytes are needed before the active row group can make progress.
    NeedsData(Vec<Range<u64>>),
    /// The next batch of a row group decoded with [`RequestGranularity::Batch`].
    /// `remaining_budget` is `Some` if this batch finishes the row group.
    Batch {
        batch: RecordBatch,
        remaining_budget: Option<RowBudget>,
    },
    /// The active row group produced a reader.
    Data {
        batch_reader: ParquetRecordBatchReader,
        /// Budget remaining after applying this row group's selection.
        remaining_budget: RowBudget,
    },
}

/// Result of a state transition
#[derive(Debug)]
struct NextState {
    next_state: RowGroupDecoderState,
    /// result to return, if any
    ///
    /// * `Some`: the processing should stop and return the result
    /// * `None`: processing should continue
    result: Option<RowGroupBuildResult>,
}

impl NextState {
    /// The next state with no result.
    ///
    /// This indicates processing should continue
    fn again(next_state: RowGroupDecoderState) -> Self {
        Self {
            next_state,
            result: None,
        }
    }

    /// Create a NextState with a result that should be returned
    fn result(next_state: RowGroupDecoderState, result: RowGroupBuildResult) -> Self {
        Self {
            next_state,
            result: Some(result),
        }
    }
}

/// Builder for [`ParquetRecordBatchReader`] for a single row group
///
/// This struct drives the main state machine for decoding each row group -- it
/// determines what data is needed, and then assembles the
/// `ParquetRecordBatchReader` when all data is available.
#[derive(Debug)]
pub(crate) struct RowGroupReaderBuilder {
    /// The output batch size
    batch_size: usize,

    /// What columns to project (produce in each output batch)
    projection: ProjectionMask,

    /// The Parquet file metadata
    metadata: Arc<ParquetMetaData>,

    /// Top level parquet schema and arrow schema mapping
    fields: Option<Arc<ParquetField>>,

    /// Optional filter
    filter: Option<RowFilter>,

    /// The size in bytes of the predicate cache to use
    ///
    /// See [`RowGroupCache`] for details.
    max_predicate_cache_size: usize,

    /// The metrics collector
    metrics: ArrowReaderMetrics,

    /// Strategy for materialising row selections
    row_selection_policy: RowSelectionPolicy,

    /// Current state of the decoder.
    ///
    /// It is taken when processing, and must be put back before returning
    /// it is a bug error if it is not put back after transitioning states.
    state: Option<RowGroupDecoderState>,

    /// The underlying data store. Shared with the output reader of a row
    /// group that is decoded with [`RequestGranularity::Batch`].
    buffers: SharedPushBuffers,

    /// What each decoding stage fetches. Kept here because the filter is
    /// moved out of the builder while a row group is decoded.
    stages: Arc<StageSchedule>,
    /// How [`Self::try_build_incremental`] fetches and decodes row groups.
    request_granularity: RequestGranularity,
    /// The byte limit of a batch of [`Self::try_build_incremental`]. See
    /// [`ParquetPushDecoderBuilder::with_max_batch_page_bytes`].
    ///
    /// [`ParquetPushDecoderBuilder::with_max_batch_page_bytes`]: crate::arrow::push_decoder::ParquetPushDecoderBuilder::with_max_batch_page_bytes
    max_batch_page_bytes: Option<u64>,
    /// `try_build_incremental` started the active row group.
    batch_mode_active: bool,
    /// The queue reads the active row group again later, so the decoder keeps
    /// its pages. See [`Self::release_passed_pages`].
    keep_passed_pages: bool,
}

/// The parts of a [`RowGroupReaderBuilder`] needed to rebuild it, recovered by
/// [`RowGroupReaderBuilder::into_parts`].
///
/// `metadata` is not included: it is a whole-file property carried alongside
/// `schema` in `RemainingRowGroupsParts`.
#[derive(Debug)]
pub(crate) struct RowGroupReaderBuilderParts {
    pub batch_size: usize,
    pub projection: ProjectionMask,
    pub fields: Option<Arc<ParquetField>>,
    pub filter: Option<RowFilter>,
    pub max_predicate_cache_size: usize,
    pub metrics: ArrowReaderMetrics,
    pub row_selection_policy: RowSelectionPolicy,
    /// Bytes already pushed into the decoder, carried across a rebuild so they
    /// are not re-requested.
    pub buffers: PushBuffers,
    pub request_granularity: RequestGranularity,
    pub max_batch_page_bytes: Option<u64>,
}

impl RowGroupReaderBuilder {
    /// Create a new RowGroupReaderBuilder
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new(
        batch_size: usize,
        projection: ProjectionMask,
        metadata: Arc<ParquetMetaData>,
        fields: Option<Arc<ParquetField>>,
        filter: Option<RowFilter>,
        metrics: ArrowReaderMetrics,
        max_predicate_cache_size: usize,
        buffers: PushBuffers,
        row_selection_policy: RowSelectionPolicy,
        request_granularity: RequestGranularity,
        max_batch_page_bytes: Option<u64>,
    ) -> Self {
        let (predicate_projections, cache_projection) = match &filter {
            Some(filter) => (
                filter
                    .predicates
                    .iter()
                    .map(|predicate| predicate.projection().clone())
                    .collect(),
                Self::compute_cache_projection_inner(
                    filter,
                    &projection,
                    &metadata,
                    max_predicate_cache_size,
                ),
            ),
            None => (vec![], None),
        };
        let stages =
            StageSchedule::new(projection.clone(), predicate_projections, cache_projection);
        Self {
            batch_size,
            projection,
            metadata,
            fields,
            filter,
            metrics,
            max_predicate_cache_size,
            row_selection_policy,
            state: Some(RowGroupDecoderState::Finished),
            buffers: Arc::new(std::sync::Mutex::new(buffers)),
            stages: Arc::new(stages),
            request_granularity,
            max_batch_page_bytes,
            batch_mode_active: false,
            keep_passed_pages: false,
        }
    }

    /// Decompose into [`RowGroupReaderBuilderParts`] so the builder can be
    /// reconstructed. The runtime decode `state` is discarded; `metadata` is
    /// recovered from the frontier instead (see `RemainingRowGroups::into_parts`).
    pub(crate) fn into_parts(self) -> RowGroupReaderBuilderParts {
        // If a new field is added to `RowGroupReaderBuilder`, it must be added here and in `RowGroupReaderBuilderParts`,
        // or at least evaluate how it should be handled in the decomposition and reconstruction of the builder.
        let Self {
            batch_size,
            projection,
            metadata: _,
            fields,
            filter,
            max_predicate_cache_size,
            metrics,
            row_selection_policy,
            state: _,
            buffers,
            // Recomputed from `filter` when the builder is rebuilt.
            stages: _,
            request_granularity,
            max_batch_page_bytes,
            batch_mode_active: _,
            keep_passed_pages: _,
        } = self;
        // A reader of the discarded state can hold a reference.
        let buffers = std::mem::take(&mut *buffers.lock().unwrap());
        RowGroupReaderBuilderParts {
            batch_size,
            projection,
            fields,
            filter,
            max_predicate_cache_size,
            metrics,
            row_selection_policy,
            buffers,
            request_granularity,
            max_batch_page_bytes,
        }
    }

    /// Push new data buffers that can be used to satisfy pending requests
    // `&mut`: the method changes the shared buffers.
    #[expect(clippy::needless_pass_by_ref_mut)]
    pub fn push_data(
        &mut self,
        ranges: Vec<Range<u64>>,
        buffers: Vec<Bytes>,
    ) -> Result<(), ParquetError> {
        self.buffers.lock().unwrap().push_ranges(ranges, buffers)
    }

    /// True iff the inner state is `Finished`. This is the only state in
    /// which it is safe to decompose the builder via [`Self::into_parts`],
    /// because no `RowGroupInfo`, `FilterInfo`, or in-flight `DataRequest`
    /// is referencing the row-group-scoped decode state.
    pub(crate) fn is_finished(&self) -> bool {
        matches!(self.state, Some(RowGroupDecoderState::Finished))
    }

    /// Returns the total number of buffered bytes available
    pub fn buffered_bytes(&self) -> u64 {
        self.buffers.lock().unwrap().buffered_bytes()
    }

    /// How [`ParquetPushDecoder::try_decode`] fetches and decodes row groups.
    ///
    /// [`ParquetPushDecoder::try_decode`]: crate::arrow::push_decoder::ParquetPushDecoder::try_decode
    pub(crate) fn request_granularity(&self) -> RequestGranularity {
        self.request_granularity
    }

    /// Returns true if `try_decode` decodes the active row group one batch at
    /// a time. While this is true, `try_next_reader` returns an error.
    pub(crate) fn is_incremental(&self) -> bool {
        self.batch_mode_active && self.has_active_row_group()
    }

    /// Decode the active row group one batch at a time. See
    /// [`RequestGranularity::Batch`]. This runs the same state machine as
    /// [`Self::try_build`].
    ///
    /// `read_again`: the queue reads this row group again later. The decoder
    /// then keeps the pages of the row group, so the later read does not
    /// request them again.
    pub(crate) fn try_build_incremental(
        &mut self,
        read_again: bool,
    ) -> Result<IncrementalResult, ParquetError> {
        self.keep_passed_pages = read_again;
        if !self.batch_mode_active {
            if !matches!(self.state, Some(RowGroupDecoderState::Start { .. })) {
                return Err(general_err!(
                    "Internal Error: try_build_incremental called for a row group of try_build"
                ));
            }
            self.batch_mode_active = true;
        }
        let result = self.try_build();
        if !self.has_active_row_group() || result.is_err() {
            self.batch_mode_active = false;
        }
        Ok(match result? {
            RowGroupBuildResult::NeedsData(ranges) => IncrementalResult::NeedsData(ranges),
            RowGroupBuildResult::Finished { remaining_budget } => {
                IncrementalResult::Finished { remaining_budget }
            }
            RowGroupBuildResult::Batch {
                batch,
                remaining_budget,
            } => IncrementalResult::Batch {
                batch,
                remaining_budget,
            },
            RowGroupBuildResult::Data { .. } => {
                return Err(general_err!(
                    "Internal Error: reader built with RequestGranularity::Batch"
                ));
            }
        })
    }

    /// Clear any staged ranges currently buffered for future decode work.
    // `&mut`: the method changes the shared buffers.
    #[expect(clippy::needless_pass_by_ref_mut)]
    pub fn clear_all_ranges(&mut self) {
        self.buffers.lock().unwrap().clear_all_ranges();
    }

    /// take the current state, leaving None in its place.
    ///
    /// Returns an error if there the state wasn't put back after the previous
    /// call to [`Self::take_state`].
    ///
    /// Any code that calls this method must ensure that the state is put back
    /// before returning, otherwise the reader will error next time it is called
    fn take_state(&mut self) -> Result<RowGroupDecoderState, ParquetError> {
        self.state.take().ok_or_else(|| {
            ParquetError::General(String::from(
                "Internal Error: RowGroupReader in invalid state",
            ))
        })
    }

    /// Returns true if this builder is currently decoding a row group.
    pub(crate) fn has_active_row_group(&self) -> bool {
        !matches!(self.state, Some(RowGroupDecoderState::Finished))
    }

    /// Setup this reader to read the next row group
    pub(crate) fn next_row_group(
        &mut self,
        row_group_idx: usize,
        row_count: usize,
        selection: Option<RowSelection>,
        budget: RowBudget,
    ) -> Result<(), ParquetError> {
        let state = self.take_state()?;
        if !matches!(state, RowGroupDecoderState::Finished) {
            return Err(ParquetError::General(format!(
                "Internal Error: next_row_group called while still reading a row group. Expected Finished state, got {state:?}"
            )));
        }
        let plan_builder = ReadPlanBuilder::new(self.batch_size)
            .with_selection(selection)
            .with_row_selection_policy(self.row_selection_policy);

        let row_group_info = RowGroupInfo {
            row_group_idx,
            row_count,
            plan_builder,
            budget,
            windows: None,
        };

        self.state = Some(RowGroupDecoderState::Start { row_group_info });
        Ok(())
    }

    /// Try to build the next `ParquetRecordBatchReader` for the active row group.
    ///
    /// Returns [`RowGroupBuildResult::NeedsData`] if more data is needed,
    /// [`RowGroupBuildResult::Data`] if a reader is ready, or
    /// [`RowGroupBuildResult::Finished`] if the row group completed without
    /// producing a reader.
    pub(crate) fn try_build(&mut self) -> Result<RowGroupBuildResult, ParquetError> {
        loop {
            let current_state = self.take_state()?;
            // Try to transition the decoder.
            match self.try_transition(current_state)? {
                // Either produced a batch reader, needed input, or finished
                NextState {
                    next_state,
                    result: Some(result),
                } => {
                    // put back the next state
                    self.state = Some(next_state);
                    return Ok(result);
                }
                // completed one internal state, maybe can proceed further
                NextState {
                    next_state,
                    result: None,
                } => {
                    // continue processing
                    self.state = Some(next_state);
                }
            }
        }
    }

    /// Current state --> next state + optional output
    ///
    /// This is the main state transition function for the row group reader
    /// and encodes the row group decoding state machine.
    ///
    /// # Notes
    ///
    /// This structure is used to reduce the indentation level of the main loop
    /// in try_build
    fn try_transition(
        &mut self,
        current_state: RowGroupDecoderState,
    ) -> Result<NextState, ParquetError> {
        let result = match current_state {
            RowGroupDecoderState::Start { row_group_info } if self.batch_mode_active => {
                self.start_window(row_group_info)?
            }
            RowGroupDecoderState::Start { row_group_info } => {
                debug_assert!(
                    !row_group_info.budget.is_exhausted(),
                    "RowGroupFrontier should not hand off row groups after the output limit is exhausted"
                );

                let column_chunks = None; // no prior column chunks

                let Some(filter) = self.filter.take() else {
                    // no filter, start trying to read data immediately
                    return Ok(NextState::again(RowGroupDecoderState::StartData {
                        row_group_info,
                        column_chunks,
                        cache_info: None,
                    }));
                };
                // no predicates in filter, so start reading immediately
                if filter.predicates.is_empty() {
                    return Ok(NextState::again(RowGroupDecoderState::StartData {
                        row_group_info,
                        column_chunks,
                        cache_info: None,
                    }));
                }

                // we have predicates to evaluate
                let cache_projection =
                    self.compute_cache_projection(row_group_info.row_group_idx, &filter);

                let cache_info = CacheInfo::new(
                    cache_projection,
                    Arc::new(RwLock::new(RowGroupCache::new(
                        self.batch_size,
                        self.max_predicate_cache_size,
                    ))),
                );

                let filter_info = FilterInfo::new(filter, cache_info);
                NextState::again(RowGroupDecoderState::Filters {
                    row_group_info,
                    filter_info,
                    column_chunks,
                })
            }
            // need to evaluate filters
            RowGroupDecoderState::Filters {
                row_group_info,
                column_chunks,
                filter_info,
            } => {
                let RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget,
                    windows,
                } = row_group_info;

                // If nothing is selected, we are done with this row group
                if !plan_builder.selects_any() {
                    if windows.is_some() {
                        // The earlier predicates ruled out the window
                        self.filter = Some(filter_info.into_filter());
                        return Ok(NextState::again(RowGroupDecoderState::Start {
                            row_group_info: RowGroupInfo {
                                row_group_idx,
                                row_count,
                                plan_builder,
                                budget,
                                windows,
                            },
                        }));
                    }
                    // ruled out entire row group
                    self.filter = Some(filter_info.into_filter());
                    return Ok(NextState::result(
                        RowGroupDecoderState::Finished,
                        RowGroupBuildResult::Finished {
                            remaining_budget: budget,
                        },
                    ));
                }

                // Make a request for the data needed to evaluate the current predicate
                let mut fetch = self.stages.fetch(Stage::Predicate(filter_info.index()));
                if windows.as_ref().is_some_and(|windows| !windows.use_cache) {
                    fetch.cache_projection = None;
                }

                // need to fetch pages the column needs for decoding, figure
                // that out based on the current selection and projection
                let data_request = DataRequestBuilder::new(
                    row_group_idx,
                    row_count,
                    self.batch_size,
                    &self.metadata,
                    fetch.projection, // use the predicate's projection
                )
                .with_selection(plan_builder.selection())
                // Cached output columns reuse these predicate-stage chunks. Expand their
                // selection to cache batch boundaries so a cache miss can safely fetch a
                // complete batch from the retained sparse column data.
                .with_cache_projection(fetch.cache_projection)
                .with_column_chunks(column_chunks)
                .build();

                let row_group_info = RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget,
                    windows,
                };

                NextState::again(RowGroupDecoderState::WaitingOnFilterData {
                    row_group_info,
                    filter_info,
                    data_request,
                })
            }
            RowGroupDecoderState::WaitingOnFilterData {
                row_group_info,
                data_request,
                mut filter_info,
            } => {
                // figure out what ranges we still need
                let needed_ranges = data_request.needed_ranges(&self.buffers.lock().unwrap());
                if !needed_ranges.is_empty() {
                    // still need data
                    return Ok(NextState::result(
                        RowGroupDecoderState::WaitingOnFilterData {
                            row_group_info,
                            filter_info,
                            data_request,
                        },
                        RowGroupBuildResult::NeedsData(needed_ranges),
                    ));
                }

                if row_group_info.windows.is_some() {
                    return self.evaluate_window_predicate(row_group_info, filter_info);
                }

                // otherwise we have all the data we need to evaluate the predicate
                let RowGroupInfo {
                    row_group_idx,
                    row_count,
                    mut plan_builder,
                    budget,
                    windows,
                } = row_group_info;

                let predicate = filter_info.current();

                let row_group = data_request.try_into_in_memory_row_group(
                    row_group_idx,
                    row_count,
                    &self.metadata,
                    predicate.projection(),
                    &mut self.buffers.lock().unwrap(),
                )?;

                let cache_options = filter_info.cache_builder().producer();

                let array_reader = ArrayReaderBuilder::new(&row_group, &self.metrics)
                    .with_batch_size(self.batch_size)
                    .with_cache_options(Some(&cache_options))
                    .with_parquet_metadata(&self.metadata)
                    .build_array_reader(self.fields.as_deref(), predicate.projection())?;

                // Auto resolution and loaded ranges are projection-specific, so restore the
                // configured policy before preparing each predicate.
                plan_builder = plan_builder.with_row_selection_policy(self.row_selection_policy);

                // Prepare selection execution for pages pruned during fetch.
                plan_builder = prepare_selection_for_page_skipping(
                    plan_builder,
                    predicate.projection(),
                    self.row_group_offset_index(row_group_idx),
                    self.metadata.file_metadata().schema_descr().num_columns(),
                    row_count,
                );

                // When this is the final predicate in the chain and an output
                // limit is set, tell the filter evaluation to stop once enough
                // matching rows have been accumulated.
                let predicate_limit = filter_info
                    .is_last()
                    .then(|| budget.selected_row_limit())
                    .flatten();

                // Evaluate the filter via `with_predicate_options`, opting into
                // early termination when this is the final predicate and an
                // output limit was set.
                let mut predicate_options =
                    PredicateOptions::new(array_reader, filter_info.current_mut());
                if let Some(limit) = predicate_limit {
                    predicate_options = predicate_options.with_limit(limit, row_count);
                }
                plan_builder = plan_builder.with_predicate_options(predicate_options)?;

                let row_group_info = RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget,
                    windows,
                };

                // Take back the column chunks that were read
                let column_chunks = Some(row_group.column_chunks);

                // advance to the next predicate, if any
                match filter_info.advance() {
                    AdvanceResult::Continue(filter_info) => {
                        NextState::again(RowGroupDecoderState::Filters {
                            row_group_info,
                            column_chunks,
                            filter_info,
                        })
                    }
                    // done with predicates, proceed to reading data
                    AdvanceResult::Done(filter, cache_info) => {
                        // remember we need to put back the filter
                        assert!(self.filter.is_none());
                        self.filter = Some(filter);
                        NextState::again(RowGroupDecoderState::StartData {
                            row_group_info,
                            column_chunks,
                            cache_info: Some(cache_info),
                        })
                    }
                }
            }
            RowGroupDecoderState::StartData {
                row_group_info,
                column_chunks,
                cache_info,
            } => {
                let RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget,
                    windows,
                } = row_group_info;

                let BudgetedReadPlan {
                    mut plan_builder,
                    rows_before_budget,
                    rows_after_budget,
                    remaining_budget,
                } = budget.apply_to_plan(plan_builder, row_count);

                if rows_after_budget == 0 && windows.is_some() {
                    // The window has no output rows
                    return Ok(NextState::again(RowGroupDecoderState::Start {
                        row_group_info: RowGroupInfo {
                            row_group_idx,
                            row_count,
                            plan_builder,
                            budget: remaining_budget,
                            windows,
                        },
                    }));
                }

                if rows_before_budget == 0 {
                    // ruled out entire row group
                    return Ok(NextState::result(
                        RowGroupDecoderState::Finished,
                        RowGroupBuildResult::Finished { remaining_budget },
                    ));
                }

                if rows_after_budget == 0 {
                    // no rows left after applying limit/offset
                    return Ok(NextState::result(
                        RowGroupDecoderState::Finished,
                        RowGroupBuildResult::Finished { remaining_budget },
                    ));
                }

                if let Some(mut windows) = windows {
                    // The rows of the window that pass the predicates, the
                    // offset and the limit
                    let rows = plan_builder
                        .selection()
                        .map(selection_to_ranges)
                        .unwrap_or_default();
                    let has_predicates = !windows.predicate_readers.is_empty();
                    if has_predicates {
                        let counted_row = windows
                            .output_rows
                            .back()
                            .map(|last| last.end - 1)
                            .or(windows.pending_last_row);
                        windows.queued_bytes +=
                            self.output_bytes(row_group_idx, row_count, &rows, counted_row);
                        windows.queued_rows += rows.iter().map(|r| r.end - r.start).sum::<usize>();
                    }
                    windows.output_rows.extend(rows);
                    let look_ahead = has_predicates
                        && windows.pending_rows + windows.queued_rows < self.batch_size
                        && self
                            .max_batch_page_bytes
                            .is_none_or(|max_batch_page_bytes| {
                                windows.pending_bytes + windows.queued_bytes < max_batch_page_bytes
                            });
                    let row_group_info = RowGroupInfo {
                        row_group_idx,
                        row_count,
                        plan_builder,
                        budget: remaining_budget,
                        windows: Some(windows),
                    };
                    if look_ahead {
                        return Ok(NextState::again(RowGroupDecoderState::Start {
                            row_group_info,
                        }));
                    }
                    return self.flush_output(row_group_info);
                }
                let fetch = self.stages.fetch(Stage::Projection);
                let data_request = DataRequestBuilder::new(
                    row_group_idx,
                    row_count,
                    self.batch_size,
                    &self.metadata,
                    fetch.projection,
                )
                .with_selection(plan_builder.selection())
                .with_column_chunks(column_chunks)
                .with_cache_projection(fetch.cache_projection)
                .build();

                plan_builder = plan_builder.with_row_selection_policy(self.row_selection_policy);

                plan_builder = prepare_selection_for_page_skipping(
                    plan_builder,
                    &self.projection,
                    self.row_group_offset_index(row_group_idx),
                    self.metadata.file_metadata().schema_descr().num_columns(),
                    row_count,
                );

                let row_group_info = RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget: remaining_budget,
                    windows,
                };

                NextState::again(RowGroupDecoderState::WaitingOnData {
                    row_group_info,
                    data_request,
                    cache_info,
                })
            }
            // Waiting on the output pages of the current window
            RowGroupDecoderState::WaitingOnData {
                row_group_info,
                data_request,
                cache_info,
            } if row_group_info.windows.is_some() => {
                self.read_window_output(row_group_info, data_request, cache_info)?
            }
            // Waiting on data to proceed with reading the output
            RowGroupDecoderState::WaitingOnData {
                row_group_info,
                data_request,
                cache_info,
            } => {
                let needed_ranges = data_request.needed_ranges(&self.buffers.lock().unwrap());
                if !needed_ranges.is_empty() {
                    // still need data
                    return Ok(NextState::result(
                        RowGroupDecoderState::WaitingOnData {
                            row_group_info,
                            data_request,
                            cache_info,
                        },
                        RowGroupBuildResult::NeedsData(needed_ranges),
                    ));
                }
                // otherwise we have all the data we need to proceed
                let RowGroupInfo {
                    row_group_idx,
                    row_count,
                    plan_builder,
                    budget,
                    windows: _,
                } = row_group_info;

                let row_group = data_request.try_into_in_memory_row_group(
                    row_group_idx,
                    row_count,
                    &self.metadata,
                    &self.projection,
                    &mut self.buffers.lock().unwrap(),
                )?;

                let plan = plan_builder.build();

                // if we have any cached results, connect them up
                let array_reader_builder = ArrayReaderBuilder::new(&row_group, &self.metrics)
                    .with_batch_size(self.batch_size)
                    .with_parquet_metadata(&self.metadata);
                let array_reader = if let Some(cache_info) = cache_info.as_ref() {
                    let cache_options: CacheOptions = cache_info.builder().consumer();
                    array_reader_builder
                        .with_cache_options(Some(&cache_options))
                        .build_array_reader(self.fields.as_deref(), &self.projection)
                } else {
                    array_reader_builder
                        .build_array_reader(self.fields.as_deref(), &self.projection)
                }?;

                let reader = ParquetRecordBatchReader::new(array_reader, plan);
                NextState::result(
                    RowGroupDecoderState::Finished,
                    RowGroupBuildResult::Data {
                        batch_reader: reader,
                        remaining_budget: budget,
                    },
                )
            }
            RowGroupDecoderState::Finished => {
                return Err(ParquetError::General(String::from(
                    "Internal Error: try_build called without an active row group",
                )));
            }
        };
        Ok(result)
    }

    /// Start the next window of a row group decoded with
    /// [`RequestGranularity::Batch`], or finish the row group. See
    /// [`Windows`].
    fn start_window(&mut self, row_group_info: RowGroupInfo) -> Result<NextState, ParquetError> {
        let RowGroupInfo {
            row_group_idx,
            row_count,
            plan_builder,
            budget,
            windows,
        } = row_group_info;
        let num_predicates = self.filter.as_ref().map_or(0, |f| f.predicates.len());
        let mut windows = windows.unwrap_or_else(|| {
            let cache_projection = window_cache_projection(
                &self.stages,
                self.metadata.row_group(row_group_idx),
                self.max_batch_page_bytes,
            );
            Box::new(Windows::new(
                plan_builder.selection(),
                row_count,
                num_predicates,
                cache_projection.is_some(),
            ))
        });

        if !windows.output_rows.is_empty()
            && (windows.remaining.is_empty()
                || budget.is_exhausted()
                || !self.shared_pages_fit(row_group_idx, row_count, &windows))
        {
            return self.flush_output(RowGroupInfo {
                row_group_idx,
                row_count,
                plan_builder,
                budget,
                windows: Some(windows),
            });
        }

        if windows.remaining.is_empty() || budget.is_exhausted() {
            // Return the rows that did not fill a batch
            let result = match windows.output_reader.as_mut() {
                Some(output) if windows.pending_rows > 0 => RowGroupBuildResult::Batch {
                    batch: output.take_batch()?,
                    remaining_budget: Some(budget),
                },
                _ => RowGroupBuildResult::Finished {
                    remaining_budget: budget,
                },
            };
            return Ok(NextState::result(RowGroupDecoderState::Finished, result));
        }

        // The output reader has not read the rows of `output_rows` yet
        let first_row = windows
            .output_rows
            .front()
            .or_else(|| windows.remaining.front())
            .map(|first| first.start);
        if let Some(first_row) = first_row {
            self.release_passed_pages(row_group_idx, first_row, &mut windows);
        }
        if let (Some(_), Some(next)) = (windows.output_rows.front(), windows.remaining.front()) {
            // The output reader does not read these columns
            self.release_predicate_pages(row_group_idx, next.start);
        }
        let page_index = self.row_group_offset_index(row_group_idx);
        let num_columns = self.metadata.row_group(row_group_idx).num_columns();
        // The columns that the first stage of the window reads
        let window_columns = (0..num_columns)
            .filter(|column_idx| match num_predicates {
                0 => self.projection.leaf_included(*column_idx),
                _ => self.stages.predicate_reads(*column_idx),
            })
            .filter_map(|column_idx| page_index.as_ref()?.page_locations(column_idx))
            .map(Vec::as_slice);
        let rows = take_window(
            &mut windows.remaining,
            row_count,
            self.batch_size,
            self.max_batch_page_bytes,
            window_columns,
        );
        let plan_builder = ReadPlanBuilder::new(self.batch_size)
            .with_selection(Some(ranges_to_selection(&rows, row_count)));

        let filter = match self.filter.take() {
            Some(filter) if !filter.predicates.is_empty() => filter,
            filter => {
                self.filter = filter;
                return Ok(NextState::again(RowGroupDecoderState::StartData {
                    row_group_info: RowGroupInfo {
                        row_group_idx,
                        row_count,
                        plan_builder,
                        budget,
                        windows: Some(windows),
                    },
                    column_chunks: None,
                    cache_info: None,
                }));
            }
        };
        let cache_info = match &windows.cache_info {
            Some(cache_info) => cache_info.clone(),
            None => {
                let cache_projection = match windows.use_cache {
                    true => self.compute_cache_projection(row_group_idx, &filter),
                    false => {
                        ProjectionMask::none(self.metadata.row_group(row_group_idx).num_columns())
                    }
                };
                let cache_info = CacheInfo::new(
                    cache_projection,
                    Arc::new(RwLock::new(RowGroupCache::new(
                        self.batch_size,
                        self.max_predicate_cache_size,
                    ))),
                );
                windows.cache_info = Some(cache_info.clone());
                cache_info
            }
        };
        Ok(NextState::again(RowGroupDecoderState::Filters {
            row_group_info: RowGroupInfo {
                row_group_idx,
                row_count,
                plan_builder,
                budget,
                windows: Some(windows),
            },
            column_chunks: None,
            filter_info: FilterInfo::new(filter, cache_info),
        }))
    }

    /// Returns false if the pages of the columns that a predicate and the
    /// output both read do not fit in the byte limit, from the first row of
    /// [`Windows::output_rows`] to the next window.
    ///
    /// The decoder holds these pages for the output reader while it looks
    /// ahead. A selective filter would else hold the full column chunks.
    fn shared_pages_fit(&self, row_group_idx: usize, row_count: usize, windows: &Windows) -> bool {
        let (Some(max_batch_page_bytes), Some(first), Some(next)) = (
            self.max_batch_page_bytes,
            windows.output_rows.front(),
            windows.remaining.front(),
        ) else {
            return true;
        };
        let page_index = self.row_group_offset_index(row_group_idx);
        let num_columns = self.metadata.row_group(row_group_idx).num_columns();
        let shared_columns = (0..num_columns)
            .filter(|column_idx| {
                self.stages.predicate_reads(*column_idx)
                    && self.projection.leaf_included(*column_idx)
            })
            .filter_map(|column_idx| page_index.as_ref()?.page_locations(column_idx))
            .map(Vec::as_slice);
        let held = first.start..next.start;
        let prefix = rows_within(
            std::slice::from_ref(&held),
            row_count,
            shared_columns,
            max_batch_page_bytes,
            false,
            None,
        );
        prefix.rows == held.len()
    }

    /// The size of the output data pages of `rows`, without the pages of
    /// `counted_row`. Zero without a byte limit.
    fn output_bytes(
        &self,
        row_group_idx: usize,
        row_count: usize,
        rows: &[Range<usize>],
        counted_row: Option<usize>,
    ) -> u64 {
        if self.max_batch_page_bytes.is_none() {
            return 0;
        }
        let page_index = self.row_group_offset_index(row_group_idx);
        let num_columns = self.metadata.row_group(row_group_idx).num_columns();
        let output_columns = (0..num_columns)
            .filter(|column_idx| self.projection.leaf_included(*column_idx))
            .filter_map(|column_idx| page_index.as_ref()?.page_locations(column_idx))
            .map(Vec::as_slice);
        rows_within(
            rows,
            row_count,
            output_columns,
            u64::MAX,
            false,
            counted_row,
        )
        .bytes
    }

    /// End the look ahead: resolve the [`RowSelectionPolicy`] for all rows of
    /// [`Windows::output_rows`], and request the pages of the first output
    /// step.
    fn flush_output(&self, mut row_group_info: RowGroupInfo) -> Result<NextState, ParquetError> {
        let (row_group_idx, row_count) = (row_group_info.row_group_idx, row_group_info.row_count);
        let Some(windows) = row_group_info.windows.as_mut() else {
            return Err(general_err!("Internal Error: window state missing"));
        };
        let rows = windows.output_rows.make_contiguous();
        let selection = ranges_to_selection(rows, row_count);
        let gaps = self.gaps(row_group_idx, row_count, &self.projection, &selection, rows);
        windows.output_gaps = gaps;
        windows.queued_rows = 0;
        windows.queued_bytes = 0;
        self.next_output_step(row_group_info, None, Some(selection))
    }

    /// Release the pages of the active row group that no later window reads.
    /// `first_row` is the first row that the readers did not decode yet.
    ///
    /// ```text
    /// batch_size = 100, next window starts at row 250
    ///
    /// rows:      0        100       200  250  300
    /// pages:     ├── p0 ──┼── p1 ───┼──── p2 ────┼── p3 ──
    /// released:  ██████████████████
    /// ```
    ///
    /// The readers have decoded the rows before `first_row`, so they do not
    /// need those bytes again. Three things stay:
    ///
    /// | Bytes | Reason |
    /// |---|---|
    /// | The page that holds `first_row` | A later window reads it. |
    /// | Pages from the last `batch_size` boundary on | On a predicate cache miss, the reader decodes the full cache batch again. |
    /// | The dictionary page | Each request of the column chunk lists it. |
    ///
    /// With a byte limit, only the columns of the predicate cache keep the
    /// pages from the last `batch_size` boundary on. A window can be much
    /// shorter than `batch_size` rows, and the limit is of no use if the
    /// pages of the windows before it stay.
    ///
    /// Without an offset index, the column chunk is one buffer and stays
    /// until the row group ends.
    fn release_passed_pages(&self, row_group_idx: usize, first_row: usize, windows: &mut Windows) {
        if self.keep_passed_pages {
            return;
        }
        let aligned = first_row - first_row % self.batch_size;
        let exact = match self.max_batch_page_bytes {
            Some(_) => first_row,
            None => aligned,
        };
        if exact <= windows.released_before {
            return;
        }
        windows.released_before = exact;
        let cache_projection = self.stages.cache_projection().filter(|_| windows.use_cache);
        self.release_pages_before(row_group_idx, |column_idx| {
            match cache_projection.is_some_and(|cached| cached.leaf_included(column_idx)) {
                true => Some(aligned),
                false => Some(exact),
            }
        });
    }

    /// Release the pages of the columns that only the predicates read, when
    /// the predicates are evaluated for the current window. `first_row` is
    /// the first row of the next window.
    ///
    /// The decoder then requests the output pages of the window. Without
    /// this release, it holds the predicate pages and the output pages of a
    /// window at the same time, which is two times the byte limit.
    ///
    /// While the decoder looks ahead, it also calls this for each window,
    /// with or without a byte limit. [`Self::release_passed_pages`] keeps
    /// the pages from the first queued output row on, and a selective
    /// filter would else hold the full column chunks of these columns.
    fn release_predicate_pages(&self, row_group_idx: usize, first_row: usize) {
        if self.keep_passed_pages {
            return;
        }
        self.release_pages_before(row_group_idx, |column_idx| {
            (self.stages.predicate_reads(column_idx) && !self.projection.leaf_included(column_idx))
                .then_some(first_row)
        });
    }

    /// Release the data pages of the active row group that end at or before
    /// a row. `before` returns this row for a column, or `None` to keep all
    /// pages of the column.
    fn release_pages_before(&self, row_group_idx: usize, before: impl Fn(usize) -> Option<usize>) {
        let Some(page_index) = self.row_group_offset_index(row_group_idx) else {
            return;
        };
        let num_columns = self.metadata.row_group(row_group_idx).num_columns();
        let ranges: Vec<Range<u64>> = (0..num_columns)
            .filter_map(|column_idx| {
                let before = before(column_idx)?;
                let pages = page_index.page_locations(column_idx)?;
                // The pages before the page that holds row `before`
                let passed = pages
                    .partition_point(|page| page.first_row_index as usize <= before)
                    .checked_sub(1)?;
                Some(pages.first()?.offset as u64..pages[passed].offset as u64)
            })
            .collect();
        self.buffers.lock().unwrap().release_ranges(&ranges);
    }

    /// Evaluate the current predicate on the rows of the current window.
    /// The pages of these rows are in the buffers.
    fn evaluate_window_predicate(
        &mut self,
        row_group_info: RowGroupInfo,
        mut filter_info: FilterInfo,
    ) -> Result<NextState, ParquetError> {
        let RowGroupInfo {
            row_group_idx,
            row_count,
            mut plan_builder,
            budget,
            windows,
        } = row_group_info;
        let Some(mut windows) = windows else {
            return Err(general_err!("Internal Error: window state missing"));
        };
        let Some(selection) = plan_builder.selection().cloned() else {
            return Err(general_err!("Internal Error: window without a selection"));
        };

        let predicate_idx = filter_info.index();
        let reader = match &mut windows.predicate_readers[predicate_idx] {
            Some(reader) => reader,
            slot => {
                let cache_options = filter_info.cache_builder().producer();
                slot.insert(self.build_step_reader(
                    row_group_idx,
                    row_count,
                    filter_info.current().projection(),
                    Some(&cache_options),
                )?)
            }
        };
        let rows = selection_to_ranges(&selection);
        let gaps = self.gaps(
            row_group_idx,
            row_count,
            filter_info.current().projection(),
            &selection,
            &rows,
        );
        reader.read_rows(&rows, &gaps)?;
        let batch = reader.take_batch()?;
        let input_rows = batch.num_rows();
        let filter = filter_info.current_mut().evaluate(batch)?;
        if filter.len() != input_rows {
            return Err(arrow_err!(
                "ArrowPredicate predicate returned {} rows, expected {input_rows}",
                filter.len()
            ));
        }
        let filter = match filter.null_count() {
            0 => filter,
            _ => prep_null_mask_filter(&filter),
        };
        if filter.true_count() != filter.len() {
            let passed = RowSelection::from_filters_mask(&[filter]);
            plan_builder = plan_builder.with_selection(Some(selection.and_then(&passed)));
        }

        let row_group_info = RowGroupInfo {
            row_group_idx,
            row_count,
            plan_builder,
            budget,
            windows: Some(windows),
        };
        Ok(match filter_info.advance() {
            AdvanceResult::Continue(filter_info) => {
                NextState::again(RowGroupDecoderState::Filters {
                    row_group_info,
                    column_chunks: None,
                    filter_info,
                })
            }
            AdvanceResult::Done(filter, _) => {
                self.filter = Some(filter);
                if self.max_batch_page_bytes.is_some() {
                    let next_window = row_group_info
                        .windows
                        .as_ref()
                        .and_then(|windows| windows.remaining.front())
                        .map_or(row_count, |next| next.start);
                    self.release_predicate_pages(row_group_idx, next_window);
                }
                NextState::again(RowGroupDecoderState::StartData {
                    row_group_info,
                    column_chunks: None,
                    cache_info: None,
                })
            }
        })
    }

    /// Take the next rows of [`Windows::output_rows`] that the output reader
    /// reads, and wait on their pages. If the output reader read all of
    /// them, start the next window.
    ///
    /// With a byte limit, a step takes the rows whose output pages fit in
    /// the bytes that the batch has left. If no row fits, the step returns
    /// the batch, and the next step starts a new batch. The first step of a
    /// batch takes at least one row.
    ///
    /// `output_selection` is the selection of all rows of
    /// [`Windows::output_rows`], if the caller built it.
    fn next_output_step(
        &self,
        mut row_group_info: RowGroupInfo,
        cache_info: Option<CacheInfo>,
        output_selection: Option<RowSelection>,
    ) -> Result<NextState, ParquetError> {
        let (row_group_idx, row_count) = (row_group_info.row_group_idx, row_group_info.row_count);
        let Some(windows) = row_group_info.windows.as_mut() else {
            return Err(general_err!("Internal Error: window state missing"));
        };
        if windows.output_rows.is_empty() {
            // The window did not fill a batch
            return Ok(NextState::again(RowGroupDecoderState::Start {
                row_group_info,
            }));
        }
        let max_rows = self.batch_size - windows.pending_rows;
        let requested = match self.max_batch_page_bytes {
            // The request holds the pages of all output rows of the window.
            // The decoder keeps the pages that an earlier step requested.
            None => {
                let requested = output_selection.unwrap_or_else(|| {
                    ranges_to_selection(windows.output_rows.make_contiguous(), row_count)
                });
                windows.step_rows = take_rows(&mut windows.output_rows, max_rows);
                requested
            }
            Some(max_batch_page_bytes) => {
                let page_index = self.row_group_offset_index(row_group_idx);
                let num_columns = self.metadata.row_group(row_group_idx).num_columns();
                let output_columns = (0..num_columns)
                    .filter(|column_idx| self.projection.leaf_included(*column_idx))
                    .filter_map(|column_idx| page_index.as_ref()?.page_locations(column_idx))
                    .map(Vec::as_slice);
                let step = rows_within(
                    &first_rows(&windows.output_rows, max_rows),
                    row_count,
                    output_columns,
                    max_batch_page_bytes.saturating_sub(windows.pending_bytes),
                    windows.pending_rows == 0,
                    windows.pending_last_row,
                );
                if step.rows == 0 {
                    // The batch has no bytes left for the next row
                    let Some(output) = windows.output_reader.as_mut() else {
                        return Err(general_err!("Internal Error: output reader missing"));
                    };
                    let batch = output.take_batch()?;
                    windows.pending_rows = 0;
                    windows.pending_bytes = 0;
                    windows.pending_last_row = None;
                    return Ok(NextState::result(
                        RowGroupDecoderState::WaitingOnData {
                            row_group_info,
                            data_request: DataRequest::empty(),
                            cache_info,
                        },
                        RowGroupBuildResult::Batch {
                            batch,
                            remaining_budget: None,
                        },
                    ));
                }
                windows.step_rows = take_rows(&mut windows.output_rows, step.rows);
                windows.step_bytes = step.bytes;
                ranges_to_selection(&windows.step_rows, row_count)
            }
        };
        let fetch = self.stages.fetch(Stage::Projection);
        let data_request = DataRequestBuilder::new(
            row_group_idx,
            row_count,
            self.batch_size,
            &self.metadata,
            fetch.projection,
        )
        .with_selection(Some(&requested))
        .with_cache_projection(fetch.cache_projection)
        .build();
        Ok(NextState::again(RowGroupDecoderState::WaitingOnData {
            row_group_info,
            data_request,
            cache_info,
        }))
    }

    /// Read the rows of the current output step, or return the pages that
    /// they need. Returns a batch when `batch_size` rows are ready. See
    /// [`Self::next_output_step`].
    // `&mut`: the method changes the shared buffers.
    #[expect(clippy::needless_pass_by_ref_mut)]
    fn read_window_output(
        &mut self,
        mut row_group_info: RowGroupInfo,
        data_request: DataRequest,
        cache_info: Option<CacheInfo>,
    ) -> Result<NextState, ParquetError> {
        let needed_ranges = data_request.needed_ranges(&self.buffers.lock().unwrap());
        if !needed_ranges.is_empty() {
            return Ok(NextState::result(
                RowGroupDecoderState::WaitingOnData {
                    row_group_info,
                    data_request,
                    cache_info,
                },
                RowGroupBuildResult::NeedsData(needed_ranges),
            ));
        }
        let (row_group_idx, row_count) = (row_group_info.row_group_idx, row_group_info.row_count);
        let Some(windows) = row_group_info.windows.as_mut() else {
            return Err(general_err!("Internal Error: window state missing"));
        };

        let output = match &mut windows.output_reader {
            Some(output) => output,
            slot => {
                let cache_options = windows
                    .cache_info
                    .as_ref()
                    .map(|cache_info| cache_info.builder().consumer());
                slot.insert(self.build_step_reader(
                    row_group_idx,
                    row_count,
                    &self.projection,
                    cache_options.as_ref(),
                )?)
            }
        };

        let rows = std::mem::take(&mut windows.step_rows);
        output.read_rows(&rows, &windows.output_gaps)?;
        windows.pending_rows += rows.iter().map(|r| r.end - r.start).sum::<usize>();
        windows.pending_bytes += std::mem::take(&mut windows.step_bytes);
        windows.pending_last_row = rows.last().map(|range| range.end - 1);
        // The first row that the output reader did not read. Without a byte
        // limit, the decoder holds the output pages of a window until the
        // output reader has read all rows of the window.
        let next_row = match windows.output_rows.front() {
            Some(next) if self.max_batch_page_bytes.is_some() => Some(next.start),
            Some(_) => None,
            None => windows.remaining.front().map(|next| next.start),
        };
        if let Some(next_row) = next_row {
            self.release_passed_pages(row_group_idx, next_row, windows);
        }
        if windows.pending_rows < self.batch_size {
            return self.next_output_step(row_group_info, cache_info, None);
        }

        let Some(output) = windows.output_reader.as_mut() else {
            return Err(general_err!("Internal Error: output reader missing"));
        };
        let batch = output.take_batch()?;
        windows.pending_rows = 0;
        windows.pending_bytes = 0;
        windows.pending_last_row = None;
        if !windows.output_rows.is_empty() {
            // The next step takes the other rows of the window
            return Ok(NextState::result(
                RowGroupDecoderState::WaitingOnData {
                    row_group_info,
                    data_request: DataRequest::empty(),
                    cache_info,
                },
                RowGroupBuildResult::Batch {
                    batch,
                    remaining_budget: None,
                },
            ));
        }
        if windows.remaining.is_empty() || row_group_info.budget.is_exhausted() {
            return Ok(NextState::result(
                RowGroupDecoderState::Finished,
                RowGroupBuildResult::Batch {
                    batch,
                    remaining_budget: Some(row_group_info.budget),
                },
            ));
        }
        Ok(NextState::result(
            RowGroupDecoderState::Start { row_group_info },
            RowGroupBuildResult::Batch {
                batch,
                remaining_budget: None,
            },
        ))
    }

    /// Build a reader of the columns in `projection` that lives for the full
    /// row group. Its column chunks are [`ColumnChunkData::Shared`] views of
    /// the shared [`PushBuffers`].
    fn build_step_reader(
        &self,
        row_group_idx: usize,
        row_count: usize,
        projection: &ProjectionMask,
        cache_options: Option<&CacheOptions>,
    ) -> Result<StepReader, ParquetError> {
        let metadata = self.metadata.row_group(row_group_idx);
        let column_chunks = metadata
            .columns()
            .iter()
            .enumerate()
            .map(|(idx, column)| {
                projection.leaf_included(idx).then(|| {
                    Arc::new(ColumnChunkData::Shared {
                        length: column.byte_range().1 as usize,
                        buffers: Arc::clone(&self.buffers),
                    })
                })
            })
            .collect();
        let row_group = InMemoryRowGroup {
            page_index: self.row_group_offset_index(row_group_idx),
            column_chunks,
            row_count,
            row_group_idx,
            metadata: &self.metadata,
        };
        let reader = ArrayReaderBuilder::new(&row_group, &self.metrics)
            .with_batch_size(self.batch_size)
            .with_parquet_metadata(&self.metadata)
            .with_cache_options(cache_options)
            .build_array_reader(self.fields.as_deref(), projection)?;
        Ok(StepReader {
            reader,
            position: 0,
            mask: BooleanBufferBuilder::new(0),
            decoded_gap: false,
        })
    }

    /// Resolve the [`RowSelectionPolicy`] of the scan for one window.
    /// `rows` are the selected rows of `selection`, which is the selection of
    /// the window for the columns of `projection`.
    fn gaps(
        &self,
        row_group_idx: usize,
        row_count: usize,
        projection: &ProjectionMask,
        selection: &RowSelection,
        rows: &[Range<usize>],
    ) -> Gaps {
        let [first, .., last] = rows else {
            // No gaps
            return Gaps::Skip;
        };
        // `Auto` uses the mean length of the runs. Remove the rows before
        // and after the window, which are one long skip each.
        match self
            .row_selection_policy
            .resolve_runs(last.end - first.start, window_run_count(rows))
        {
            RowSelectionStrategy::Selectors => Gaps::Skip,
            RowSelectionStrategy::Mask => Gaps::Decode(loaded_row_ranges_for_projection(
                Some(selection),
                projection,
                self.row_group_offset_index(row_group_idx),
                self.metadata.file_metadata().schema_descr().num_columns(),
                row_count,
            )),
        }
    }

    /// The index of the active row group, if any.
    pub(crate) fn active_row_group_idx(&self) -> Option<usize> {
        self.state
            .as_ref()
            .and_then(RowGroupDecoderState::row_group_idx)
    }

    /// Remove the buffered bytes of all column chunks of a row group. This
    /// includes bytes that the caller pushed but the decoder did not request,
    /// for example the bytes between the requested ranges of a larger pushed
    /// buffer.
    // `&mut`: the method changes the shared buffers.
    #[expect(clippy::needless_pass_by_ref_mut)]
    pub(crate) fn release_row_group(&mut self, row_group_idx: usize) {
        let ranges: Vec<Range<u64>> = self
            .metadata
            .row_group(row_group_idx)
            .columns()
            .iter()
            .map(column_chunk_range)
            .collect();
        self.buffers.lock().unwrap().release_ranges(&ranges);
    }

    /// Remove the buffered bytes outside the read column chunks of
    /// `row_groups`. A column chunk is read if the output or a predicate
    /// reads its column. Indexes that are not in the file are ignored.
    // `&mut`: the method changes the shared buffers.
    #[expect(clippy::needless_pass_by_ref_mut)]
    pub(crate) fn release_unread_bytes(&mut self, row_groups: impl IntoIterator<Item = usize>) {
        if self.buffers.lock().unwrap().buffered_bytes() == 0 {
            return;
        }
        let mut read_columns = self.projection.clone();
        if let Some(filter) = &self.filter {
            for predicate in &filter.predicates {
                read_columns.union(predicate.projection());
            }
        }
        let mut keep = vec![];
        for row_group_idx in row_groups {
            let Some(row_group) = self.metadata.row_groups().get(row_group_idx) else {
                continue;
            };
            keep.extend(
                row_group
                    .columns()
                    .iter()
                    .enumerate()
                    .filter(|(column_idx, _)| read_columns.leaf_included(*column_idx))
                    .map(|(_, column)| column_chunk_range(column)),
            );
        }
        self.buffers.lock().unwrap().retain_ranges(&keep);
    }

    /// A [`ScanPlanBuilder`] that plans the same ranges as this builder, for
    /// the row groups in `frontier`. It plans the row groups that the
    /// decoder has not started in the order of `try_decode`.
    pub(crate) fn scan_plan_builder(&self, frontier: RowGroupFrontier) -> ScanPlanBuilder {
        ScanPlanBuilder::new(
            frontier,
            self.batch_size,
            Arc::clone(&self.stages),
            self.request_granularity == RequestGranularity::Batch,
            self.max_batch_page_bytes,
        )
    }

    /// Which columns should be cached?
    ///
    /// Returns the columns that are used by the filters *and* then used in the
    /// final projection, excluding any nested columns.
    fn compute_cache_projection(&self, row_group_idx: usize, filter: &RowFilter) -> ProjectionMask {
        let meta = self.metadata.row_group(row_group_idx);
        let cache_projection = Self::compute_cache_projection_inner(
            filter,
            &self.projection,
            &self.metadata,
            self.max_predicate_cache_size,
        );
        match cache_projection {
            Some(projection) => projection,
            None => ProjectionMask::none(meta.columns().len()),
        }
    }

    /// An associated function, so that [`Self::new`] can call it before the
    /// builder exists.
    fn compute_cache_projection_inner(
        filter: &RowFilter,
        projection: &ProjectionMask,
        metadata: &ParquetMetaData,
        max_predicate_cache_size: usize,
    ) -> Option<ProjectionMask> {
        // Do not compute the projection mask if the predicate cache is disabled
        if max_predicate_cache_size == 0 {
            return None;
        }
        let mut cache_projection = filter.predicates.first()?.projection().clone();
        for predicate in &filter.predicates {
            cache_projection.union(predicate.projection());
        }
        cache_projection.intersect(projection);
        // Exclude leaves belonging to roots that span multiple parquet leaves (i.e. nested columns)
        cache_projection.without_nested_types(metadata.file_metadata().schema_descr())
    }

    /// Get the offset index for the specified row group, if any
    fn row_group_offset_index(&self, row_group_idx: usize) -> Option<RowGroupPageIndex> {
        if self
            .metadata
            .page_index()
            .is_some_and(|pi| pi.has_offset_indexes())
        {
            Some(self.metadata.page_index_for_row_group(row_group_idx))
        } else {
            None
        }
    }
}

/// Prepare row selection execution when page pruning produced sparse column data.
///
/// Some pages can be skipped during row-group construction if they are not read
/// by the selections. This means that the data pages for those rows are never
/// loaded and definition/repetition levels are never read. When using
/// `RowSelections` selection works because `skip_records()` handles this
/// case and skips the page accordingly.
///
/// However, with the current mask design, all values covered by a mask chunk
/// are decoded before the mask filter is applied. Thus a chunk cannot cross a
/// page that was skipped during row-group construction.
///
/// A simple example:
/// * the page size is 2, the mask is 100001, row selection should be read(1) skip(4) read(1)
/// * the `ColumnChunkData` would be page1(10), page2(skipped), page3(01)
///
/// Mask execution records the row ranges loaded for every projected column, so
/// each mask chunk stays within loaded data and `skip_records()` crosses the
/// gaps. This applies both to an explicit mask policy and to Auto when it
/// resolves to mask execution.
fn prepare_selection_for_page_skipping(
    plan_builder: ReadPlanBuilder,
    projection_mask: &ProjectionMask,
    page_index: Option<RowGroupPageIndex>,
    num_columns: usize,
    total_rows: usize,
) -> ReadPlanBuilder {
    // With no selection there are no skipped pages and no execution strategy
    // to prepare. Preserve Auto so a first predicate can choose its backing
    // while constructing the resulting selection.
    if plan_builder.selection().is_none() {
        return plan_builder;
    }

    match plan_builder.resolve_selection_strategy() {
        RowSelectionStrategy::Mask => {
            let loaded = loaded_row_ranges_for_projection(
                plan_builder.selection(),
                projection_mask,
                page_index,
                num_columns,
                total_rows,
            );
            plan_builder
                .with_row_selection_policy(RowSelectionPolicy::Mask)
                .with_loaded_row_ranges(loaded)
        }
        RowSelectionStrategy::Selectors => {
            plan_builder.with_row_selection_policy(RowSelectionPolicy::Selectors)
        }
    }
}

/// Computes row ranges for which every projected column has page data loaded.
fn loaded_row_ranges_for_projection(
    selection: Option<&RowSelection>,
    projection_mask: &ProjectionMask,
    page_index: Option<RowGroupPageIndex>,
    num_columns: usize,
    total_rows: usize,
) -> Option<LoadedRowRanges> {
    let selection = selection?;
    let page_index = page_index?;

    (0..num_columns)
        .into_iter()
        .filter_map(|leaf_idx| {
            let column_metadata = page_index.offset_index(leaf_idx)?;
            let pages = column_metadata.page_locations();
            (projection_mask.leaf_included(leaf_idx) && !pages.is_empty()).then(|| {
                RowSelection::from_consecutive_ranges(
                    selection
                        .row_ranges_for_selected_pages(pages, total_rows)
                        .into_iter(),
                    total_rows,
                )
            })
        })
        .reduce(|loaded, column| loaded.intersection(&column))
        .filter(|loaded| loaded.skipped_row_count() != 0)
        .map(LoadedRowRanges::from_selection)
}

/// Row ranges to a [`RowSelection`] of `row_count` rows.
fn ranges_to_selection(ranges: &[Range<usize>], row_count: usize) -> RowSelection {
    RowSelection::from_consecutive_ranges(ranges.iter().cloned(), row_count)
}

/// The selected rows of `selection`, as sorted row ranges.
pub(crate) fn selection_to_ranges(selection: &RowSelection) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = vec![];
    let mut pos = 0;
    for selector in selection.iter() {
        if !selector.skip && selector.row_count > 0 {
            match out.last_mut() {
                Some(last) if last.end == pos => last.end = pos + selector.row_count,
                _ => out.push(pos..pos + selector.row_count),
            }
        }
        pos += selector.row_count;
    }
    out
}

/// The number of selectors of the selection of the sorted, non-empty `rows`,
/// without the skips before the first row and after the last row.
fn window_run_count(rows: &[Range<usize>]) -> usize {
    // Adjacent ranges form one selected run. Each gap adds a skip and a
    // selected run.
    let gaps = rows
        .windows(2)
        .filter(|pair| pair[0].end != pair[1].start)
        .count();
    1 + 2 * gaps
}

/// Remove and return the first `n` rows of `ranges`.
fn take_rows(ranges: &mut VecDeque<Range<usize>>, n: usize) -> Vec<Range<usize>> {
    let mut taken = vec![];
    let mut remaining = n;
    while remaining > 0 {
        let Some(range) = ranges.front_mut() else {
            break;
        };
        let len = range.end - range.start;
        if len <= remaining {
            taken.push(range.clone());
            remaining -= len;
            ranges.pop_front();
        } else {
            taken.push(range.start..range.start + remaining);
            range.start += remaining;
            remaining = 0;
        }
    }
    taken
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::array_reader::StructArrayReader;
    use crate::arrow::array_reader::test_util::make_int32_page_reader;
    use crate::arrow::arrow_reader::ArrowPredicateFn;
    use crate::arrow::arrow_reader::{RowSelection, RowSelector};
    use crate::file::metadata::page_index::{PageIndexBuilder, PageIndexProvider};
    use crate::file::page_index::offset_index::{OffsetIndexMetaData, PageLocation};
    use arrow_array::BooleanArray;
    use arrow_schema::{DataType as ArrowType, Field, Fields};

    #[test]
    fn window_run_count_matches_the_selectors_of_the_window() {
        let cases: [&[Range<usize>]; 4] = [
            std::slice::from_ref(&(3..5)),
            &[3..5, 5..9],
            &[3..5, 6..7, 7..8, 10..12],
            &[0..1, 2..3, 4..5, 6..7],
        ];
        for rows in cases {
            let start = rows[0].start;
            let end = rows.last().unwrap().end;
            let window = RowSelection::from_consecutive_ranges(
                rows.iter().map(|r| r.start - start..r.end - start),
                end - start,
            );
            assert_eq!(window_run_count(rows), window.iter().count(), "{rows:?}");
        }
        assert_eq!(window_run_count(&[3..5, 6..7, 7..8, 10..12]), 5);
    }

    #[test]
    // Verify that the size of RowGroupDecoderState does not grow too large
    fn test_structure_size() {
        assert_eq!(std::mem::size_of::<RowGroupDecoderState>(), 248);
    }

    #[test]
    fn test_loaded_row_ranges_intersect_column_page_boundaries() {
        let mut page_index = PageIndexBuilder::new(1, 2);
        let column = |first_rows: &[i64]| OffsetIndexMetaData {
            page_locations: first_rows
                .iter()
                .enumerate()
                .map(|(idx, first_row_index)| PageLocation {
                    offset: (idx * 10) as i64,
                    compressed_page_size: 10,
                    first_row_index: *first_row_index,
                })
                .collect(),
            unencoded_byte_array_data_bytes: None,
        };
        page_index
            .try_put_offset_index(column(&[0, 4, 8]), 0, 0)
            .unwrap();
        page_index
            .try_put_offset_index(column(&[0, 6, 10]), 0, 1)
            .unwrap();
        let page_index: Option<Arc<dyn PageIndexProvider>> = Some(Arc::new(page_index.build()));
        let page_index = RowGroupPageIndex::new(0, page_index);
        let selection = RowSelection::from(vec![
            RowSelector::skip(1),
            RowSelector::select(1),
            RowSelector::skip(9),
            RowSelector::select(1),
        ]);

        let loaded = loaded_row_ranges_for_projection(
            Some(&selection),
            &ProjectionMask::all(),
            Some(page_index),
            2,
            12,
        )
        .unwrap();

        assert_eq!(loaded.ranges(), &[0..4, 10..12]);
    }

    #[test]
    fn test_page_skipping_preparation_preserves_first_predicate_auto_mask() {
        let policy = RowSelectionPolicy::Auto { threshold: 4 };
        let plan_builder = ReadPlanBuilder::new(4).with_row_selection_policy(policy);

        let prepared =
            prepare_selection_for_page_skipping(plan_builder, &ProjectionMask::all(), None, 1, 12);
        assert_eq!(prepared.row_selection_policy(), &policy);
        assert!(prepared.selection().is_none());

        let data: Vec<i32> = (0..12).collect();
        let levels = vec![0; data.len()];
        let leaf = make_int32_page_reader(&data, &levels, &levels, 0, 0, None);
        let struct_type = ArrowType::Struct(Fields::from(vec![Field::new(
            "c0",
            ArrowType::Int32,
            false,
        )]));
        let struct_reader = StructArrayReader::new(struct_type, vec![leaf], 0, 0, false, None);
        let mut offset = 0usize;
        let mut predicate = ArrowPredicateFn::new(ProjectionMask::all(), move |batch| {
            let end = offset + batch.num_rows();
            let filter =
                BooleanArray::from((offset..end).map(|row| row % 2 == 0).collect::<Vec<_>>());
            offset = end;
            Ok(filter)
        });

        let prepared = prepared
            .with_predicate_options(PredicateOptions::new(
                Box::new(struct_reader),
                &mut predicate,
            ))
            .unwrap();
        let selection = prepared.selection().expect("first predicate selection");
        let reference = RowSelection::from_filters(&[BooleanArray::from(
            (0..12).map(|row| row % 2 == 0).collect::<Vec<_>>(),
        )]);

        assert_eq!(selection, &reference);
        assert!(selection.as_mask().is_some());
    }

    #[test]
    fn test_auto_keeps_mask_when_page_pruning_skips_pages() {
        let mut page_index = PageIndexBuilder::new(1, 1);
        page_index
            .try_put_offset_index(
                OffsetIndexMetaData {
                    page_locations: [0, 2, 4, 6, 8, 10]
                        .into_iter()
                        .enumerate()
                        .map(|(idx, first_row_index)| PageLocation {
                            offset: (idx * 10) as i64,
                            compressed_page_size: 10,
                            first_row_index,
                        })
                        .collect(),
                    unencoded_byte_array_data_bytes: None,
                },
                0,
                0,
            )
            .unwrap();
        let page_index: Option<Arc<dyn PageIndexProvider>> = Some(Arc::new(page_index.build()));
        let page_index = RowGroupPageIndex::new(0, page_index);
        let selection = RowSelection::from(vec![
            RowSelector::select(1),
            RowSelector::skip(10),
            RowSelector::select(1),
        ]);
        let plan_builder = ReadPlanBuilder::new(12)
            .with_selection(Some(selection))
            .with_row_selection_policy(RowSelectionPolicy::Auto { threshold: 32 });

        let prepared = prepare_selection_for_page_skipping(
            plan_builder,
            &ProjectionMask::all(),
            Some(page_index),
            1,
            12,
        );

        assert_eq!(prepared.row_selection_policy(), &RowSelectionPolicy::Mask);
    }

    /// An [`ArrayReader`] that records its `read_records` and `skip_records`
    /// calls.
    struct CallLog {
        calls: Arc<std::sync::Mutex<Vec<(&'static str, usize)>>>,
        data_type: ArrowType,
    }

    impl ArrayReader for CallLog {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn get_data_type(&self) -> &ArrowType {
            &self.data_type
        }
        fn read_records(&mut self, batch_size: usize) -> crate::errors::Result<usize> {
            self.calls.lock().unwrap().push(("read", batch_size));
            Ok(batch_size)
        }
        fn consume_batch(&mut self) -> crate::errors::Result<arrow_array::ArrayRef> {
            unimplemented!()
        }
        fn skip_records(&mut self, num_records: usize) -> crate::errors::Result<usize> {
            self.calls.lock().unwrap().push(("skip", num_records));
            Ok(num_records)
        }
        fn get_def_levels(&self) -> Option<&[i16]> {
            None
        }
        fn get_rep_levels(&self) -> Option<&[i16]> {
            None
        }
    }

    /// The calls of [`StepReader::read_rows`] and its mask, for `gaps`.
    fn read_rows_calls(gaps: Gaps) -> (Vec<(&'static str, usize)>, Vec<bool>) {
        let calls = Arc::default();
        let mut reader = StepReader {
            reader: Box::new(CallLog {
                calls: Arc::clone(&calls),
                data_type: ArrowType::Int32,
            }),
            position: 0,
            mask: BooleanBufferBuilder::new(0),
            decoded_gap: false,
        };
        reader
            .read_rows(&[0..2, 3..5, 6..7, 20..22], &gaps)
            .unwrap();
        let mask = reader.mask.finish().iter().collect();
        let calls = calls.lock().unwrap().clone();
        (calls, mask)
    }

    #[test]
    fn read_rows_decodes_a_run_of_decoded_gaps_with_one_call() {
        let (calls, mask) = read_rows_calls(Gaps::Decode(None));
        assert_eq!(calls, [("read", 22)]);
        let mut expected = vec![true, true, false, true, true, false, true];
        expected.extend([false; 13]);
        expected.extend([true, true]);
        assert_eq!(mask, expected);

        // Rows 10..20 are not loaded, so the reader skips the gap 7..20
        let loaded = LoadedRowRanges::from_selection(RowSelection::from(vec![
            RowSelector::select(10),
            RowSelector::skip(10),
            RowSelector::select(10),
        ]));
        let (calls, mask) = read_rows_calls(Gaps::Decode(Some(loaded)));
        assert_eq!(calls, [("read", 7), ("skip", 13), ("read", 2)]);
        assert_eq!(
            mask,
            [true, true, false, true, true, false, true, true, true]
        );

        let (calls, mask) = read_rows_calls(Gaps::Skip);
        assert_eq!(
            calls,
            [
                ("read", 2),
                ("skip", 1),
                ("read", 2),
                ("skip", 1),
                ("read", 1),
                ("skip", 13),
                ("read", 2)
            ]
        );
        assert_eq!(mask, [true; 7]);
    }
}

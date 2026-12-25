//! Continuous byte observations and document-boundary events.
//!
//! Bytes are never replayed or shuffled. The most recently consumed byte is
//! retained across document boundaries, so documents `ab` and `cd` produce the
//! adjacent predictions `(a,b)`, `(b,c)`, and `(c,d)`. The final byte has no
//! padded target and is discarded only after its document boundary is emitted.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::data::{DataError, DataLoader, Document, DocumentStream, Split};
use crate::event::LabeledEvent;

pub const BYTE_INPUT_DIMENSIONS: usize = 8;
pub const BYTE_TARGET_DIMENSIONS: usize = 8;

/// A boundary after one complete document, including the final document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocBoundary {
    pub time: u64,
    /// Zero-based frame index within the loader's split.
    pub document_index: u64,
}

/// One item in the continuous observation timeline.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Eight +/-1 input contacts and an eight-contact next-byte target.
    Byte(LabeledEvent),
    DocBoundary(DocBoundary),
}

impl StreamEvent {
    pub fn time(&self) -> u64 {
        match self {
            Self::Byte(observation) => observation.event.time,
            Self::DocBoundary(boundary) => boundary.time,
        }
    }
}

/// Errors from corpus decoding, cursor validation, or timeline construction.
#[derive(Debug)]
pub enum StreamError {
    Data(DataError),
    Cursor(StreamCursorError),
    SourceMismatch {
        expected: PathBuf,
        actual: PathBuf,
    },
    SplitMismatch {
        expected: Split,
        actual: Split,
    },
    CursorOutOfRange(&'static str),
    TimeOverflow,
}

impl fmt::Display for StreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(error) => error.fmt(formatter),
            Self::Cursor(error) => error.fmt(formatter),
            Self::SourceMismatch { expected, actual } => write!(
                formatter,
                "cursor source mismatch: expected {}, got {}",
                expected.display(),
                actual.display()
            ),
            Self::SplitMismatch { expected, actual } => write!(
                formatter,
                "cursor split mismatch: expected {expected}, got {actual}"
            ),
            Self::CursorOutOfRange(detail) => write!(formatter, "cursor out of range: {detail}"),
            Self::TimeOverflow => formatter.write_str("observation timestamp overflow"),
        }
    }
}

impl Error for StreamError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Data(error) => Some(error),
            Self::Cursor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<DataError> for StreamError {
    fn from(error: DataError) -> Self {
        Self::Data(error)
    }
}

impl From<StreamCursorError> for StreamError {
    fn from(error: StreamCursorError) -> Self {
        Self::Cursor(error)
    }
}

/// Complete resumable position in one split's observation timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamCursor {
    pub source: PathBuf,
    pub split: Split,
    /// Verified whole-file SHA256 for a test split; absent for train and valid.
    pub test_bin_sha256: Option<String>,
    /// Current frame index, or one past the final frame when finished.
    pub document_index: u64,
    /// Next unconsumed byte offset in the current document.
    pub byte_offset: u64,
    /// Last consumed byte, retained across a boundary for the next prediction.
    pub pending_byte: Option<u8>,
    /// Boundary currently waiting to be emitted.
    pub pending_boundary: Option<u64>,
    /// The current document's boundary was emitted and the next frame is due.
    pub needs_advance: bool,
    pub next_time: u64,
    pub finished: bool,
}

impl StreamCursor {
    /// Encode a cursor without external serialization dependencies.
    pub fn to_bytes(&self) -> Vec<u8> {
        let source = path_bytes(&self.source);
        let mut bytes = Vec::with_capacity(83 + source.len());
        bytes.extend_from_slice(CURSOR_MAGIC);
        bytes.push(CURSOR_VERSION);
        bytes.push(split_code(self.split));
        let mut flags = 0_u8;
        if self.finished {
            flags |= FLAG_FINISHED;
        }
        if self.needs_advance {
            flags |= FLAG_NEEDS_ADVANCE;
        }
        if self.pending_boundary.is_some() {
            flags |= FLAG_BOUNDARY;
        }
        if self.pending_byte.is_some() {
            flags |= FLAG_PENDING_BYTE;
        }
        bytes.push(flags);
        bytes.extend_from_slice(&(source.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&source);
        bytes.extend_from_slice(&self.document_index.to_le_bytes());
        bytes.extend_from_slice(&self.byte_offset.to_le_bytes());
        bytes.push(self.pending_byte.unwrap_or(0));
        bytes.extend_from_slice(&self.pending_boundary.unwrap_or(u64::MAX).to_le_bytes());
        bytes.extend_from_slice(&self.next_time.to_le_bytes());
        if let Some(seal) = &self.test_bin_sha256 {
            bytes.extend_from_slice(seal.as_bytes());
        } else {
            bytes.extend_from_slice(&[0_u8; TEST_BIN_SHA256_HEX_BYTES]);
        }
        bytes
    }

    /// Decode and structurally validate a saved cursor.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, StreamCursorError> {
        let mut decoder = CursorDecoder { bytes, offset: 0 };
        if decoder.read_bytes(CURSOR_MAGIC.len())? != CURSOR_MAGIC {
            return Err(StreamCursorError::InvalidMagic);
        }
        if decoder.read_u8()? != CURSOR_VERSION {
            return Err(StreamCursorError::UnsupportedVersion);
        }
        let split = split_from_code(decoder.read_u8()?)?;
        let flags = decoder.read_u8()?;
        if flags & !VALID_FLAGS != 0 {
            return Err(StreamCursorError::InvalidFlags);
        }
        let source_length = usize::try_from(decoder.read_u64()?)
            .map_err(|_| StreamCursorError::InvalidSource)?;
        let source = path_from_bytes(decoder.read_bytes(source_length)?)?;
        let document_index = decoder.read_u64()?;
        let byte_offset = decoder.read_u64()?;
        let pending_byte = if flags & FLAG_PENDING_BYTE != 0 {
            Some(decoder.read_u8()?)
        } else {
            let _ = decoder.read_u8()?;
            None
        };
        let pending_boundary = if flags & FLAG_BOUNDARY != 0 {
            Some(decoder.read_u64()?)
        } else {
            let _ = decoder.read_u64()?;
            None
        };
        let next_time = decoder.read_u64()?;
        let seal_bytes = decoder.read_bytes(TEST_BIN_SHA256_HEX_BYTES)?;
        let test_bin_sha256 = if split == Split::Test {
            let seal = std::str::from_utf8(seal_bytes)
                .map_err(|_| StreamCursorError::InvalidTestSeal)?;
            if seal.len() != TEST_BIN_SHA256_HEX_BYTES
                || !seal.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(StreamCursorError::InvalidTestSeal);
            }
            Some(seal.to_ascii_lowercase())
        } else {
            if seal_bytes.iter().any(|byte| *byte != 0) {
                return Err(StreamCursorError::InvalidState);
            }
            None
        };
        if decoder.offset != bytes.len() {
            return Err(StreamCursorError::TrailingData);
        }

        let finished = flags & FLAG_FINISHED != 0;
        let needs_advance = flags & FLAG_NEEDS_ADVANCE != 0;
        if finished && (needs_advance || pending_boundary.is_some() || pending_byte.is_some()) {
            return Err(StreamCursorError::InvalidState);
        }
        if pending_boundary.is_some() && !needs_advance {
            return Err(StreamCursorError::InvalidState);
        }

        Ok(Self {
            source,
            split,
            test_bin_sha256,
            document_index,
            byte_offset,
            pending_byte,
            pending_boundary,
            needs_advance,
            next_time,
            finished,
        })
    }
}

/// Errors produced by [`StreamCursor::from_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamCursorError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion,
    InvalidSplit,
    InvalidFlags,
    InvalidSource,
    InvalidTestSeal,
    InvalidState,
    TrailingData,
}

impl fmt::Display for StreamCursorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Truncated => "truncated stream cursor",
            Self::InvalidMagic => "invalid stream cursor magic",
            Self::UnsupportedVersion => "unsupported stream cursor version",
            Self::InvalidSplit => "invalid stream cursor split",
            Self::InvalidFlags => "invalid stream cursor flags",
            Self::InvalidSource => "invalid stream cursor source path",
            Self::InvalidTestSeal => "invalid test.bin SHA256 in stream cursor",
            Self::InvalidState => "inconsistent stream cursor state",
            Self::TrailingData => "trailing data in stream cursor",
        };
        formatter.write_str(message)
    }
}

impl Error for StreamCursorError {}

/// A forward-only stream over exactly one corpus split.
#[derive(Debug)]
pub struct ObservationStream {
    source: PathBuf,
    split: Split,
    test_bin_sha256: Option<String>,
    documents: DocumentStream,
    current: Option<Document>,
    document_index: u64,
    byte_offset: usize,
    pending_byte: Option<u8>,
    pending_boundary: Option<u64>,
    needs_advance: bool,
    next_time: u64,
    finished: bool,
}

impl ObservationStream {
    pub fn new(loader: DataLoader) -> Result<Self, StreamError> {
        let source = loader.path().to_path_buf();
        let split = loader.split();
        let mut documents = loader.into_documents()?;
        let test_bin_sha256 = documents.test_bin_sha256().map(str::to_owned);
        let current = documents.next().transpose()?;
        let document_index = current
            .as_ref()
            .map(|document| document.index)
            .unwrap_or(0);
        Ok(Self {
            source,
            split,
            test_bin_sha256,
            documents,
            current,
            document_index,
            byte_offset: 0,
            pending_byte: None,
            pending_boundary: None,
            needs_advance: false,
            next_time: 0,
            finished: false,
        })
    }

    /// Resume from a cursor on the same source path and split.
    pub fn restore(loader: DataLoader, cursor: &StreamCursor) -> Result<Self, StreamError> {
        if loader.path() != cursor.source {
            return Err(StreamError::SourceMismatch {
                expected: cursor.source.clone(),
                actual: loader.path().to_path_buf(),
            });
        }
        if loader.split() != cursor.split {
            return Err(StreamError::SplitMismatch {
                expected: cursor.split,
                actual: loader.split(),
            });
        }

        if loader.split() == Split::Test {
            let expected = cursor
                .test_bin_sha256
                .as_deref()
                .ok_or(DataError::TestSealRequired)?;
            let actual = loader
                .test_bin_sha256()
                .ok_or(DataError::TestSealRequired)?;
            if expected != actual {
                return Err(DataError::TestSealMismatch {
                    expected: expected.to_owned(),
                    actual: actual.to_owned(),
                }
                .into());
            }
        } else if cursor.test_bin_sha256.is_some() {
            return Err(StreamCursorError::InvalidState.into());
        }

        let source = loader.path().to_path_buf();
        let split = loader.split();
        let mut documents = loader.into_documents()?;
        let test_bin_sha256 = documents.test_bin_sha256().map(str::to_owned);
        let mut current = None;
        if cursor.finished
            && (cursor.needs_advance
                || cursor.pending_boundary.is_some()
                || cursor.pending_byte.is_some()
                || cursor.byte_offset != 0)
        {
            return Err(StreamError::CursorOutOfRange("inconsistent finished cursor"));
        }
        if !cursor.finished {
            for expected_index in 0..=cursor.document_index {
                let document = documents
                    .next()
                    .ok_or(StreamError::CursorOutOfRange("document index exceeds split"))?
                    .map_err(StreamError::Data)?;
                if document.index != expected_index {
                    return Err(StreamError::CursorOutOfRange("non-contiguous document index"));
                }
                if expected_index == cursor.document_index {
                    current = Some(document);
                }
            }
            let document = current
                .as_ref()
                .ok_or(StreamError::CursorOutOfRange("missing current document"))?;
            let byte_offset = usize::try_from(cursor.byte_offset)
                .map_err(|_| StreamError::CursorOutOfRange("byte offset exceeds usize"))?;
            if byte_offset > document.payload.len()
                || (!document.payload.is_empty()
                    && byte_offset == document.payload.len()
                    && !cursor.needs_advance
                    && cursor.pending_byte.is_none())
            {
                return Err(StreamError::CursorOutOfRange("byte offset exceeds document"));
            }
            if cursor.needs_advance && byte_offset != document.payload.len() {
                return Err(StreamError::CursorOutOfRange("advance cursor is not at document end"));
            }
            if cursor.pending_boundary.is_some()
                && (cursor.pending_boundary != Some(document.index)
                    || byte_offset != document.payload.len())
            {
                return Err(StreamError::CursorOutOfRange("boundary does not match document end"));
            }
        }

        Ok(Self {
            source,
            split,
            test_bin_sha256,
            documents,
            current,
            document_index: cursor.document_index,
            byte_offset: if cursor.finished {
                0
            } else {
                cursor.byte_offset as usize
            },
            pending_byte: cursor.pending_byte,
            pending_boundary: cursor.pending_boundary,
            needs_advance: cursor.needs_advance,
            next_time: cursor.next_time,
            finished: cursor.finished,
        })
    }

    pub fn save_cursor(&self) -> StreamCursor {
        StreamCursor {
            source: self.source.clone(),
            split: self.split,
            test_bin_sha256: self.test_bin_sha256.clone(),
            document_index: self.document_index,
            byte_offset: self.byte_offset as u64,
            pending_byte: self.pending_byte,
            pending_boundary: self.pending_boundary,
            needs_advance: self.needs_advance,
            next_time: self.next_time,
            finished: self.finished,
        }
    }

    pub fn cursor(&self) -> StreamCursor {
        self.save_cursor()
    }

    pub fn split(&self) -> Split {
        self.split
    }

    /// The verified whole-file test.bin SHA256 retained by this stream.
    pub fn test_bin_sha256(&self) -> Option<&str> {
        self.test_bin_sha256.as_deref()
    }

    fn advance_document(&mut self) -> Result<(), StreamError> {
        let completed_index = self
            .current
            .take()
            .ok_or(StreamError::CursorOutOfRange("no current document to advance"))?
            .index;
        match self.documents.next() {
            Some(Ok(document)) => {
                self.document_index = document.index;
                self.current = Some(document);
                self.byte_offset = 0;
                self.needs_advance = false;
                Ok(())
            }
            Some(Err(error)) => {
                self.finished = true;
                Err(StreamError::Data(error))
            }
            None => {
                self.document_index = completed_index + 1;
                self.byte_offset = 0;
                self.pending_byte = None;
                self.needs_advance = false;
                self.finished = true;
                Ok(())
            }
        }
    }
}

impl Iterator for ObservationStream {
    type Item = Result<StreamEvent, StreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.finished {
                return None;
            }

            if let Some(document_index) = self.pending_boundary.take() {
                let Some(time) = self.next_time.checked_add(1) else {
                    self.finished = true;
                    return Some(Err(StreamError::TimeOverflow));
                };
                let event_time = self.next_time;
                self.next_time = time;
                return Some(Ok(StreamEvent::DocBoundary(DocBoundary {
                    time: event_time,
                    document_index,
                })));
            }

            if self.needs_advance {
                self.needs_advance = false;
                if let Err(error) = self.advance_document() {
                    return Some(Err(error));
                }
                continue;
            }

            let Some(document) = self.current.as_ref() else {
                self.finished = true;
                return None;
            };
            if self.byte_offset >= document.payload.len() {
                self.pending_boundary = Some(document.index);
                self.needs_advance = true;
                continue;
            }

            let byte = document.as_bytes()[self.byte_offset];
            let previous = self.pending_byte.replace(byte);
            self.byte_offset += 1;
            if let Some(previous) = previous {
                let Some(time) = self.next_time.checked_add(1) else {
                    self.finished = true;
                    return Some(Err(StreamError::TimeOverflow));
                };
                let event_time = self.next_time;
                self.next_time = time;
                return Some(Ok(StreamEvent::Byte(LabeledEvent::byte(
                    event_time, previous, byte,
                ))));
            }
        }
    }
}

impl std::iter::FusedIterator for ObservationStream {}

const CURSOR_MAGIC: &[u8; 7] = b"LFCSTR1";
const CURSOR_VERSION: u8 = 2;
const TEST_BIN_SHA256_HEX_BYTES: usize = 64;
const FLAG_FINISHED: u8 = 1 << 0;
const FLAG_NEEDS_ADVANCE: u8 = 1 << 1;
const FLAG_BOUNDARY: u8 = 1 << 2;
const FLAG_PENDING_BYTE: u8 = 1 << 3;
const VALID_FLAGS: u8 = FLAG_FINISHED | FLAG_NEEDS_ADVANCE | FLAG_BOUNDARY | FLAG_PENDING_BYTE;

fn split_code(split: Split) -> u8 {
    match split {
        Split::Train => 0,
        Split::Valid => 1,
        Split::Test => 2,
    }
}

fn split_from_code(code: u8) -> Result<Split, StreamCursorError> {
    match code {
        0 => Ok(Split::Train),
        1 => Ok(Split::Valid),
        2 => Ok(Split::Test),
        _ => Err(StreamCursorError::InvalidSplit),
    }
}

struct CursorDecoder<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> CursorDecoder<'a> {
    fn read_bytes(&mut self, length: usize) -> Result<&'a [u8], StreamCursorError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or(StreamCursorError::Truncated)?;
        if end > self.bytes.len() {
            return Err(StreamCursorError::Truncated);
        }
        let value = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(value)
    }

    fn read_u8(&mut self) -> Result<u8, StreamCursorError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u64(&mut self) -> Result<u64, StreamCursorError> {
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(self.read_bytes(8)?);
        Ok(u64::from_le_bytes(bytes))
    }
}

#[cfg(windows)]
fn path_bytes(path: &Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;

    path.as_os_str().encode_wide().flat_map(u16::to_le_bytes).collect()
}

#[cfg(windows)]
fn path_from_bytes(bytes: &[u8]) -> Result<PathBuf, StreamCursorError> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    if bytes.len() % 2 != 0 {
        return Err(StreamCursorError::InvalidSource);
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    Ok(PathBuf::from(OsString::from_wide(&units)))
}

#[cfg(unix)]
fn path_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;

    path.as_os_str().as_bytes().to_vec()
}

#[cfg(unix)]
fn path_from_bytes(bytes: &[u8]) -> Result<PathBuf, StreamCursorError> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    Ok(PathBuf::from(OsString::from_vec(bytes.to_vec())))
}

#[cfg(not(any(windows, unix)))]
fn path_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().into_owned().into_bytes()
}

#[cfg(not(any(windows, unix)))]
fn path_from_bytes(bytes: &[u8]) -> Result<PathBuf, StreamCursorError> {
    String::from_utf8(bytes.to_vec())
        .map(PathBuf::from)
        .map_err(|_| StreamCursorError::InvalidSource)
}

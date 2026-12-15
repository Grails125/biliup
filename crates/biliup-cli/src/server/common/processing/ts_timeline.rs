//! Inspect and losslessly repair MPEG-TS timestamp discontinuities (backward
//! replays, large forward gaps, 33-bit PTS wraparounds, and broken continuity
//! counters) so long/cross-day HLS recordings never trigger Bilibili's
//! `code: 21588` (`bvc_check`: 时间戳跳变) rejection.

use crate::server::errors::{AppError, AppResult};
use bytes::Bytes;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::SystemTime;
use tracing::{info, warn};

const PACKET_SIZE: usize = 188;
const SYNC_BYTE: u8 = 0x47;
const NULL_PID: u16 = 0x1FFF;
const WRAP_33: i64 = 1 << 33;
/// Start every repaired TS segment cleanly at 1.0s (90 kHz clock), matching
/// standard MPEG-TS muxer conventions and preventing 33-bit wrap inside a file.
const INITIAL_OUT_TS: i64 = 90_000;
/// Normal A/V interleave tolerance behind the global raw high-water mark (-1.5s).
const BACKWARD_TOLERANCE: i64 = -135_000;
/// Backward jumps within 120s behind the high-water mark are stale/replayed CDN
/// segments and are dropped until the stream catches up; jumps further back
/// (e.g. upstream encoder reset to 0) trigger a smooth offset rebase.
const MAX_DUPLICATE_LOOKBACK: i64 = 120 * 90_000;
/// Forward jump threshold in live/repair mode (+3.0s) that triggers a smooth
/// timestamp rebase across HLS gaps or playlist stalls.
const FORWARD_GAP_REBASE: i64 = 3 * 90_000;
/// Inspection threshold for already-written TS files (+3.5s) — strictly above
/// `FORWARD_GAP_REBASE` so repaired files are guaranteed idempotent.
const FORWARD_GAP_INSPECT: i64 = 315_000;
/// Advance across a rebased discontinuity (+100ms) so both audio and video PIDs
/// remain strictly monotonic even when interleaved up to ~100ms apart.
const REBASE_STEP: i64 = 9_000;
/// Maximum sane `PTS - DTS` composition offset (2.0s).
const MAX_PTS_DTS_OFFSET: i64 = 2 * 90_000;
const IO_BUF_SIZE: usize = 256 * 1024;

#[inline]
fn delta33(a: i64, b: i64) -> i64 {
    let d = (a - b).rem_euclid(WRAP_33);
    if d >= WRAP_33 / 2 { d - WRAP_33 } else { d }
}

#[inline]
fn read_ts(b: &[u8]) -> i64 {
    (((b[0] >> 1) & 0x07) as i64) << 30
        | (b[1] as i64) << 22
        | ((b[2] >> 1) as i64) << 15
        | (b[3] as i64) << 7
        | (b[4] >> 1) as i64
}

#[inline]
fn write_ts(b: &mut [u8], value: i64) {
    let v = value.rem_euclid(WRAP_33);
    b[0] = (b[0] & 0xF1) | ((((v >> 30) & 0x07) as u8) << 1);
    b[1] = (v >> 22) as u8;
    b[2] = ((((v >> 15) & 0x7F) as u8) << 1) | 1;
    b[3] = (v >> 7) as u8;
    b[4] = (((v & 0x7F) as u8) << 1) | 1;
}

#[inline]
fn read_pcr(b: &[u8]) -> i64 {
    (b[0] as i64) << 25
        | (b[1] as i64) << 17
        | (b[2] as i64) << 9
        | (b[3] as i64) << 1
        | (b[4] >> 7) as i64
}

#[inline]
fn write_pcr(b: &mut [u8], value: i64) {
    let v = value.rem_euclid(WRAP_33);
    b[0] = (v >> 25) as u8;
    b[1] = (v >> 17) as u8;
    b[2] = (v >> 9) as u8;
    b[3] = (v >> 1) as u8;
    b[4] = (b[4] & 0x7F) | (((v & 1) as u8) << 7);
}

#[inline]
fn find_sync_offset(buf: &[u8]) -> Option<usize> {
    let limit = buf.len().min(PACKET_SIZE);
    for i in 0..limit {
        if buf[i] == SYNC_BYTE && (i + PACKET_SIZE >= buf.len() || buf[i + PACKET_SIZE] == SYNC_BYTE)
        {
            return Some(i);
        }
    }
    None
}

#[inline]
fn is_media_stream_id(stream_id: u8) -> bool {
    (0xC0..=0xEF).contains(&stream_id)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TsInspection {
    pub pes_packets: usize,
    pub backward_jumps: usize,
    pub non_monotonic_pes: usize,
    pub forward_gaps: usize,
    pub discontinuity_flags: usize,
}

impl TsInspection {
    pub(crate) fn needs_repair(self) -> bool {
        self.pes_packets > 0
            && (self.backward_jumps > 0
                || self.non_monotonic_pes > 0
                || self.forward_gaps > 0
                || self.discontinuity_flags > 0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ChunkRepairStats {
    pub emitted_pes: usize,
    pub dropped_pes: usize,
    pub rebased: usize,
}

/// Stateful packet-level MPEG-TS timeline repairer usable both in-memory for
/// live `mesio` HLS streams and streaming on completed `.ts` files.
#[derive(Debug, Default)]
pub(crate) struct TsTimelineRepairer {
    raw_ref: Option<i64>,
    raw_high_water: i64,
    out_offset: i64,
    out_high_water: i64,
    last_out_dts: HashMap<u16, i64>,
    dropping: HashMap<u16, bool>,
    next_cc: HashMap<u16, u8>,
    last_pcr_out: i64,
}

impl TsTimelineRepairer {
    pub(crate) fn new() -> Self {
        Self {
            out_high_water: INITIAL_OUT_TS,
            ..Self::default()
        }
    }

    /// Reset per-file output clock and continuity counters at a segment file
    /// rotation boundary while keeping `raw_high_water` tracking optional.
    /// Starting each output `.ts` file fresh at `1.0s` prevents 33-bit PTS
    /// wraparound across multi-day live streams.
    pub(crate) fn reset_segment(&mut self) {
        self.raw_ref = None;
        self.raw_high_water = 0;
        self.out_offset = 0;
        self.out_high_water = INITIAL_OUT_TS;
        self.last_out_dts.clear();
        self.dropping.clear();
        self.next_cc.clear();
        self.last_pcr_out = 0;
    }

    #[inline]
    fn unwrap_raw(&self, raw33: i64) -> i64 {
        let anchor = self.raw_ref.unwrap_or(raw33);
        anchor + delta33(raw33, anchor.rem_euclid(WRAP_33))
    }

    /// Process a single 188-byte TS packet in place. Returns `true` if the
    /// packet should be emitted to output, or `false` if dropped.
    fn process_packet(
        &mut self,
        pkt: &mut [u8; PACKET_SIZE],
        stats: &mut ChunkRepairStats,
    ) -> bool {
        if pkt[0] != SYNC_BYTE {
            return false;
        }
        let pusi = (pkt[1] & 0x40) != 0;
        let pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
        if pid == NULL_PID {
            return false;
        }
        let afc = (pkt[3] >> 4) & 0x03;
        let has_af = afc == 2 || afc == 3;
        let afl = if has_af { pkt[4] as usize } else { 0 };
        let payload_pos = if has_af { 5 + afl } else { 4 };
        let has_payload = (afc == 1 || afc == 3) && payload_pos < PACKET_SIZE;

        let is_pes_start = pusi
            && has_payload
            && payload_pos + 14 <= PACKET_SIZE
            && pkt[payload_pos] == 0
            && pkt[payload_pos + 1] == 0
            && pkt[payload_pos + 2] == 1
            && is_media_stream_id(pkt[payload_pos + 3]);

        if is_pes_start {
            let pts_dts_flags = (pkt[payload_pos + 7] >> 6) & 0x03;
            if pts_dts_flags == 2 || pts_dts_flags == 3 {
                let raw_pts = read_ts(&pkt[payload_pos + 9..payload_pos + 14]);
                let has_dts = pts_dts_flags == 3 && payload_pos + 19 <= PACKET_SIZE;
                let raw_dts = if has_dts {
                    read_ts(&pkt[payload_pos + 14..payload_pos + 19])
                } else {
                    raw_pts
                };
                let mut pts_dts_diff = delta33(raw_pts, raw_dts);
                if !(0..=MAX_PTS_DTS_OFFSET).contains(&pts_dts_diff) {
                    pts_dts_diff = 0;
                }

                if self.raw_ref.is_none() {
                    self.raw_ref = Some(raw_dts);
                    self.raw_high_water = raw_dts;
                    self.out_offset = INITIAL_OUT_TS - raw_dts;
                }

                let mut u_dts = self.unwrap_raw(raw_dts);
                let gap = u_dts - self.raw_high_water;

                if gap < BACKWARD_TOLERANCE {
                    if -gap < MAX_DUPLICATE_LOOKBACK {
                        // Stale/replayed old HLS packets from CDN: drop this PES cleanly.
                        self.dropping.insert(pid, true);
                        stats.dropped_pes += 1;
                        return false;
                    } else {
                        // True encoder reset (e.g. reset to 0): rebase smoothly.
                        stats.rebased += 1;
                        self.raw_ref = Some(raw_dts);
                        u_dts = raw_dts;
                        self.raw_high_water = u_dts;
                        self.out_offset = (self.out_high_water + REBASE_STEP) - u_dts;
                    }
                } else if gap > FORWARD_GAP_REBASE {
                    // Large forward jump (GapSkipped / playlist stall): rebase smoothly.
                    stats.rebased += 1;
                    self.raw_ref = Some(raw_dts);
                    u_dts = raw_dts;
                    self.raw_high_water = u_dts;
                    self.out_offset = (self.out_high_water + REBASE_STEP) - u_dts;
                } else if u_dts > self.raw_high_water {
                    self.raw_high_water = u_dts;
                    self.raw_ref = Some(u_dts);
                }

                let out_dts = u_dts + self.out_offset;
                if self
                    .last_out_dts
                    .get(&pid)
                    .is_some_and(|&prev| out_dts <= prev)
                {
                    self.dropping.insert(pid, true);
                    stats.dropped_pes += 1;
                    return false;
                }

                self.dropping.insert(pid, false);
                let out_pts = out_dts + pts_dts_diff;
                self.last_out_dts.insert(pid, out_dts);
                if out_dts > self.out_high_water {
                    self.out_high_water = out_dts;
                }

                write_ts(&mut pkt[payload_pos + 9..payload_pos + 14], out_pts.max(0));
                if has_dts {
                    write_ts(&mut pkt[payload_pos + 14..payload_pos + 19], out_dts.max(0));
                }
                stats.emitted_pes += 1;
            } else {
                self.dropping.insert(pid, false);
            }
        }

        if self.dropping.get(&pid).copied().unwrap_or(false) {
            return false;
        }

        // Clear discontinuity_indicator and rewrite PCR using the unified offset.
        if has_af && afl > 0 && 5 < PACKET_SIZE {
            pkt[5] &= !0x80;
            if (pkt[5] & 0x10) != 0 && afl >= 7 && 12 <= PACKET_SIZE && self.raw_ref.is_some() {
                let pcr_raw = read_pcr(&pkt[6..11]);
                let mut pcr_out = self.unwrap_raw(pcr_raw) + self.out_offset;
                if pcr_out < self.last_pcr_out {
                    pcr_out = self.last_pcr_out;
                }
                if (pcr_out - self.out_high_water).abs() > 90_000 {
                    pcr_out = self.last_pcr_out.max(self.out_high_water - 9_000);
                }
                self.last_pcr_out = pcr_out;
                write_pcr(&mut pkt[6..11], pcr_out.max(0));
            }
        }

        // Renumber continuity counter monotonically per PID.
        let cc_entry = self.next_cc.entry(pid).or_insert(0);
        if (afc & 0x01) != 0 {
            let cc = *cc_entry;
            pkt[3] = (pkt[3] & 0xF0) | cc;
            *cc_entry = (cc + 1) & 0x0F;
        } else {
            let cc = cc_entry.wrapping_sub(1) & 0x0F;
            pkt[3] = (pkt[3] & 0xF0) | cc;
        }

        true
    }

    /// Repair an in-memory HLS TS segment chunk. Returns `(repaired_bytes, stats)`.
    /// Callers in live recording can skip chunks where `emitted_pes == 0 && dropped_pes > 0`.
    pub(crate) fn repair_chunk(&mut self, input: &[u8]) -> (Bytes, ChunkRepairStats) {
        let mut stats = ChunkRepairStats::default();
        let Some(sync) = find_sync_offset(input) else {
            return (Bytes::copy_from_slice(input), stats);
        };
        let aligned = &input[sync..];
        let packet_count = aligned.len() / PACKET_SIZE;
        let mut out = Vec::with_capacity(packet_count * PACKET_SIZE);
        let mut pkt = [0u8; PACKET_SIZE];
        for chunk in aligned.chunks_exact(PACKET_SIZE) {
            pkt.copy_from_slice(chunk);
            if self.process_packet(&mut pkt, &mut stats) {
                out.extend_from_slice(&pkt);
            }
        }
        (Bytes::from(out), stats)
    }
}

fn read_non_eintr(file: &mut File, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match file.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Returns `true` if `path` looks like an MPEG-TS file (`.ts`/`.m2ts` extension
/// and valid `0x47` sync bytes at offset 0 and 188).
pub(crate) fn is_mpeg_ts_file(path: &Path) -> std::io::Result<bool> {
    let ext_match = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ts") || e.eq_ignore_ascii_case("m2ts"));
    if !ext_match {
        return Ok(false);
    }
    let mut file = File::open(path)?;
    let mut head = [0u8; PACKET_SIZE * 2];
    let mut n = 0usize;
    while n < head.len() {
        let r = read_non_eintr(&mut file, &mut head[n..])?;
        if r == 0 {
            break;
        }
        n += r;
    }
    if n < PACKET_SIZE {
        return Ok(false);
    }
    Ok(find_sync_offset(&head[..n]).is_some())
}

/// Fast read-only sequential scan of an MPEG-TS file to detect timestamp jumps,
/// duplicate/non-monotonic DTS, or discontinuity flags.
pub(crate) fn inspect_ts_file(path: &Path) -> std::io::Result<TsInspection> {
    let mut file = File::open(path)?;
    let mut inspection = TsInspection::default();

    let mut raw_ref: Option<i64> = None;
    let mut raw_high_water: i64 = 0;
    let mut last_pid_dts: HashMap<u16, i64> = HashMap::new();

    let mut buf = vec![0u8; IO_BUF_SIZE];
    let mut leftover = 0usize;
    let mut synced = false;

    loop {
        let n = read_non_eintr(&mut file, &mut buf[leftover..])?;
        let total = leftover + n;
        if total < PACKET_SIZE {
            if n == 0 {
                break;
            }
            leftover = total;
            continue;
        }
        let start = if !synced {
            synced = true;
            match find_sync_offset(&buf[..total]) {
                Some(off) => off,
                None => return Ok(inspection),
            }
        } else {
            0
        };
        let usable = ((total - start) / PACKET_SIZE) * PACKET_SIZE;
        let slice = &buf[start..start + usable];
        for pkt in slice.chunks_exact(PACKET_SIZE) {
            if pkt[0] != SYNC_BYTE {
                continue;
            }
            let pusi = (pkt[1] & 0x40) != 0;
            let pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
            if pid == NULL_PID {
                continue;
            }
            let afc = (pkt[3] >> 4) & 0x03;
            let has_af = afc == 2 || afc == 3;
            let afl = if has_af { pkt[4] as usize } else { 0 };
            if has_af && afl > 0 && (pkt[5] & 0x80) != 0 {
                inspection.discontinuity_flags += 1;
            }
            let payload_pos = if has_af { 5 + afl } else { 4 };
            let has_payload = (afc == 1 || afc == 3) && payload_pos < PACKET_SIZE;
            if pusi
                && has_payload
                && payload_pos + 14 <= PACKET_SIZE
                && pkt[payload_pos] == 0
                && pkt[payload_pos + 1] == 0
                && pkt[payload_pos + 2] == 1
                && is_media_stream_id(pkt[payload_pos + 3])
            {
                let pts_dts_flags = (pkt[payload_pos + 7] >> 6) & 0x03;
                if pts_dts_flags == 2 || pts_dts_flags == 3 {
                    inspection.pes_packets += 1;
                    let raw_pts = read_ts(&pkt[payload_pos + 9..payload_pos + 14]);
                    let has_dts = pts_dts_flags == 3 && payload_pos + 19 <= PACKET_SIZE;
                    let raw_dts = if has_dts {
                        read_ts(&pkt[payload_pos + 14..payload_pos + 19])
                    } else {
                        raw_pts
                    };
                    if raw_ref.is_none() {
                        raw_ref = Some(raw_dts);
                        raw_high_water = raw_dts;
                    }
                    let anchor = raw_ref.unwrap();
                    let u_dts = anchor + delta33(raw_dts, anchor.rem_euclid(WRAP_33));
                    let gap = u_dts - raw_high_water;
                    if gap < BACKWARD_TOLERANCE {
                        inspection.backward_jumps += 1;
                    } else if gap > FORWARD_GAP_INSPECT {
                        inspection.forward_gaps += 1;
                        raw_high_water = u_dts;
                        raw_ref = Some(u_dts);
                    } else if u_dts > raw_high_water {
                        raw_high_water = u_dts;
                        raw_ref = Some(u_dts);
                    }
                    if let Some(&prev) = last_pid_dts.get(&pid)
                        && delta33(raw_dts, prev) <= 0
                    {
                        inspection.non_monotonic_pes += 1;
                    }
                    last_pid_dts.insert(pid, raw_dts);
                }
            }
        }
        let rem = total - (start + usable);
        if rem > 0 {
            buf.copy_within(start + usable..total, 0);
        }
        leftover = rem;
        if n == 0 {
            break;
        }
    }

    Ok(inspection)
}

fn stream_repair_file(src: &Path, output: File) -> std::io::Result<ChunkRepairStats> {
    let mut input = File::open(src)?;
    let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, output);

    let mut repairer = TsTimelineRepairer::new();
    let mut stats = ChunkRepairStats::default();
    let mut buf = vec![0u8; IO_BUF_SIZE];
    let mut leftover = 0usize;
    let mut synced = false;
    let mut pkt = [0u8; PACKET_SIZE];

    loop {
        let n = read_non_eintr(&mut input, &mut buf[leftover..])?;
        let total = leftover + n;
        if total < PACKET_SIZE {
            if n == 0 {
                break;
            }
            leftover = total;
            continue;
        }
        let start = if !synced {
            synced = true;
            match find_sync_offset(&buf[..total]) {
                Some(off) => off,
                None => break,
            }
        } else {
            0
        };
        let usable = ((total - start) / PACKET_SIZE) * PACKET_SIZE;
        for chunk in buf[start..start + usable].chunks_exact(PACKET_SIZE) {
            pkt.copy_from_slice(chunk);
            if repairer.process_packet(&mut pkt, &mut stats) {
                writer.write_all(&pkt)?;
            }
        }
        let rem = total - (start + usable);
        if rem > 0 {
            buf.copy_within(start + usable..total, 0);
        }
        leftover = rem;
        if n == 0 {
            break;
        }
    }
    writer.flush()?;
    Ok(stats)
}

/// Inspect a completed `.ts`/`.m2ts` file and losslessly repair it in place
/// only when timestamp discontinuities, backward replays, or non-monotonic DTS
/// are detected. Healthy files are untouched (`Ok(false)`).
pub(crate) async fn repair_ts_file_if_needed(path: &Path) -> AppResult<bool> {
    let path_owned = path.to_path_buf();
    let is_ts = tokio::task::spawn_blocking(move || is_mpeg_ts_file(&path_owned))
        .await
        .map_err(|e| AppError::Custom(format!("检查 TS 容器失败: {e}")))?
        .map_err(|e| AppError::Custom(format!("检查 TS 容器失败: {e}")))?;
    if !is_ts {
        return Ok(false);
    }

    let before = FileIdentity::read(path)?;
    let inspect_path = path.to_path_buf();
    let inspection = tokio::task::spawn_blocking(move || inspect_ts_file(&inspect_path))
        .await
        .map_err(|e| AppError::Custom(format!("检查 TS 时间戳失败: {e}")))?
        .map_err(|e| AppError::Custom(format!("检查 TS 时间戳失败: {e}")))?;
    if !inspection.needs_repair() {
        return Ok(false);
    }

    warn!(
        file = %path.display(),
        backward_jumps = inspection.backward_jumps,
        non_monotonic_pes = inspection.non_monotonic_pes,
        forward_gaps = inspection.forward_gaps,
        discontinuity_flags = inspection.discontinuity_flags,
        "检测到 TS 录像存在时间戳跳变或倒退，开始无损重基准修复以避免 B 站 21588 拒稿"
    );

    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = tempfile::Builder::new()
        .prefix(".biliup-tsfix-")
        .suffix(".ts")
        .tempfile_in(parent)
        .map_err(|e| AppError::Custom(format!("创建 TS 修复临时文件失败: {e}")))?;
    let src_path = path.to_path_buf();
    let out_file = temporary
        .as_file()
        .try_clone()
        .map_err(|e| AppError::Custom(format!("打开 TS 修复临时文件句柄失败: {e}")))?;
    let stats = tokio::task::spawn_blocking(move || stream_repair_file(&src_path, out_file))
        .await
        .map_err(|e| AppError::Custom(format!("TS 时间戳修复任务异常: {e}")))?
        .map_err(|e| AppError::Custom(format!("TS 时间戳修复失败: {e}")))?;

    let repaired_len = std::fs::metadata(temporary.path())
        .map(|m| m.len())
        .unwrap_or(0);
    if repaired_len < PACKET_SIZE as u64 || stats.emitted_pes == 0 {
        return Err(
            AppError::Custom("TS 时间戳修复后输出为空，已保留原片".into()).into(),
        );
    }

    let verify_path = temporary.path().to_path_buf();
    let verified = tokio::task::spawn_blocking(move || inspect_ts_file(&verify_path))
        .await
        .map_err(|e| AppError::Custom(format!("校验修复后 TS 失败: {e}")))?
        .map_err(|e| AppError::Custom(format!("校验修复后 TS 失败: {e}")))?;
    if verified.needs_repair() {
        return Err(AppError::Custom(format!(
            "TS 时间戳修复后校验仍未通过 ({verified:?})，已保留原片"
        ))
        .into());
    }

    if !before.still_matches(path)? {
        return Err(AppError::Custom("TS 修复期间录像文件发生变化，已保留原片".into()).into());
    }
    temporary
        .persist(path)
        .map_err(|e| AppError::Custom(format!("保存修复后的 TS 录像失败: {e}")))?;

    info!(
        file = %path.display(),
        emitted_pes = stats.emitted_pes,
        dropped_pes = stats.dropped_pes,
        rebased = stats.rebased,
        bytes = repaired_len,
        "TS 时间戳无损修复完成"
    );
    Ok(true)
}

struct FileIdentity {
    length: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

impl FileIdentity {
    fn read(path: &Path) -> AppResult<Self> {
        let metadata = std::fs::metadata(path)
            .map_err(|error| AppError::Custom(format!("读取待修复 TS 状态失败: {error}")))?;
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            length: metadata.len(),
            modified: metadata.modified().ok(),
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
        })
    }

    fn still_matches(&self, path: &Path) -> AppResult<bool> {
        let metadata = std::fs::metadata(path)
            .map_err(|error| AppError::Custom(format!("确认 TS 状态失败: {error}")))?;
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(
            metadata.len() == self.length && metadata.modified().ok() == self.modified && {
                #[cfg(unix)]
                {
                    metadata.dev() == self.device && metadata.ino() == self.inode
                }
                #[cfg(not(unix))]
                {
                    true
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pes_packet(
        pid: u16,
        stream_id: u8,
        pts: i64,
        dts: Option<i64>,
        pcr: Option<i64>,
        discontinuity: bool,
        cc: u8,
    ) -> [u8; PACKET_SIZE] {
        let mut pkt = [0xFFu8; PACKET_SIZE];
        pkt[0] = SYNC_BYTE;
        pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;

        let payload_pos = if pcr.is_some() || discontinuity {
            pkt[3] = 0x30 | (cc & 0x0F); // adaptation + payload
            pkt[4] = 7; // adaptation field length
            pkt[5] = (if discontinuity { 0x80 } else { 0 }) | (if pcr.is_some() { 0x10 } else { 0 });
            if let Some(pcr_val) = pcr {
                pkt[6..12].fill(0);
                write_pcr(&mut pkt[6..11], pcr_val);
            }
            12
        } else {
            pkt[3] = 0x10 | (cc & 0x0F); // payload only
            4
        };

        pkt[payload_pos] = 0x00;
        pkt[payload_pos + 1] = 0x00;
        pkt[payload_pos + 2] = 0x01;
        pkt[payload_pos + 3] = stream_id;
        pkt[payload_pos + 4] = 0x00;
        pkt[payload_pos + 5] = 0x00;
        pkt[payload_pos + 6] = 0x80;
        if let Some(dts_val) = dts {
            pkt[payload_pos + 7] = 0xC0;
            pkt[payload_pos + 8] = 10;
            pkt[payload_pos + 9] = 0x31;
            write_ts(&mut pkt[payload_pos + 9..payload_pos + 14], pts);
            pkt[payload_pos + 14] = 0x11;
            write_ts(&mut pkt[payload_pos + 14..payload_pos + 19], dts_val);
        } else {
            pkt[payload_pos + 7] = 0x80;
            pkt[payload_pos + 8] = 5;
            pkt[payload_pos + 9] = 0x21;
            write_ts(&mut pkt[payload_pos + 9..payload_pos + 14], pts);
        }
        pkt
    }

    fn extract_dts_list(data: &[u8]) -> Vec<(u16, i64, i64)> {
        let mut out = Vec::new();
        for pkt in data.chunks_exact(PACKET_SIZE) {
            let pid = (((pkt[1] & 0x1F) as u16) << 8) | pkt[2] as u16;
            let afc = (pkt[3] >> 4) & 0x03;
            let pos = if afc == 3 { 5 + pkt[4] as usize } else { 4 };
            if (pkt[1] & 0x40) != 0 && pos + 14 <= PACKET_SIZE && pkt[pos..pos + 3] == [0, 0, 1] {
                let flags = (pkt[pos + 7] >> 6) & 0x03;
                if flags == 2 || flags == 3 {
                    let pts = read_ts(&pkt[pos + 9..pos + 14]);
                    let dts = if flags == 3 {
                        read_ts(&pkt[pos + 14..pos + 19])
                    } else {
                        pts
                    };
                    out.push((pid, pts, dts));
                }
            }
        }
        out
    }

    #[test]
    fn repairs_backward_replay_and_forward_gap_preserving_av_sync() {
        let mut raw = Vec::new();
        let base = 62_020 * 90_000i64;
        // Normal frames 0..4s
        for i in 0..10i64 {
            let t = base + i * 36_000; // 0.4s steps
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t + 3_000, Some(t), Some(t), false, i as u8));
            raw.extend_from_slice(&make_pes_packet(257, 0xC0, t + 1_800, None, None, false, i as u8));
        }
        // Stale CDN replay jumping backwards -3.2s (overlapping already-emitted frames)
        for i in 2..8i64 {
            let t = base + i * 36_000;
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t + 3_000, Some(t), Some(t), false, 0));
            raw.extend_from_slice(&make_pes_packet(257, 0xC0, t + 1_800, None, None, false, 0));
        }
        // Huge +29.5s forward gap (like Huya GapSkipped 54 segments)
        let after_gap = base + 10 * 36_000 + 29 * 90_000 + 45_000;
        for i in 0..5i64 {
            let t = after_gap + i * 36_000;
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t + 3_000, Some(t), Some(t), i == 0, 0));
            raw.extend_from_slice(&make_pes_packet(257, 0xC0, t + 1_800, None, None, false, 0));
        }

        let mut repairer = TsTimelineRepairer::new();
        let (repaired, stats) = repairer.repair_chunk(&raw);
        assert_eq!(stats.dropped_pes, 12);
        assert_eq!(stats.rebased, 1);
        assert_eq!(stats.emitted_pes, 30);

        let timeline = extract_dts_list(&repaired);
        let mut last_per_pid: HashMap<u16, i64> = HashMap::new();
        for (pid, pts, dts) in &timeline {
            if let Some(&prev) = last_per_pid.get(pid) {
                assert!(*dts > prev, "pid {pid} non-monotonic: {prev} -> {dts}");
                assert!(
                    *dts - prev <= 90_000,
                    "pid {pid} gap too large after repair: {}",
                    *dts - prev
                );
            }
            if *pid == 256 {
                assert_eq!(*pts - *dts, 3_000, "B-frame PTS-DTS offset must be preserved");
            }
            last_per_pid.insert(*pid, *dts);
        }
        // A/V sync across the rebased gap must remain exact (1800 ticks = 20ms).
        let last_v = timeline.iter().rev().find(|(p, _, _)| *p == 256).unwrap().2;
        let last_a = timeline.iter().rev().find(|(p, _, _)| *p == 257).unwrap().2;
        assert_eq!(last_a - last_v, 1_800);
    }

    #[test]
    fn handles_33bit_wraparound_without_false_discontinuity() {
        let mut raw = Vec::new();
        let start = WRAP_33 - 90_000; // 1 second before 26.51-hour wrap
        for i in 0..8i64 {
            let t = (start + i * 36_000).rem_euclid(WRAP_33);
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t, Some(t), Some(t), false, i as u8));
        }
        let mut repairer = TsTimelineRepairer::new();
        let (repaired, stats) = repairer.repair_chunk(&raw);
        assert_eq!(stats.dropped_pes, 0);
        assert_eq!(stats.rebased, 0);
        assert_eq!(stats.emitted_pes, 8);

        let timeline = extract_dts_list(&repaired);
        assert_eq!(timeline[0].2, INITIAL_OUT_TS);
        for w in timeline.windows(2) {
            assert_eq!(w[1].2 - w[0].2, 36_000);
        }
    }

    #[tokio::test]
    async fn file_repair_is_idempotent_and_leaves_clean_files_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.ts");
        let mut raw = Vec::new();
        let base = 50_000 * 90_000i64;
        for i in 0..6i64 {
            let t = base + i * 36_000;
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t, Some(t), Some(t), false, i as u8));
        }
        // Backward jump + large forward jump
        raw.extend_from_slice(&make_pes_packet(256, 0xE0, base, Some(base), Some(base), true, 0));
        let jumped = base + 6 * 36_000 + 20 * 90_000;
        raw.extend_from_slice(&make_pes_packet(256, 0xE0, jumped, Some(jumped), Some(jumped), false, 1));
        std::fs::write(&path, &raw).unwrap();

        assert!(inspect_ts_file(&path).unwrap().needs_repair());
        assert!(repair_ts_file_if_needed(&path).await.unwrap());
        assert!(!inspect_ts_file(&path).unwrap().needs_repair());
        // Second call must be a no-op
        assert!(!repair_ts_file_if_needed(&path).await.unwrap());
    }

    #[tokio::test]
    async fn repairs_large_ts_file_with_jump_past_512kb() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large_broken.ts");
        let mut raw = Vec::with_capacity(7_000 * PACKET_SIZE);
        let base = 40_000 * 90_000i64;
        // Write 4,500 normal packets (~846 KB, well past 2 * IO_BUF_SIZE = 512 KB)
        for i in 0..4_500i64 {
            let t = base + i * 3_000;
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t, Some(t), Some(t), false, (i & 0x0F) as u8));
        }
        // Inject 10 stale replayed packets (-5s backward)
        for i in 0..10i64 {
            let t = base + (4_500 - 150 + i) * 3_000;
            raw.extend_from_slice(&make_pes_packet(256, 0xE0, t, Some(t), Some(t), false, 0));
        }
        // Inject +20s forward gap followed by 2,490 normal packets (~468 KB more; total ~1.31 MB)
        let after_gap = base + 4_500 * 3_000 + 20 * 90_000;
        for i in 0..2_490i64 {
            let t = after_gap + i * 3_000;
            raw.extend_from_slice(&make_pes_packet(
                256,
                0xE0,
                t,
                Some(t),
                Some(t),
                i == 0,
                (i & 0x0F) as u8,
            ));
        }
        assert!(raw.len() > IO_BUF_SIZE * 4);
        std::fs::write(&path, &raw).unwrap();

        let before = inspect_ts_file(&path).unwrap();
        assert_eq!(before.pes_packets, 7_000);
        assert!(before.backward_jumps > 0);
        assert!(before.non_monotonic_pes > 0);
        assert!(before.forward_gaps > 0);
        assert!(before.discontinuity_flags > 0);
        assert!(before.needs_repair());

        assert!(repair_ts_file_if_needed(&path).await.unwrap());

        let repaired_len = std::fs::metadata(&path).unwrap().len() as usize;
        assert_eq!(repaired_len, 6_990 * PACKET_SIZE);
        let after = inspect_ts_file(&path).unwrap();
        assert_eq!(after.pes_packets, 6_990);
        assert!(!after.needs_repair());
        assert!(!repair_ts_file_if_needed(&path).await.unwrap());
    }
}

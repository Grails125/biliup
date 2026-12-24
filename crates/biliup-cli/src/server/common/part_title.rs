//! Name replay parts in submission order. Upload completion times are not recording times.
use crate::server::common::processing::engine;
use crate::server::infrastructure::connection_pool::ConnectionPool;
use crate::server::workbench::segment_path;
use biliup::bilibili::Video;
use chrono::{DateTime, Local, NaiveDateTime, NaiveTime, TimeDelta};
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use tokio_util::sync::CancellationToken;

pub(crate) fn title(number: usize, start: NaiveTime, end: NaiveTime) -> String {
    format!(
        "P{number}【{}-{}】",
        start.format("%H:%M:%S"),
        end.format("%H:%M:%S")
    )
}

async fn recorded_times(
    pool: &ConnectionPool,
    session: Option<i64>,
    path: &Path,
) -> Option<(NaiveTime, NaiveTime)> {
    // Manual uploads have no session id. Match the newest complete record by
    // full path, never by position (processors can reorder or drop files).
    let result = sqlx::query_as::<_, (i64, i64, i64)>(
        "SELECT s.started_at, g.start_ms, g.end_ms FROM segments g
         JOIN stream_sessions s ON s.id = g.session_id
         WHERE g.path = ? AND (? IS NULL OR g.session_id = ?)
           AND s.started_at > 0 AND g.end_ms > g.start_ms AND g.state = 'finished'
         ORDER BY g.id DESC LIMIT 1",
    )
    .bind(segment_path(path).to_string_lossy().into_owned())
    .bind(session)
    .bind(session)
    .fetch_optional(pool)
    .await;
    let (base, start, end) = match result {
        Ok(row) => row?,
        Err(error) => {
            tracing::warn!(%error, "无法读取分P录制时间，尝试从文件名推算");
            return None;
        }
    };
    let local_time = |offset| {
        let utc = DateTime::from_timestamp_millis(base.checked_add(offset)?)?;
        Some(utc.with_timezone(&Local).time())
    };
    Some((local_time(start)?, local_time(end)?))
}

fn filename_start(path: &Path) -> Option<NaiveDateTime> {
    static STAMP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}_[0-9]{2}_[0-9]{2}").unwrap()
    });
    let stamp = STAMP.find_iter(path.file_stem()?.to_str()?).last()?;
    NaiveDateTime::parse_from_str(stamp.as_str(), "%Y-%m-%dT%H_%M_%S").ok()
}

async fn file_times(path: &Path) -> Option<(NaiveTime, NaiveTime)> {
    let start = filename_start(path)?;
    let info = engine::probe(path, &CancellationToken::new()).await.ok()?;
    let duration = TimeDelta::try_milliseconds(info.duration_ms.filter(|ms| *ms > 0)?)?;
    let end = start.checked_add_signed(duration)?;
    Some((start.time(), end.time()))
}

/// Only pass newly uploaded videos. Existing archive parts keep their titles and cids.
pub(crate) async fn apply(
    videos: &mut [Video],
    paths: &[PathBuf],
    existing_parts: usize,
    recording: Option<(&ConnectionPool, Option<i64>)>,
) {
    for (index, (video, path)) in videos.iter_mut().zip(paths).enumerate() {
        let times = match recording {
            Some((pool, session)) => recorded_times(pool, session, path).await,
            None => None,
        };
        let times = match times {
            Some(range) => Some(range),
            None => file_times(path).await,
        };
        if let Some((start, end)) = times {
            video.title = Some(title(existing_parts + index + 1, start, end));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[tokio::test]
    async fn part_titles_follow_successful_paths_and_continue_after_midnight() {
        let pool = ConnectionPool::connect("sqlite::memory:").await.unwrap();
        let base = Local
            .with_ymd_and_hms(2026, 12, 23, 23, 59, 59)
            .unwrap()
            .timestamp_millis();
        sqlx::query("CREATE TABLE stream_sessions(id INTEGER, started_at INTEGER);
                     CREATE TABLE segments(id INTEGER, session_id INTEGER, path TEXT, start_ms INTEGER, end_ms INTEGER, state TEXT);
                     INSERT INTO segments VALUES
                     (1,1,'first.ts',0,1500,'finished'), (2,1,'skipped.ts',1500,2000,'finished'),
                     (3,1,'third.ts',2000,63000,'finished'), (4,2,'first.ts',0,5000,'finished');")
            .execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO stream_sessions VALUES (1,?), (2,?)")
            .bind(base)
            .bind(base + 3600000)
            .execute(&pool)
            .await
            .unwrap();
        let mut videos = vec![Video::new("a"), Video::new("b")];
        apply(
            &mut videos,
            &["./first.ts".into(), "third.ts".into()],
            0,
            Some((&pool, Some(1))),
        )
        .await;
        assert_eq!(videos[0].title.as_deref(), Some("P1【23:59:59-00:00:00】"));
        assert_eq!(videos[1].title.as_deref(), Some("P2【00:00:01-00:01:02】"));
        apply(
            &mut videos,
            &["third.ts".into(), "first.ts".into()],
            9,
            Some((&pool, None)),
        )
        .await;
        assert_eq!(videos[0].title.as_deref(), Some("P10【00:00:01-00:01:02】"));
        assert_eq!(videos[1].title.as_deref(), Some("P11【00:59:59-01:00:04】"));
        assert_eq!(videos[0].filename, "a");
    }

    #[tokio::test]
    async fn unknown_time_preserves_the_original_title() {
        let mut video = Video::new("key");
        video.title = Some("原名".into());
        apply(
            std::slice::from_mut(&mut video),
            &["file.mp4".into()],
            0,
            None,
        )
        .await;
        assert_eq!(video.title.as_deref(), Some("原名"));
        assert!(filename_start(Path::new("楚河2026-02-30T23_59_59.ts")).is_none());
    }

    #[test]
    fn parses_biliup_recording_name() {
        let start = filename_start(Path::new("楚河2026-12-23T23_12_14_1.ts")).unwrap();
        assert_eq!(start.to_string(), "2026-12-23 23:12:14");
    }

    #[tokio::test]
    async fn unindexed_recording_uses_media_duration_across_midnight() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("楚河2026-12-23T23_59_59.ts");
        let result = crate::tools::ffmpeg_command()
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=64x64:rate=25:duration=3",
                "-c:v",
                "mpeg2video",
            ])
            .arg(&path)
            .output()
            .await;
        if let Err(e) = &result
            && e.kind() == std::io::ErrorKind::NotFound
        {
            crate::tools::note_skipped_test("ffmpeg unavailable");
            return;
        }
        let output = result.unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut videos = [Video::new("key")];
        apply(&mut videos, &[path], 1, None).await;
        assert_eq!(videos[0].title.as_deref(), Some("P2【23:59:59-00:00:02】"));
    }
}

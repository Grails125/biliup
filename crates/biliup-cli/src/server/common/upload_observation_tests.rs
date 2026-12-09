use super::*;

async fn pool() -> ConnectionPool {
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .unwrap();
    sqlx::query("CREATE TABLE upload_observation_tasks(id TEXT PRIMARY KEY,source TEXT NOT NULL,scheduler_group TEXT NOT NULL,task_order INTEGER NOT NULL,state TEXT NOT NULL,created_at INTEGER NOT NULL,updated_at INTEGER NOT NULL,snapshot TEXT NOT NULL)")
        .execute(&pool).await.unwrap();
    sqlx::query("CREATE TABLE upload_observation_files(id TEXT PRIMARY KEY,task_id TEXT NOT NULL REFERENCES upload_observation_tasks(id) ON DELETE CASCADE,file_order INTEGER NOT NULL,snapshot TEXT NOT NULL)")
        .execute(&pool).await.unwrap();
    pool
}

#[test]
fn file_transfer_time_excludes_gaps_and_overlapping_puts_count_once() {
    let start = Instant::now();
    let mut timer = TransferTime::default();
    for (second, begin) in [
        (2, true),
        (3, true),
        (4, false),
        (6, false),
        (60, true),
        (61, false),
    ] {
        timer.observe(begin, start + Duration::from_secs(second));
    }
    assert_eq!(timer.elapsed_us, 5_000_000);
}

#[tokio::test]
async fn last_measured_file_survives_restart_and_is_independent_of_task_lifetime() {
    let pool = pool().await;
    let registry = UploadObservations::new(pool.clone());
    let guard = registry.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "rate",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let task = guard.observation();
    for name in ["first", "second"] {
        let file = task.file(name, Some(400));
        file.request_activity(true);
        file.confirmed(1, 400);
        file.request_activity(false);
        file.finish(None);
    }
    task.prepare_files([("not transferred".into(), Some(20))]);
    guard.finish("succeeded", None, None);
    registry.flush().await;
    let restarted = UploadObservations::new(pool);
    // Read without hydrating the cache to exercise the historical SQL projection.
    let basis = restarted
        .detail(task.id())
        .await
        .unwrap()
        .unwrap()
        .task
        .file_rate_basis
        .unwrap();
    assert_eq!(basis.name, "second");
    assert_eq!(basis.confirmed_bytes, 400);
    for page in [
        registry.list(None, None, 1, 0, true).await,
        restarted.list(None, None, 1, 0, true).await,
        cached_queue(&lock(&registry.inner), None, None, 1, 0, true),
    ] {
        let files = page.tasks[0].files.as_ref().unwrap();
        assert_eq!(files.len(), 3);
        assert!(
            files
                .iter()
                .any(|f| f.name == "second" && f.bytes_confirmed == 400)
        );
    }
    assert!(
        restarted.list(None, None, 1, 0, false).await.tasks[0]
            .files
            .is_none()
    );
    assert!(basis.transfer_us > 0);
    assert_eq!(
        restarted.list(None, None, 10, 0, false).await.tasks[0]
            .task
            .file_rate_basis
            .as_ref()
            .unwrap()
            .name,
        "second"
    );
}

#[tokio::test]
async fn upload_line_survives_retry_failure_and_restart() {
    let pool = pool().await;
    let observations = UploadObservations::new(pool.clone());
    let guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "test",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let task = guard.observation();
    let pending = observations.detail(task.id()).await.unwrap().unwrap();
    assert!(pending.task.upload_line.is_none());
    let mut legacy = serde_json::to_value(pending).unwrap();
    legacy.as_object_mut().unwrap().remove("upload_line");
    assert!(
        serde_json::from_value::<TaskDetail>(legacy)
            .unwrap()
            .task
            .upload_line
            .is_none()
    );

    task.selected_line(Some("tx"), UploadLineMode::Manual);
    task.retry(Duration::from_secs(30), "connection error");
    observations.flush().await;
    let page = observations.list(None, None, 10, 0, false).await;
    let line = page.tasks[0].task.upload_line.as_ref().unwrap();
    assert_eq!(line.name.as_deref(), Some("tx"));
    assert_eq!(line.mode, UploadLineMode::Manual);

    guard.finish("failed", Some("connection error"), None);
    observations.flush().await;
    let restarted = UploadObservations::new(pool);
    restarted.initialize().await.unwrap();
    let line = restarted
        .detail(task.id())
        .await
        .unwrap()
        .unwrap()
        .task
        .upload_line
        .unwrap();
    assert_eq!(line.name.as_deref(), Some("tx"));
    assert_eq!(line.mode, UploadLineMode::Manual);
}

#[tokio::test]
async fn records_confirmed_ranges_partial_results_and_restart_recovery() {
    let pool = pool().await;
    let observations = UploadObservations::new(pool.clone());
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "sync",
        scheduler_group: "sync",
        title: "live",
        streamer_name: Some("room"),
        session_id: Some(7),
        template_name: Some("template"),
        fifo: true,
    });
    let task = guard.observation();
    let first = task.file("first.mp4", Some(100));
    first.confirmed_range(0, 80);
    first.confirmed_range(40, 60);
    first.finish(None);
    let second = task.file("second.mp4", Some(50));
    second.confirmed_range(0, 10);
    second.finish(Some("upload failed"));
    guard.finish("succeeded", None, Some("BV123"));
    observations.flush().await;

    let detail = observations.detail(task.id()).await.unwrap().unwrap();
    assert_eq!(detail.task.state, "partial");
    assert_eq!(detail.task.bytes_confirmed, 110);
    assert_eq!(detail.files[0].bytes_confirmed, 100);
    assert_eq!(detail.files[1].state, "failed");
    assert_eq!(detail.task.files_succeeded, 1);
    assert_eq!(detail.task.files_failed, 1);

    let restarted = UploadObservations::new(pool);
    restarted.initialize().await.unwrap();
    let recovered = restarted.detail(task.id()).await.unwrap().unwrap();
    assert_eq!(recovered.task.state, "partial");
    assert_eq!(recovered.files[0].bytes_confirmed, 100);
}

#[tokio::test]
async fn interruption_during_submission_is_unknown_and_never_retried() {
    let pool = pool().await;
    let observations = UploadObservations::new(pool.clone());
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "manual upload",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let id = guard.observation().id().to_owned();
    guard.observation().submitting().await;
    std::mem::forget(guard);
    observations.flush().await;

    let restarted = UploadObservations::new(pool);
    restarted.initialize().await.unwrap();
    let task = restarted.detail(&id).await.unwrap().unwrap();
    assert_eq!(task.task.state, "unknown");
    assert!(task.task.error.unwrap().contains("不会重复投稿"));
}

#[tokio::test]
async fn explicit_ha_skip_stays_skipped_when_upload_pipeline_returns_ok() {
    let pool = pool().await;
    let observations = UploadObservations::new(pool);
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "ha",
        scheduler_group: "automatic-pool",
        title: "standby",
        streamer_name: None,
        session_id: Some(1),
        template_name: None,
        fifo: false,
    });
    let id = guard.observation().id().to_owned();
    guard
        .observation()
        .finish("skipped", Some("已交由备机处理"), None);
    guard.finish_result(&Ok::<(), String>(()));
    assert_eq!(
        observations.detail(&id).await.unwrap().unwrap().task.state,
        "skipped"
    );

    let guard = observations.register(NewTask {
        source: "ha",
        scheduler_group: "automatic-pool",
        title: "standby drop",
        streamer_name: None,
        session_id: Some(2),
        template_name: None,
        fifo: false,
    });
    let drop_id = guard.observation().id().to_owned();
    guard
        .observation()
        .finish("skipped", Some("备机处理"), None);
    drop(guard);
    assert_eq!(
        observations
            .detail(&drop_id)
            .await
            .unwrap()
            .unwrap()
            .task
            .state,
        "skipped"
    );

    let guard = observations.register(NewTask {
        source: "ha",
        scheduler_group: "ha-pool",
        title: "fenced",
        streamer_name: None,
        session_id: Some(3),
        template_name: None,
        fifo: false,
    });
    let fenced_id = guard.observation().id().to_owned();
    guard
        .observation()
        .finish("skipped", Some("提交前已由备机接手"), None);
    guard.finish_result(&Err::<(), _>("pipeline error"));
    assert_eq!(
        observations
            .detail(&fenced_id)
            .await
            .unwrap()
            .unwrap()
            .task
            .state,
        "skipped"
    );
}

#[tokio::test]
async fn old_history_is_paginated_from_sql_without_growing_the_live_cache() {
    let pool = pool().await;
    let observations = UploadObservations::new(pool);
    observations.initialize().await.unwrap();
    let mut first = observations.register(NewTask {
        source: "clip",
        scheduler_group: "clip-publish",
        title: "retryable history",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: true,
    });
    first.pin();
    let first_id = first.observation().id().to_owned();
    first.finish_and_keep("failed", Some("try again"), None);
    for _ in 1..503 {
        let guard = observations.register(NewTask {
            source: "manual",
            scheduler_group: "manual",
            title: "history",
            streamer_name: None,
            session_id: None,
            template_name: None,
            fifo: false,
        });
        guard.finish("succeeded", None, None);
    }
    observations.flush().await;
    assert_eq!(
        lock(&observations.inner).tasks.len(),
        CACHED_TERMINAL_TASKS + 1
    );
    let old = observations.detail(&first_id).await.unwrap().unwrap();
    assert_eq!(old.task.state, "failed");
    let page = observations.list(None, None, 10, 500, false).await;
    assert_eq!(page.total, 503);
    assert_eq!(page.tasks.len(), 3);
    first.reopen();
    first.observation().requeue();
    observations.flush().await;
    assert_eq!(
        observations
            .detail(&first_id)
            .await
            .unwrap()
            .unwrap()
            .task
            .state,
        "queued"
    );
}

#[test]
fn scrub_hides_upos_credentials_and_url_userinfo() {
    for message in [
        r#"{"auth":"secret-value","message":"failed"}"#,
        r#"ResponseData { token_info: { access_token: "secret-value" } }"#,
        "upload failed at https://user:password@example.test/video.mp4",
    ] {
        let scrubbed = scrub(message);
        assert!(!scrubbed.contains("secret-value"));
        assert!(!scrubbed.contains("password@example"));
        assert!(scrubbed.contains("已隐藏"));
    }
}

#[tokio::test]
async fn queue_overview_counts_global_states_and_phases_across_filtered_pages() {
    let observations = UploadObservations::new(pool().await);
    let mut guards = Vec::new();
    for phase in [
        "queued",
        "waiting_slot",
        "waiting_segment",
        "retrying",
        "preparing_file",
        "submitting",
        "uploading",
        "failed",
        "succeeded",
    ] {
        let guard = observations.register(NewTask {
            source: "automatic",
            scheduler_group: "automatic-pool",
            title: phase,
            streamer_name: None,
            session_id: None,
            template_name: None,
            fifo: true,
        });
        let task = guard.observation();
        match phase {
            "queued" => (),
            "retrying" => task.retry(Duration::from_secs(20), "test"),
            "submitting" => task.submitting().await,
            "failed" | "succeeded" => task.finish(phase, None, None),
            other => task.phase(other),
        }
        guards.push(guard);
    }
    observations.flush().await;
    let page = observations.list(None, Some("queued"), 1, 0, true).await;
    assert_eq!(page.tasks.len(), 1);
    assert_eq!(page.tasks[0].task.queue_position, Some(1));
    let cache = cached_queue(&lock(&observations.inner), None, Some("queued"), 1, 0, true);
    for stats in [page.summary, cache.summary] {
        assert_eq!(
            (
                stats.uploading,
                stats.working,
                stats.queued,
                stats.waiting,
                stats.attention
            ),
            (1, 2, 1, 3, 1)
        );
    }
}

#[tokio::test]
async fn cancel_sets_token_invokes_hook_persists_and_blocks_late_failure_overwrite() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let observations = UploadObservations::new(pool().await);
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "cancellable",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let id = guard.observation().id().to_owned();
    let token = guard.cancellation_token();
    let hook_called = Arc::new(AtomicBool::new(false));
    let hook_flag = hook_called.clone();
    guard.set_on_cancel(move || {
        hook_flag.store(true, Ordering::SeqCst);
    });
    guard.observation().phase("uploading");

    let cancelled = observations.cancel(&id).await.unwrap();
    assert_eq!(cancelled.task.state, "cancelled");
    assert_eq!(cancelled.task.phase, "finished");
    assert!(token.is_cancelled());
    assert!(hook_called.load(Ordering::SeqCst));

    // Late background failure updates must not overwrite manual cancellation.
    guard.observation().phase("submitting");
    guard.finish("failed", Some("late error"), None);
    observations.flush().await;

    let cached = observations.detail_cached(&id).unwrap();
    assert_eq!(cached.task.state, "cancelled");
    let db_row: String =
        sqlx::query_scalar("SELECT state FROM upload_observation_tasks WHERE id=?")
            .bind(&id)
            .fetch_one(&observations.pool)
            .await
            .unwrap();
    assert_eq!(db_row, "cancelled");
}

#[tokio::test]
async fn cancel_rejects_succeeded_task_and_missing_id() {
    let observations = UploadObservations::new(pool().await);
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "done",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let id = guard.observation().id().to_owned();
    guard.finish("succeeded", None, Some("BV1xx"));
    observations.flush().await;

    assert!(matches!(
        observations.cancel(&id).await,
        Err(QueueActionError::Conflict(_))
    ));
    assert!(matches!(
        observations.cancel("non-existent-id").await,
        Err(QueueActionError::NotFound)
    ));
}

#[tokio::test]
async fn delete_rejects_active_task_and_removes_cancelled_from_cache_and_db() {
    let observations = UploadObservations::new(pool().await);
    observations.initialize().await.unwrap();
    let guard = observations.register(NewTask {
        source: "automatic",
        scheduler_group: "automatic-pool",
        title: "active",
        streamer_name: Some("主播"),
        session_id: None,
        template_name: None,
        fifo: true,
    });
    let id = guard.observation().id().to_owned();
    let file = guard.observation().file("seg1.ts", Some(1024));
    file.confirmed(1, 512);

    assert!(matches!(
        observations.delete(&id).await,
        Err(QueueActionError::Conflict(_))
    ));

    observations.cancel(&id).await.unwrap();
    observations.delete(&id).await.unwrap();
    observations.flush().await;

    assert!(observations.detail_cached(&id).is_none());
    assert!(observations.detail(&id).await.unwrap().is_none());
    let file_count: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM upload_observation_files WHERE task_id=?")
            .bind(&id)
            .fetch_one(&observations.pool)
            .await
            .unwrap();
    assert_eq!(file_count, 0);
}

#[tokio::test]
async fn clear_terminal_respects_scope_and_keeps_active_tasks() {
    let observations = UploadObservations::new(pool().await);
    observations.initialize().await.unwrap();

    let active_guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "active",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let ok_guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "ok",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let fail_guard = observations.register(NewTask {
        source: "manual",
        scheduler_group: "manual",
        title: "fail",
        streamer_name: None,
        session_id: None,
        template_name: None,
        fifo: false,
    });
    let active_id = active_guard.observation().id().to_owned();
    let ok_id = ok_guard.observation().id().to_owned();
    let fail_id = fail_guard.observation().id().to_owned();

    active_guard.observation().phase("uploading");
    ok_guard.finish("succeeded", None, Some("BV1ok"));
    fail_guard.finish("failed", Some("err"), None);
    observations.flush().await;

    let deleted_failed = observations.clear_terminal("failed", None, None).await.unwrap();
    assert_eq!(deleted_failed, 1);
    assert!(observations.detail(&fail_id).await.unwrap().is_none());
    assert!(observations.detail(&ok_id).await.unwrap().is_some());
    assert!(observations.detail(&active_id).await.unwrap().is_some());

    let deleted_finished = observations
        .clear_terminal("finished", None, None)
        .await
        .unwrap();
    assert_eq!(deleted_finished, 1);
    assert!(observations.detail(&ok_id).await.unwrap().is_none());
    assert!(observations.detail(&active_id).await.unwrap().is_some());
}

-- Exact schema of the pre-B2 development database, extracted from the
-- verified backup taken 2026-11-12 (data/backups/*-pre-b2-stage2). Used to
-- test migrating a real legacy database. Do not edit.
CREATE TABLE artifact_records (
	artifact_id VARCHAR(36) NOT NULL, 
	video_id VARCHAR(64) NOT NULL, 
	artifact_type VARCHAR(64) NOT NULL, 
	file_path TEXT NOT NULL, 
	file_size_bytes BIGINT, 
	sha256_hash VARCHAR(64), 
	mime_type VARCHAR(128), 
	storage_class VARCHAR(32) NOT NULL, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (artifact_id), 
	FOREIGN KEY(video_id) REFERENCES media_jobs (video_id)
);
CREATE TABLE cache_entries (
	fingerprint VARCHAR(64) NOT NULL, 
	video_id VARCHAR(64) NOT NULL, 
	fingerprint_type VARCHAR(32) NOT NULL, 
	created_at DATETIME NOT NULL, 
	accessed_at DATETIME NOT NULL, 
	access_count INTEGER NOT NULL, 
	PRIMARY KEY (fingerprint), 
	FOREIGN KEY(video_id) REFERENCES media_jobs (video_id)
);
CREATE TABLE clip_candidate_records (
	clip_id VARCHAR(64) NOT NULL, 
	video_id VARCHAR(64) NOT NULL, 
	job_id VARCHAR(64), 
	rank INTEGER NOT NULL, 
	start_time FLOAT NOT NULL, 
	end_time FLOAT NOT NULL, 
	engagement_score FLOAT NOT NULL, 
	transcript_excerpt TEXT, 
	duration_seconds FLOAT NOT NULL, 
	reasons TEXT, 
	ranking_metadata TEXT, 
	segment_indices TEXT, 
	caption_text TEXT, 
	caption_style VARCHAR(64), 
	profile VARCHAR(64), 
	edits_json TEXT, 
	output_path TEXT, 
	render_status VARCHAR(32) NOT NULL, 
	render_error TEXT, 
	rendered_at DATETIME, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (clip_id), 
	FOREIGN KEY(video_id) REFERENCES media_jobs (video_id)
);
CREATE TABLE export_records (
	export_id VARCHAR(36) NOT NULL, 
	video_id VARCHAR(64) NOT NULL, 
	clip_id VARCHAR(64), 
	export_type VARCHAR(32) NOT NULL, 
	file_path TEXT NOT NULL, 
	file_size_bytes BIGINT, 
	duration_seconds FLOAT, 
	created_at DATETIME NOT NULL, 
	PRIMARY KEY (export_id), 
	FOREIGN KEY(video_id) REFERENCES media_jobs (video_id)
);
CREATE TABLE graph_layer_records (
	id VARCHAR(36) NOT NULL, 
	video_id VARCHAR(64) NOT NULL, 
	layer_name VARCHAR(64) NOT NULL, 
	data TEXT NOT NULL, 
	schema_version INTEGER NOT NULL, 
	producer VARCHAR(128), 
	consumer VARCHAR(128), 
	population_stage VARCHAR(64), 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_video_layer UNIQUE (video_id, layer_name), 
	FOREIGN KEY(video_id) REFERENCES media_jobs (video_id)
);
CREATE TABLE media_jobs (
	video_id VARCHAR(64) NOT NULL, 
	source_url TEXT, 
	source_type VARCHAR(32) NOT NULL, 
	content_hash VARCHAR(64), 
	title VARCHAR(512), 
	thumbnail_path TEXT, 
	config_json TEXT, 
	stages_json TEXT, 
	progress FLOAT NOT NULL, 
	current_stage VARCHAR(64), 
	status VARCHAR(32) NOT NULL, 
	error_message TEXT, 
	was_normalized BOOLEAN NOT NULL, 
	duration_seconds FLOAT, 
	pipeline_duration_ms FLOAT, 
	file_size_bytes BIGINT, 
	created_at DATETIME NOT NULL, 
	updated_at DATETIME NOT NULL, "archived" BOOLEAN DEFAULT 0, 
	PRIMARY KEY (video_id)
);
CREATE INDEX ix_artifact_records_artifact_type ON artifact_records (artifact_type);
CREATE INDEX ix_artifact_records_sha256_hash ON artifact_records (sha256_hash);
CREATE INDEX ix_artifact_records_video_id ON artifact_records (video_id);
CREATE INDEX ix_cache_entries_fingerprint ON cache_entries (fingerprint);
CREATE INDEX ix_cache_entries_fingerprint_type ON cache_entries (fingerprint_type);
CREATE INDEX ix_cache_entries_video_id ON cache_entries (video_id);
CREATE INDEX ix_clip_candidate_records_clip_id ON clip_candidate_records (clip_id);
CREATE INDEX ix_clip_candidate_records_created_at ON clip_candidate_records (created_at);
CREATE INDEX ix_clip_candidate_records_job_id ON clip_candidate_records (job_id);
CREATE INDEX ix_clip_candidate_records_render_status ON clip_candidate_records (render_status);
CREATE INDEX ix_clip_candidate_records_video_id ON clip_candidate_records (video_id);
CREATE INDEX ix_export_records_clip_id ON export_records (clip_id);
CREATE INDEX ix_export_records_video_id ON export_records (video_id);
CREATE INDEX ix_graph_layer_records_layer_name ON graph_layer_records (layer_name);
CREATE INDEX ix_graph_layer_records_video_id ON graph_layer_records (video_id);
CREATE INDEX ix_media_jobs_content_hash ON media_jobs (content_hash);
CREATE INDEX ix_media_jobs_created_at ON media_jobs (created_at);
CREATE INDEX ix_media_jobs_source_type ON media_jobs (source_type);
CREATE INDEX ix_media_jobs_status ON media_jobs (status);
CREATE INDEX ix_media_jobs_video_id ON media_jobs (video_id);

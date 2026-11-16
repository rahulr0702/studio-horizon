-- Exact schema of the pre-B2 PostgreSQL database (compose volume
-- studio-horizon_postgres_data), from the verified pg_dump taken 2026-11-12.
-- Used to test migrating a real legacy PostgreSQL database. Do not edit.
SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;
SET default_tablespace = '';
SET default_table_access_method = heap;
CREATE TABLE public.artifact_records (
    artifact_id character varying(36) NOT NULL,
    video_id character varying(64) NOT NULL,
    artifact_type character varying(64) NOT NULL,
    file_path text NOT NULL,
    file_size_bytes bigint,
    sha256_hash character varying(64),
    mime_type character varying(128),
    storage_class character varying(32) NOT NULL,
    created_at timestamp without time zone NOT NULL
);
CREATE TABLE public.cache_entries (
    fingerprint character varying(64) NOT NULL,
    video_id character varying(64) NOT NULL,
    fingerprint_type character varying(32) NOT NULL,
    created_at timestamp without time zone NOT NULL,
    accessed_at timestamp without time zone NOT NULL,
    access_count integer NOT NULL
);
CREATE TABLE public.clip_candidate_records (
    clip_id character varying(64) NOT NULL,
    video_id character varying(64) NOT NULL,
    job_id character varying(64),
    rank integer NOT NULL,
    start_time double precision NOT NULL,
    end_time double precision NOT NULL,
    engagement_score double precision NOT NULL,
    transcript_excerpt text,
    duration_seconds double precision NOT NULL,
    reasons text,
    ranking_metadata text,
    segment_indices text,
    created_at timestamp without time zone NOT NULL,
    transcript_words text
);
CREATE TABLE public.export_records (
    export_id character varying(36) NOT NULL,
    video_id character varying(64) NOT NULL,
    clip_id character varying(64),
    export_type character varying(32) NOT NULL,
    file_path text NOT NULL,
    file_size_bytes bigint,
    duration_seconds double precision,
    created_at timestamp without time zone NOT NULL
);
CREATE TABLE public.graph_layer_records (
    id character varying(36) NOT NULL,
    video_id character varying(64) NOT NULL,
    layer_name character varying(64) NOT NULL,
    data text NOT NULL,
    schema_version integer NOT NULL,
    producer character varying(128),
    consumer character varying(128),
    population_stage character varying(64),
    created_at timestamp without time zone NOT NULL,
    updated_at timestamp without time zone NOT NULL
);
CREATE TABLE public.media_jobs (
    video_id character varying(64) NOT NULL,
    source_url text,
    source_type character varying(32) NOT NULL,
    content_hash character varying(64),
    status character varying(32) NOT NULL,
    error_message text,
    was_normalized boolean NOT NULL,
    duration_seconds double precision,
    pipeline_duration_ms double precision,
    file_size_bytes bigint,
    created_at timestamp without time zone NOT NULL,
    updated_at timestamp without time zone NOT NULL
);
ALTER TABLE ONLY public.artifact_records
    ADD CONSTRAINT artifact_records_pkey PRIMARY KEY (artifact_id);
ALTER TABLE ONLY public.cache_entries
    ADD CONSTRAINT cache_entries_pkey PRIMARY KEY (fingerprint);
ALTER TABLE ONLY public.clip_candidate_records
    ADD CONSTRAINT clip_candidate_records_pkey PRIMARY KEY (clip_id);
ALTER TABLE ONLY public.export_records
    ADD CONSTRAINT export_records_pkey PRIMARY KEY (export_id);
ALTER TABLE ONLY public.graph_layer_records
    ADD CONSTRAINT graph_layer_records_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.media_jobs
    ADD CONSTRAINT media_jobs_pkey PRIMARY KEY (video_id);
ALTER TABLE ONLY public.graph_layer_records
    ADD CONSTRAINT uq_video_layer UNIQUE (video_id, layer_name);
CREATE INDEX ix_artifact_records_artifact_type ON public.artifact_records USING btree (artifact_type);
CREATE INDEX ix_artifact_records_sha256_hash ON public.artifact_records USING btree (sha256_hash);
CREATE INDEX ix_artifact_records_video_id ON public.artifact_records USING btree (video_id);
CREATE INDEX ix_cache_entries_fingerprint ON public.cache_entries USING btree (fingerprint);
CREATE INDEX ix_cache_entries_fingerprint_type ON public.cache_entries USING btree (fingerprint_type);
CREATE INDEX ix_cache_entries_video_id ON public.cache_entries USING btree (video_id);
CREATE INDEX ix_clip_candidate_records_clip_id ON public.clip_candidate_records USING btree (clip_id);
CREATE INDEX ix_clip_candidate_records_created_at ON public.clip_candidate_records USING btree (created_at);
CREATE INDEX ix_clip_candidate_records_job_id ON public.clip_candidate_records USING btree (job_id);
CREATE INDEX ix_clip_candidate_records_video_id ON public.clip_candidate_records USING btree (video_id);
CREATE INDEX ix_export_records_clip_id ON public.export_records USING btree (clip_id);
CREATE INDEX ix_export_records_video_id ON public.export_records USING btree (video_id);
CREATE INDEX ix_graph_layer_records_layer_name ON public.graph_layer_records USING btree (layer_name);
CREATE INDEX ix_graph_layer_records_video_id ON public.graph_layer_records USING btree (video_id);
CREATE INDEX ix_media_jobs_content_hash ON public.media_jobs USING btree (content_hash);
CREATE INDEX ix_media_jobs_created_at ON public.media_jobs USING btree (created_at);
CREATE INDEX ix_media_jobs_source_type ON public.media_jobs USING btree (source_type);
CREATE INDEX ix_media_jobs_status ON public.media_jobs USING btree (status);
CREATE INDEX ix_media_jobs_video_id ON public.media_jobs USING btree (video_id);
ALTER TABLE ONLY public.artifact_records
    ADD CONSTRAINT artifact_records_video_id_fkey FOREIGN KEY (video_id) REFERENCES public.media_jobs(video_id);
ALTER TABLE ONLY public.cache_entries
    ADD CONSTRAINT cache_entries_video_id_fkey FOREIGN KEY (video_id) REFERENCES public.media_jobs(video_id);
ALTER TABLE ONLY public.clip_candidate_records
    ADD CONSTRAINT clip_candidate_records_video_id_fkey FOREIGN KEY (video_id) REFERENCES public.media_jobs(video_id);
ALTER TABLE ONLY public.export_records
    ADD CONSTRAINT export_records_video_id_fkey FOREIGN KEY (video_id) REFERENCES public.media_jobs(video_id);
ALTER TABLE ONLY public.graph_layer_records
    ADD CONSTRAINT graph_layer_records_video_id_fkey FOREIGN KEY (video_id) REFERENCES public.media_jobs(video_id);

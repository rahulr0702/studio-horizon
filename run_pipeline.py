from services.video_acquisition.entrypoint import acquire_from_youtube
from services.transcription_engine.entrypoint import transcribe

YOUTUBE_URL = "https://youtu.be/4iu9_wV2rvI?si=YZc-vKmTLomVm7NA"

print("\nStarting Studio Horizon Pipeline...\n")

# STEP 1 — Acquire media
media = acquire_from_youtube(YOUTUBE_URL)

print(f"\nMedia Status: {media.status}")

if media.status == "ready":

    print("\nStarting transcription...\n")

    # STEP 2 — Transcribe
    result = transcribe(media)

    if result.success:

        transcript = result.result

        print("\nTranscription completed.\n")

        for segment in transcript.segments[:5]:
            print(f"[{segment.start:.2f} - {segment.end:.2f}]")
            print(segment.text)
            print()

    else:
        print("\nTranscription failed.")
        print(result.error)

else:
    print("\nMedia acquisition failed.")
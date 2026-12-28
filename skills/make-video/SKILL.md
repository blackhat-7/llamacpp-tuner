---
name: make-video
description: Make, edit, extend, upscale or join local clips with lct video, MiniMax H3 and ComfyUI. Use for dialogue, sound, reference photos and video edits.
---

# Make a local video

Use `lct` after installation or `uv run lct` in a checkout. Check `ffmpeg` and `ffprobe`. Use permitted media. Check model terms and destination rules before public or commercial use. Never publish as part of rendering.

For trims, crops, speed, overlays or audio changes, use [ffmpeg](references/ffmpeg.md#edits). For hard cuts, `lct video join a.mp4 b.mp4 --out final.mp4` writes directly at the first clip's size and 24 fps. Both paths skip ComfyUI. Go to verification.

## Before rendering

1. Run `lct video status` and `lct ps --json`. Note existing servers. For missing files, profile conflicts or crashes, see [ComfyUI setup and troubleshooting](references/setup.md). Check disk and get approval before the initial ~80 GB download.
2. Check the actual GPU. Status can omit memory or show another card. The RX 7900 XTX needed about 18 GiB free. Run one job at a time. Keep power limits unchanged. Never stop another workload without authorization.
3. Start with `--quality draft` if unspecified. See [quality, aspect and longer scenes](references/quality.md) to estimate runtime before long jobs.

## Render

H3 generates picture and sound together at 24 fps.

```bash
lct video make --prompt-file p.txt --seconds 5 --quality draft --seed 7 --out clip.mp4
lct video edit source.mp4 --prompt-file edit.txt --photo face.jpg --quality draft --out edited.mp4
lct video extend source.mp4 --prompt-file more.txt --seconds 6 --quality draft --out longer.mp4
lct video upscale source.mp4 --short-side 1080 --out large.mp4
```

- `make` creates 4–15 second clips. Trim for shorter clips. `extend` adds 4–14 seconds. `edit` uses the first 15 seconds.
- Write [shots and sound](references/shots.md) in [full-reference format](references/full-reference.md) for edits or any `--photo` or `--audio`. Otherwise use [base format](references/base.md) for text, frame anchors or extensions. Each format links to examples by task.
- `upscale` needs no prompt. It accepts 256–2160 pixels on the short side.

ComfyUI starts automatically. Allow extra startup time and wait for `Saved:`. Renders stay in the library. `--out` saves a copy.

## Verification

[Check every result](references/ffmpeg.md#verify) before reporting its path. Check for active work before retrying. Stop after three failed attempts per shot and report the best result. Run `lct down video` only if this task started it and nobody else needs it.

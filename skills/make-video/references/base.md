# Base prompt for text, frames and continuation

Use these three fields in order. For MiniMax's offline guide, run `lct video guide`.

Choose a worked example for [dialogue](prompt-examples.md#dialogue), [cuts](prompt-examples.md#cuts), a [first frame](prompt-examples.md#first-frame) or [continuation](prompt-examples.md#continuation).

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames … [Shot 2] At 00:04.500, the camera cuts to …

overall_soundscape: A fan hums above the counter.

non_diegetic_music: N/A
```

For `extend`, start where the source ends. Describe only what happens next.

## Frame anchors for make

Prepend the matching line and a blank line. Replace `S.SS` with the clip length, such as `5.00`. Describe the image and how the action moves from or toward it.

### `--first-frame start.png`

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

### `--last-frame end.png`

```text
How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the S.SS-second mark of the target video.
```

### Both flags

Prefer one continuous shot.

```text
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the S.SS-second mark of the target video.
```

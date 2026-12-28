---
name: make-video
description: Generate, edit, extend, upscale or join local videos with MiniMax H3 on ComfyUI via lct video. Use for local clips with sound, dialogue, reference photos or video inputs.
---

# Make a local video

Use `lct` from an installed tool or `uv run lct` from a checkout. H3 generates video and audio together at 24 fps. For a trim or crop, use ffmpeg directly (section 7).

## 1. Check readiness

- Run `lct video status` and `lct ps --json`. Check ComfyUI, the `video` profile and the model files. Verify ffmpeg and ffprobe separately. Note whether a server is already running. Video starts ComfyUI automatically. The terminal UI omits video profiles.
- Keep the `video` name for ComfyUI with its managed data directory. If another profile or stack uses that name, preserve it. Choose a separate `LCT_PROFILES` file and an independent `LCT_HOME` for a separate deployment.
- Check memory on the actual GPU. The RX 7900 XTX tests needed about 18 GiB free on a single card. Status may omit memory or show a different device on mixed systems. Run one job at a time. Leave power limits unchanged. Do not stop another workload without authorization.
- If files or the profile are missing, `lct setup --backend comfyui` installs the environment and models. Check disk space and approval for about 80 GB of first-time downloads. Use a compatible PyTorch index for the device. The tested AMD setup used `--torch-index https://download.pytorch.org/whl/rocm7.2`. Check the result with `lct video status` again.
- Use permitted reference media. Check the model's terms and the destination's rules before commercial or public use. Never publish as part of rendering.
- Estimate runtime before long jobs. After the last clip, use `lct down video` only if this task started the server and no one else needs it.

## 2. Turn the request into a plan

Use `--quality` to set the render size. Timings below come from one RX 7900 XTX.

| Quality | Size (16:9) | Use for | Time per 5 s on RX 7900 XTX |
|---|---|---|---|
| `draft` | 832x480 | "quick", "test", "rough", trying ideas, picking a seed | about 2.5-4 min (measured: text 2m46s cold, photo 2m16s, extend 3m41s) |
| `standard` | 1344x768 | normal requests, social posts | about 20+ min (about 2m45s per step, 8 steps) |
| `high` | 1344x768, upscaled to 1080p | "HD", "1080p", "best", "final", YouTube | standard + about 16 min of upscaling per 5 s |

If quality is unspecified, start with a draft. A five-second draft edit took about 7.5 minutes in the same tests. Tripling clip length can more than triple render time. Keep the prompt and seed for a final pass, then check the result again.

Use `--aspect` with `16:9` (landscape, default), `9:16` (portrait), `1:1`, `4:3` or `3:4`.

### Length

- For 4–15 seconds, use one clip with `--seconds`. A clip can contain cuts.
- For longer scenes, make the first clip and use `lct video extend` to continue it. For separate scenes, make each clip with the same references and combine them with `lct video join`. For high quality, render at standard, join and upscale once.
- For under 4 seconds, render 4 seconds and trim with ffmpeg.

### Choose the mode

| The user has… | Command | Prompt format |
|---|---|---|
| only a description | `make` | base |
| an image to start from / end on | `make --first-frame` / `--last-frame` | base, with its first line |
| photos of who or what must appear | `make --photo …` | full-reference |
| an audio reference | add `--audio …` | full-reference |
| a video to change (dialogue, person, outfit, style, setting) | `edit SOURCE` | full-reference, `[video editing]` |
| a video to continue | `extend SOURCE` | base (full-reference with photos or audio) |
| a video to sharpen or enlarge | `upscale SOURCE` | none |
| clips to put together | `join A B … --out X` | none |
| a trim, speed change, crop, overlay or music swap | ffmpeg | section 7 |

## 3. Write the prompt

Write the structured prompt to a file and pass `--prompt-file`. Run `lct video guide` for the base format and `lct video guide --ref` for the full-reference format. See [worked examples](references/prompt-examples.md).

### Base format (text, first/last frame, extend)

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames … (S1) says: <d>[English] Exact words.</d> … [Shot 2] At 00:04.500, the camera cuts to …

overall_soundscape: 1-4 sentences of ambience, action sounds and breathing; no dialogue.

non_diegetic_music: 1-3 sentences on instruments, tempo and dynamics, or N/A.
```

- Open `[Shot 1]` with the style and the first composition: `Live-action, cinematic`,
  `2D-animated`, `3D CG`, `claymation`, `vintage film`, `handheld phone footage`.
- `[Shot 1]` has no time. Later shots start `[Shot N] At MM:SS.mmm, the camera cuts to …`
  with times inside the length. A cut must add something new; otherwise move the camera.
- Camera: motion + optional amplitude + speed, as plain English: `The camera pushes in
  with small amplitude at slow speed toward …`. Motions: zoom in/out, push in/pull out, pan,
  truck, tilt, pedestal, arc shot, tracking shot, static shot, shake slightly/strongly,
  POV, roll.
- Every speaker gets an ID on first appearance, with who they are and how they sound:
  `a cheerful middle-aged shopkeeper with a fast, nasal voice (S1) says: <d>[English] …</d>`.
  Keep the ID in later shots; together: `(S1,S2)`. Only the spoken words go inside
  `<d>[Language] …</d>`, word for word. Voiceover:
  `(S1) says in an off-screen voiceover: <d>…</d> while his lips remain completely closed.`
- Speech pace is about 2.5 English words per second. Leave about 0.5 s free at the end.
  Too many words for the length gives rushed or cut-off speech.
- On-screen text goes in double quotes: `a sign reading "RAM SALE"`. Keep text short; H3
  spells short English text well.
- First frame (`--first-frame`): put this line first, then a blank line:
  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
  Then describe what is in the image and how it moves on from there.
- Last frame only (`--last-frame`):
  `How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the S.SS-second mark of the target video.`
  (S.SS = the clip length, such as 5.00). Both frames: `How the reference pictures
  align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark
  of the target video; Picture 2 (from Shot 1) aligns with the S.SS-second mark of the
  target video.`, and prefer one continuous shot.
- Be concrete: what is seen and heard, frame by frame. Avoid "beautiful", "epic",
  "cinematic masterpiece". Say what must not appear only when it matters ("no
  subtitles, no watermark").
- For `extend`, describe only what happens next. The first second of the new part repeats
  the end of the source, so start with the source's last state and move on.

### Full-reference format (--photo, --audio, edit)

`lct` prints the labels before it runs: photos are `<Picture 1>…` in the order given.
For `edit`, the source video is `<Video 1>`, and its sound, if it has any, is
`<Audio 1>`. `--audio` files come after it. Six sections, in this order:

```text
subject_definitions:
<Subject 1> is the man in <Picture 1>, with … (what must stay: face, hair, glasses, clothes).
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).

summary:
[reference generation + audio reference] The target video shows <Subject 1> …

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face, hair and glasses are kept; the clothes change to a shopkeeper's apron.
<Audio 1>: reference - the speaker follows <Audio 1>'s timbre without copying the signal.

detailed_description:
The target video is … (style in one or two sentences).
[Shot 1] … <Subject 1> (S1), standing behind the counter, says: <d>[English] …</d> …
[Shot 2] At 00:05.000, the shot cuts to …

overall_soundscape:
…

non_diegetic_music:
N/A
```

- `<Subject N>` is something reused on screen: a person, pet, product, place or style. Define each
  one from its sources, such as `<Subject 2> is the shop in <Picture 2>`. Use every label the
  same way in all six sections.
- `summary` starts with the task types joined by ` + `: `reference generation`,
  `keyframe completion`, `video editing` (an edit of `<Video 1>`; then begin with
  `The target video is an edited version of <Video 1>.`), `video continuation`,
  `audio reuse` (the same sound is kept, for example an edit that keeps its soundtrack),
  `audio reference` (only voice, timbre or style is followed).
- `retention_analysis`: one line per label. Use `fully_preserved`, `partially_preserved`,
  `attribute_transfer` or `weak_reference` for things on screen, and `fully_copy`,
  `partially_copy`, `reference` or `weak_reference` for audio.
- `detailed_description`: 350-500 words for new clips, shot by shot, using the base
  format's rules for shots, camera, speakers and `<d>`. A speaking subject is
  `<Subject N> (S1)`.
- Photos: 1-3 clear, well-lit photos of the face from the front and the side work best.
  Add a full-body photo if the outfit matters. More photos keep the face closer; up to 9.

## 4. Commands

Pick the relevant command and replace the input paths and output names.

```bash
lct video make --prompt-file p.txt --seconds 8 --quality standard --aspect 9:16 --seed 7 --out result.mp4
lct video edit source.mp4 --prompt-file edit.txt --photo face.jpg --out edited.mp4
lct video extend source.mp4 --prompt-file more.txt --seconds 6 --out longer.mp4
lct video upscale source.mp4 --short-side 1080 --out large.mp4
lct video join a.mp4 b.mp4 c.mp4 --out final.mp4
```

- Use `--photo` and `--audio` once per reference file on make, edit or extend. For make, use `--first-frame` and `--last-frame` to anchor the motion. Upscale accepts short sides of 256–2160 pixels.
- Allow extra startup time for the first render. Watch progress until `Saved: PATH (WxH, S s)`. With `--out`, rendered clips also stay in the library. A join writes directly to `--out`.
- Use a long timeout and check for active work before retrying. Stop after three unsuccessful attempts per shot and report the best result.
- `--seed` helps reproduce a take with the same inputs and setup. Change it for another take.
- `edit` uses the first 15 s of the source. `extend` adds 4–14 s per call.

## 5. Check every result yourself

Never report success on a file you have not checked:

```bash
ffprobe -v error -show_entries format=duration:stream=codec_type,width,height -of compact clip.mp4
ffmpeg -v error -i clip.mp4 -vf "fps=4/$(ffprobe -v error -show_entries format=duration -of csv=p=0 clip.mp4),scale=640:-1,tile=2x2" -frames:v 1 -y sheet.jpg   # 4 frames in one image
ffmpeg -v error -ss 2.5 -i clip.mp4 -frames:v 1 -y frame.jpg   # one full-size frame, to check a face or text
ffmpeg -i clip.mp4 -af volumedetect -f null - 2>&1 | grep mean_volume   # about -60 dB or lower means silence
```

Look at the frames. Is it the right person or product (compare with the photos)? Did the
described action happen? Are faces and hands clean, is text spelled right, is the
framing right? If something is wrong, make the prompt more concrete about it, try another
seed, or add better photos. Don't just retry the same prompt.

## 6. Example plan for a 20-second comedy about a shopkeeper selling RAM

1. Use two clear photos of the shopkeeper supplied by the user.
2. Plan the shots: shot A (10 s) behind a cluttered counter, pitching RAM sticks to a customer,
   with dialogue. Shot B (10 s) continues the scene: the customer asks the price, a deadpan
   reply, a reaction.
3. Write shot A in full-reference format (`<Subject 1>` from the photos, speaker S1, punchy
   dialogue of about 20 words). Run `lct video make --prompt-file a.txt --photo …
   --seconds 10 --quality draft` and check it.
4. Run the same prompt at `--quality standard --out shotA.mp4` and keep the seed if the draft looked right.
   Write shot B in full-reference format, describing only what happens next, and run
   `lct video extend shotA.mp4 --prompt-file b.txt --seconds 10 --quality standard --photo …`.
5. Check the joined result, release the server if appropriate and report the path.

## 7. Edits without AI (ffmpeg)

```bash
ffmpeg -i in.mp4 -ss 2 -to 7 -c:v libx264 -c:a aac out.mp4                    # trim to 2-7 s
ffmpeg -i in.mp4 -vf "crop=ih*9/16:ih,scale=1080:1920" -c:a copy out.mp4        # 16:9 to 9:16
ffmpeg -i in.mp4 -filter_complex "[0:v]setpts=PTS/1.5[v];[0:a]atempo=1.5[a]" -map "[v]" -map "[a]" out.mp4  # 1.5x speed
ffmpeg -i in.mp4 -i music.mp3 -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.3[a]" -map 0:v -map "[a]" -c:v copy out.mp4  # add quiet music
ffmpeg -i in.mp4 -vf "subtitles=subs.srt" -c:a copy out.mp4                     # burn in subtitles
ffmpeg -i in.mp4 -an -c:v copy out.mp4                                          # remove sound
```

## 8. When something fails

| Message | Do |
|---|---|
| `The GPU has … GiB free … In use by: X` | Check the actual GPU and other workloads. Wait if another job needs it. |
| `Missing model files` / `No 'video' profile` | Run the setup in section 1 (ask first) |
| `… out of memory` | Check free memory. Try a shorter draft if the brief allows it. |
| `ComfyUI refused the workflow` | A file or setting is wrong: run `lct video status`, then read the message |
| `ComfyUI exited` / `ComfyUI crashed during the job` | Read the log path in the error. For ROCm compare the `video` flags in `examples/7900-xtx.toml`. Retry after fixing the cause. |
| Speech cut off or rushed | Fewer words, or a longer clip |
| Wrong face | Clearer front photos, describe the face in `subject_definitions`, use `fully_preserved` |

# Full-reference prompt for edits, photos and audio

Choose a worked example for [photos](prompt-examples.md#photos), [edits](prompt-examples.md#edits) or [voice](prompt-examples.md#voice).

## Match labels to inputs

Repeat `--photo` and `--audio` once per file on `make`, `edit` or `extend`. H3 accepts nine photos, three audio or video inputs combined, and 12 files total. An edit's source counts as one video even if silent. Check the labels printed by `lct`.

- Photos are `<Picture 1>`, `<Picture 2>` and so on in command order. For faces, start with 1–3 clear, well-lit front and side views. Include a full-body shot for clothing. For a poor match, improve the front view, add photos and define facial features as `fully_preserved`.
- An edit's source is `<Video 1>`. Its sound, when present, is `<Audio 1>`. Number additional audio from 2 in that case and from 1 otherwise.

## Write six fields in order

For MiniMax's full guide, run `lct video guide --ref`. Use the same labels throughout.

```text
subject_definitions:
<Subject 1> is the man in <Picture 1>, with short hair and round glasses.
<Audio 1> is the voice-timbre reference for <Subject 1> (S1).

summary:
[reference generation + audio reference] The target video shows <Subject 1> …

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair and glasses stay the same. He wears a shopkeeper's apron.
<Audio 1>: reference - the speaker follows the timbre of <Audio 1>.

detailed_description:
The target video is in a live-action sitcom style.
[Shot 1] … <Subject 1> (S1) says: <d>[English] …</d> …

overall_soundscape:
…

non_diegetic_music:
N/A
```

1. Define each reused person, pet, product, place or style as `<Subject N>` from its sources.
2. Join applicable summary tags with ` + `. Choose `reference generation`, `keyframe completion`, `video continuation`, `audio reuse` (same sound), `audio reference` (voice, timbre or style) or `video editing`. For edits, follow the tags with `The target video is an edited version of <Video 1>.`
3. Give one retention line per label. Visual choices are `fully_preserved`, `partially_preserved`, `attribute_transfer` and `weak_reference`. Audio choices are `fully_copy`, `partially_copy`, `reference` and `weak_reference`.
4. Open the detailed description with 1–2 sentences of style. For new clips aim for 350–500 words, shot by shot. For continuations, describe only the new action from the source's last state.

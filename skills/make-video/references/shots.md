# Shots and sound in both H3 formats

- Start with style and composition. Use live action, handheld phone footage, vintage film, 2D animation, 3D CG or claymation. Describe visible action and sound in order. Specify exclusions such as “no subtitles” only when needed.
- Start `[Shot 1]` without a time. Later cuts use `[Shot 2] At 00:04.500, the camera cuts to …` with `MM:SS.mmm` inside the clip. Cut for new information. Otherwise move the camera.
- Name the motion, optional amplitude and speed. “The camera pushes in with small amplitude at slow speed toward the box.” Other choices include zoom, pull out, pan, truck, tilt, pedestal, arc, track, static, slight or strong shake, POV and roll.
- Put short on-screen text in double quotes, as in `a sign reading "RAM SALE"`. Short English words work well.

## Dialogue

Introduce each speaker's identity, voice and stable ID. Put only the language and exact words inside `<d>`. Use `(S1,S2)` for voices together.

```text
A cheerful shopkeeper with a fast, nasal voice (S1) says: <d>[English] Last one.</d>
(S1) says in an off-screen voiceover: <d>[English] Or so I thought.</d> while his lips remain completely closed.
```

Allow about 2.5 English words per second and leave the final half-second free. For rushed or cut-off speech, shorten the line or lengthen the clip.

## Sound fields

- `overall_soundscape` covers ambience, action sounds and breathing in 1–4 sentences. Keep dialogue in the shots.
- `non_diegetic_music` takes `N/A` or 1–3 sentences describing instruments, tempo and dynamics.

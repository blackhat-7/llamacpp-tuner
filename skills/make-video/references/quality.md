# Quality and duration

These five-second timings came from one RX 7900 XTX. Tripling the length can more than triple the time.

| `--quality` | Use | Size at 16:9 | Time |
|---|---|---|---|
| `draft` | Test ideas and seeds | 832×480, 4 steps | Cold text 2m46s, photo 2m16s, extension 3m41s, edit about 7m30s |
| `standard` (CLI default) | Regular clips and social posts | 1344×768, 8 steps | Over 20 min, about 2m45s per step |
| `high` | Final 1080p delivery | Standard plus SeedVR2 upscale | Standard plus about 16 min |

For `make`, set `--aspect` to `16:9` (default), `9:16`, `1:1`, `4:3` or `3:4`. Keep the prompt, inputs and `--seed` for a final pass. Recheck after changing quality. H3 rounds frame counts to a multiple of 17 plus 5, so trim if length must be exact.

## Longer scenes

Use `extend` for continuous action. It uses the source's last 22 frames with sound, then joins the result and removes the overlap. The source needs about a second. Start the prompt in the final state and describe only what happens next. Reuse the same photos. For separate scenes, render each with the same references and join them. For 1080p, use standard throughout and upscale the finished video once.

### Example · 20-second comedy

Use two clear shopkeeper photos. In `a.txt`, have the shopkeeper pitch RAM at a cluttered counter in about 20 words. In `b.txt`, the customer asks the price and gets a deadpan reply. Allow time for a reaction. Write both in full-reference format. Check the draft before continuing.

```bash
lct video make --prompt-file a.txt --photo front.jpg --photo side.jpg --seconds 10 --quality draft --seed 7
lct video make --prompt-file a.txt --photo front.jpg --photo side.jpg --seconds 10 --quality standard --seed 7 --out shotA.mp4
lct video extend shotA.mp4 --prompt-file b.txt --photo front.jpg --photo side.jpg --seconds 10 --quality standard --out comedy.mp4
```

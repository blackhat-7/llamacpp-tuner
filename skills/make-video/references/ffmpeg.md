# Local clip checks and edits

## Verify

Use fresh output names. Check duration, size and streams. View the contact sheet. Inspect a full-size frame for identity and text, adjusting the time to the action. Check sound when expected. A mean below about −60 dB suggests silence.

```bash
ffprobe -v error -show_entries format=duration:stream=codec_type,width,height -of compact clip.mp4
duration=$(ffprobe -v error -show_entries format=duration -of csv=p=0 clip.mp4)
ffmpeg -v error -i clip.mp4 -vf "fps=4/$duration,scale=640:-1,tile=2x2" -frames:v 1 sheet.jpg
ffmpeg -v error -ss 2.5 -i clip.mp4 -frames:v 1 frame.jpg
ffmpeg -i clip.mp4 -af volumedetect -f null - 2>&1 | grep mean_volume
```

Compare faces and products to their references. Check hands, action, framing, spelling and dialogue. If a render misses the brief, refine the prompt, improve the photos or change the seed before another take.

## Edits

Choose the matching command. Speed and mix examples assume an audio track.

```bash
# Trim to seconds 2–7
ffmpeg -i in.mp4 -ss 2 -to 7 -c:v libx264 -c:a aac out.mp4
# Crop landscape to portrait
ffmpeg -i in.mp4 -vf "crop=ih*9/16:ih,scale=1080:1920" -c:a copy out.mp4
# Speed up by 1.5×
ffmpeg -i in.mp4 -filter_complex "[0:v]setpts=PTS/1.5[v];[0:a]atempo=1.5[a]" -map "[v]" -map "[a]" out.mp4
# Mix in quiet music from a supplied track
ffmpeg -i in.mp4 -i music.mp3 -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.3[a]" -map 0:v -map "[a]" -c:v copy out.mp4
# Burn in subtitles
ffmpeg -i in.mp4 -vf "subtitles=subs.srt" -c:a copy out.mp4
# Remove sound
ffmpeg -i in.mp4 -an -c:v copy out.mp4
```

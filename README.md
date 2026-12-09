# SRT Retimer

A small desktop tool for fixing subtitles that are out of sync with a video. You play the video, find a subtitle line at the moment it is actually spoken, and link the two. With two or more links the whole `.srt` file is retimed (offset *and* drift) and exported.

Optionally, an offline speech-recognition model (Whisper, via ONNX) can listen to the audio at the current frame and find the matching subtitle line for you.

## Features

- Video playback with play/pause, frame stepping, ±1 s / ±10 s skips and a click-to-seek slider
- Live subtitle display during playback, using the **retimed** timing as soon as you add couplings
- Search the subtitle text, with Previous/Next navigation; the hit nearest to the current position is preselected
- **Insert time** couples a subtitle line to the current video frame
- Two retiming modes: piecewise linear or a single linear fit
- Optional **Transcribe here**: speech recognition on the audio around the playhead, fuzzy-matched against the subtitle lines (runs offline on the CPU)
- Projects: save/open `.srtproj` files, plus an automatic session that is restored on startup

## Requirements

- Python 3.10 or newer
- [PySide6](https://pypi.org/project/PySide6/) (GUI and video playback)
- Optional, for *Transcribe here*: [onnx-asr](https://pypi.org/project/onnx-asr/) and [PyAV](https://pypi.org/project/av/)

## Installation

```
python -m pip install PySide6
```

For the optional speech recognition (the quotes matter in PowerShell):

```
python -m pip install "onnx-asr[cpu,hub]" av
```

`av` bundles ffmpeg, so no separate ffmpeg install is needed. The first time you transcribe, the selected model is downloaded from Hugging Face, so that needs an internet connection once.

## Running

```
python srt_retimer.py
```

## Quick start

1. **File → Open video…** and **Open SRT…** (or use the buttons above the video).
2. Move to a frame where you know a certain line is spoken, ideally near the **start** of the video.
3. Type a part of that line in the search box. Pick the right hit with **Previous / Next** or by clicking it.
4. Click **Insert time**. The line's original start time is now coupled to the current video time.
5. Repeat near the **end** of the video (the further apart the two couplings, the better the drift estimate).
6. Check the result: the subtitle shown during playback already uses the new timing.
7. Click **Export retimed SRT…** (enabled from two couplings).

## Controls

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `←` / `→` | One frame back / forward |
| `Shift` + `←` / `→` | One second back / forward |
| `Ctrl` + `←` / `→` | Ten seconds back / forward |
| `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | Open project / save project / save project as |
| `Ctrl+E` | Export retimed SRT |

The keys work when the search box does not have focus. Pressing `Enter` in the search box runs the search again and hands the keyboard back to the video.

Frame stepping uses the **fps** box next to the transport buttons. It is filled in automatically when the video reports its frame rate; correct it by hand if the stepping looks off.

In the couplings table, double-click a row to jump to its video time, or select a row and click **Remove selected**.

## Retiming modes

Every coupling pairs the *original* start time of a subtitle line with a *video* time. The mode dropdown decides how these pairs are turned into a new timeline:

| Mode | Behaviour | Good for |
| --- | --- | --- |
| **Piecewise linear** | Passes exactly through every coupling. Before the first and after the last coupling, the slope of the nearest segment continues. | Files with several different offsets (for example after an ad break or a cut) |
| **Linear fit** | One least-squares scale and offset for the whole file. | A constant offset plus steady drift (typical frame-rate mismatch, such as 23.976 vs 25 fps) |

With exactly two couplings both modes give the same result. With one coupling the preview applies a constant offset, but export requires two or more.

On export:

- Couplings must keep the same order in the SRT and in the video. A later subtitle mapped to an earlier or equal video time is refused, as are two couplings that use the same subtitle start time with different video times.
- Cues that end before 0:00 after retiming are dropped; the rest are renumbered.
- The original file encoding is kept (UTF-8, falling back to cp1252 / latin-1 on read).
- The default output name is `<original name>_retimed.srt`. Your original file is never modified.

## Transcribe here (optional)

1. Pause the video where a line of speech **begins**.
2. Click **🎤 Transcribe here**. The tool listens from 1 second before the playhead for the number of seconds set in the **listen** box (3–28 s; Whisper handles at most about 30 s).
3. The recognised text appears under "Heard:". Subtitle lines that resemble it are listed with a match percentage, and the first line of the best-matching group is preselected.
4. Check the selection, then click **Insert time**.

Settings:

- **Model:** `whisper-base` (default), `onnx-community/whisper-tiny` (fastest) or `onnx-community/whisper-small` (more accurate, slower).
- **lang:** the spoken language code (`en`, `nl`, `de`, …), or `auto` to let the model detect it. Setting it explicitly is more reliable for short clips.

Notes:

- Recognition always runs on the **CPU**; this avoids problems with GPU backends such as DirectML.
- Matching is fuzzy, because Whisper's text rarely equals the subtitles exactly. Very short lines (under 5 characters) are ignored.
- It works best when the subtitles are in the same language as the speech. If they are a translation, search by hand instead.
- If nothing matches, try a longer listen time or a moment with clearer speech.

## Projects and sessions

- **Automatic session:** after every change and on close, the state is saved to `~/.srt_retimer/last_session.json` (on Windows `C:\Users\<you>\.srt_retimer\`). It is restored the next time you start the tool: video, SRT, couplings, mode, fps, ASR settings and playback position.
- **Named projects:** *File → Save project as…* writes a `.srtproj` file (plain JSON) that you can reopen with *Open project…*.
- Couplings are stored with the cue's start time and text, so they still match if the SRT file was edited and the line numbers shifted.
- If the video or SRT file has moved, you get a status message instead of an error, and the unmatched data stays in the saved session until the file is available again.
- Paths are stored as absolute paths. Moving a project to another folder layout means opening the video and SRT once more.

## Troubleshooting

**`ModuleNotFoundError: No module named 'PySide6'`**
Install into the same Python that runs the script: `python -m pip install PySide6`. If you have several Pythons, try `py -m pip install PySide6` and `py srt_retimer.py`.

**The video does not play, or has no picture**
Playback relies on the Qt multimedia backend and your system's codecs. Remuxing to MP4 (H.264/AAC) usually fixes it.

**Frame stepping is slightly off**
Set the correct frame rate in the **fps** box.

**Transcription fails with an ONNX Runtime / DirectML error**
The script forces the CPU provider, so use the latest version of it. If you still see provider errors, check which onnxruntime packages are installed (`python -m pip list`) and consider removing `onnxruntime-directml`.

**"Missing package" message when transcribing**
Install the optional packages: `python -m pip install "onnx-asr[cpu,hub]" av`.

**Messages about `av1_mf`, `h264_mf` or "No HW decoder found" in the console**
These come from Qt's video backend probing codecs and are harmless.

## Limitations

- Couplings always use the **start** time of a subtitle line.
- Frame stepping in Qt's media player is approximate (it seeks to the frame's timestamp), which is accurate enough for lip-sync work but not for frame-exact editing.
- Only the `.srt` format is supported. Formatting tags in cues are kept as they are.

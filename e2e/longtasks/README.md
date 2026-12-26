# Long-task replay

Run from the SkyDrift root on Windows. Set DESKTOP_IP and GATEWAY_IP to the
trusted WebRTC peers. SGLIVE_PAGES points at the local sglive testpage directory.
SKY_PCM points at synthetic mono PCM16LE 16 kHz fixtures named mail_1.pcm,
intent_pause.pcm, mail_2.pcm, wiki_1.pcm, wiki_2.pcm and minesweeper.pcm.
Use a local Chromium installation managed by Playwright. The spoken mail
fixture must address test@example.org or the recipient set in SKY_MAIL_TO.
The second mail goal sets the subject to "urgent update" and the body to
"ready for review". The two wiki goals open SGLang and vLLM in that order.
Use synthetic fixtures only. The pages and audio are supplied separately.

~~~powershell
go build -o bin/ahead_bridge.exe ./e2e/longtasks
uv run --with playwright --with numpy --with pillow --with av --with httpx python e2e/longtasks/run.py bin/results.json
~~~

An optional list of cases (mail, wiki, mine) follows the output path.
The runner returns a nonzero status for failed or missing cases. The local
Mail demo only changes the DOM. History contains observed actions, never
the expected answers. The Wiki runner returns to the index for the second
goal after the first article opens. The board has a fixed layout and can
finish in one click.

The clock starts after initial page load, before the first screenshot. Times
are milliseconds. Wall includes capture, speech playback at real time,
interruptions, inference, actions, settling and verification. Last voice to
done begins at the end of the final utterance. The runner simulates the
microphone silence timer using the worker hints. It uses Playwright controls
and H.264 frame pairs over the real gateway. It does not exercise microphone
DSP, continuous Windows screen capture, UI Automation or native input guards.

By default the runner submits an early frame pair and then confirms against
a fresh pair and UI snapshot. Set $env:SKY_SERIAL="1" before running to use
the previous sequential capture and preencode path. Set it to "0" to switch back.
QUEUED only records admission. Check worker logs for pipeline hit or miss.
For action-to-action latency subtract adjacent wall timestamps within the same
utterance, excluding blocked steps and done. A new utterance changes the time
origin (wall minus from_last_word). Report terminal confirmation separately.

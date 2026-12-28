"""Exercise draft isolation without a GPU or network."""

import asyncio
import unittest
from hashlib import sha256
from unittest.mock import AsyncMock, patch

import basalt_worker as worker
import numpy as np


class DraftTests(unittest.IsolatedAsyncioTestCase):
    async def test_discard_cancels_only_matching_speech(self):
        s = worker.Speech()
        s.close = AsyncMock()
        task = asyncio.create_task(asyncio.sleep(10))
        s.draft = (None, task, "partial")
        worker.sessions["rejected"] = s
        for sid in ("other", "rejected", "rejected"):
            await worker.discard_audio(worker.Audio(speech_id=sid))
            if sid == "other":
                s.close.assert_not_awaited()
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        self.assertNotIn("rejected", worker.sessions)
        s.close.assert_awaited_once()

    def test_terminal_actions(self):
        for name in ("done", "failed", "refused"):
            raw = f'["{name}"]'
            self.assertEqual(worker.normalize_action(raw), raw)
            self.assertIsNone(worker.normalize_action(f'{{"{name}":false}}'))

    def setUp(self):
        worker.frames.clear()
        worker.thumbs.clear()
        worker.drafts.clear()
        worker.steps.clear()
        worker.anim_misses.clear()
        worker.anim_until.clear()
        worker.preencode_misses.clear()
        worker.preencode_until.clear()
        worker.warmed_frames.clear()
        worker.active_actions = 0
        worker.last_action_done = 0.0
        worker.last_task_text = ""
        worker.last_task_at = 0.0
        worker.last_warm = None
        worker.last_vit_warm = None
        worker.vit_warm_supported = True

    def test_confirmation_detects_screen_changes(self):
        a = worker.VideoTurn(
            pcm="AAA=", instruction="ui", stream_id="a" * 32, units=["a", "b"], stamp=10
        )
        pixels = np.zeros((384, 640, 3), dtype=np.uint8)
        with patch.object(worker, "decode_pair", return_value=[pixels]):
            previous = worker.image_digest(worker.picture(a))
            self.assertEqual(previous, worker.image_digest(worker.picture(a)))
            pixels[40:80, 80:120] = 255
            self.assertNotEqual(previous, worker.image_digest(worker.picture(a)))

    async def test_step_confirmation(self):
        a = worker.VideoTurn(
            pcm="AAA=",
            instruction="ui",
            stream_id="a" * 32,
            units=["a", "b"],
            stamp=10,
            step_id="step",
            ahead=True,
        )
        image = {"image_url": {"url": "screen"}}
        for change in (
            "match",
            "stamp",
            "pcm",
            "instruction",
            "goal",
            "pixels",
            "expired",
        ):
            with (
                self.subTest(change=change),
                patch.object(
                    worker,
                    "generate",
                    AsyncMock(side_effect=["candidate", "fresh", "again"]),
                ),
            ):
                self.assertEqual(await worker.pipeline(a, "goal", image), "QUEUED")
                await asyncio.sleep(0)
                self.assertEqual(await worker.pipeline(a, "goal", image), "SKIP")
                updates = {"ahead": False, "stamp": 11}
                if change == "expired":
                    key = (a.stream_id, a.step_id)
                    worker.expire_entry(worker.steps, key, worker.steps[key][1])
                if change in ("stamp", "pcm", "instruction"):
                    updates[change] = {
                        "stamp": 10,
                        "pcm": "AQE=",
                        "instruction": "changed",
                    }[change]
                b = a.model_copy(update=updates)
                result = await worker.pipeline(
                    b,
                    "changed" if change == "goal" else "goal",
                    {"image_url": {"url": "changed"}} if change == "pixels" else image,
                )
                self.assertEqual(result, "candidate" if change == "match" else "fresh")
                self.assertFalse(worker.steps)
                self.assertNotEqual(
                    await worker.pipeline(b, "goal", image), "candidate"
                )

    async def test_reuse_requires_exact_context(self):
        a = worker.VideoTurn(
            pcm="AAA=",
            instruction="ui",
            stream_id="a" * 32,
            units=["a", "b"],
            pin_ns=10,
            stamp=10,
        )
        digest = sha256(b"image").digest()
        key = (a.stream_id, 10, digest, "ui", "goal")
        pcm = sha256(a.raw()).digest()
        with (
            patch.object(
                worker, "picture", return_value={"image_url": {"url": "image"}}
            ),
            patch.object(worker, "transcript", AsyncMock(return_value="goal")),
            patch.object(worker, "generate", AsyncMock(return_value="fresh")),
        ):
            for field in range(len(key)):
                changed = list(key)
                changed[field] = "different"
                worker.drafts[pcm] = (
                    tuple(changed),
                    asyncio.create_task(asyncio.sleep(0, result="stale")),
                    "partial",
                )
                self.assertEqual(await worker.action(a), "fresh")
            worker.drafts[pcm] = (
                key,
                asyncio.create_task(asyncio.sleep(0, result="hit")),
                "partial",
            )
            self.assertEqual(
                await worker.action(a.model_copy(update={"pin_ns": 0})), "fresh"
            )
            self.assertEqual(await worker.action(a), "hit")
            self.assertEqual(await worker.action(a), "fresh")

    async def test_corrected_transcript_replaces_draft(self):
        s = worker.Speech()
        s.context = ("test", 1, "ui")
        worker.frames["test"] = (1, b"digest", {})
        with patch.object(worker, "generate", AsyncMock(return_value="new")):
            s.predict("old")
            old = s.draft[1]
            s.predict("corrected", final=True)
            self.assertEqual(await s.draft[1], "new")
            self.assertTrue(old.cancelled())
            self.assertEqual(s.draft[0][-1], "corrected")
        worker.frames.clear()

    def test_endpoint_and_navigation(self):
        self.assertEqual(worker.endpoint("pause"), 18)
        self.assertEqual(worker.endpoint("click Next"), 26)
        self.assertEqual(worker.endpoint("click Next and then"), 65)
        self.assertEqual(worker.endpoint("send a note"), 40)
        self.assertEqual(
            worker.draft_text("Scroll down."), worker.draft_text("scroll down")
        )
        for text in (
            "do not scroll down",
            "scroll down 2",
            "type Hello.",
            "open A.txt",
            "click Cancel",
        ):
            self.assertEqual(
                worker.draft_text(text),
                text if text != "click Cancel" else "click cancel",
            )
        self.assertTrue(worker.needs_final("Compose email to a at b.dot.org"))
        self.assertEqual(worker.spoken_terms("email a at b dot org"), "email a@b.org")
        self.assertEqual(
            worker.spoken_terms("type literally a at b dot org"),
            "type literally a at b dot org",
        )

    def test_grid(self):
        lines = [
            f'- button "{c}{y}" at ({x},{y})'
            for y in range(4)
            for x, c in enumerate("ABCDE")
        ]
        lines[2] = '- button "C0" [open n2] at (2,0)'
        result = worker.compact("\n".join([*lines, "Status: active"]))
        self.assertIn("C0=2[open n2]", result)
        self.assertIn("E3=4", result)
        self.assertTrue(result.endswith("Status: active"))
        self.assertLess(len(result), len("\n".join(lines)))

    async def test_direct_text_goal_skips_asr(self):
        a = worker.VideoTurn(
            goal="打开浏览器",
            instruction="ui",
            stream_id="b" * 32,
            units=["a", "b"],
            stamp=10,
        )
        with (
            patch.object(worker, "picture", return_value={"image_url": {"url": "img"}}),
            patch.object(
                worker, "transcript", AsyncMock(side_effect=AssertionError("no ASR"))
            ),
            patch.object(
                worker, "generate", AsyncMock(return_value='["launch","browser"]')
            ) as gen,
        ):
            self.assertEqual(await worker.action(a), '["launch","browser"]')
            gen.assert_awaited_once()
            self.assertEqual(gen.await_args.args[1], "打开浏览器")

    def test_adaptive_thinking_router(self):
        # Normal single-step commands stay on fast non-thinking path.
        self.assertEqual(
            worker.choose_thinking("ui", "打开浏览器"), ("fast", False, 160)
        )
        self.assertEqual(
            worker.choose_thinking("ui", "click send"), ("fast", False, 160)
        )
        # Strategic/game goals plan on step 1 and step 7, staying fast in between.
        self.assertEqual(
            worker.choose_thinking("ui", "玩一下这个游戏"), ("plan", True, 280)
        )
        step2 = 'ui\nActions already delivered to Windows:\n["click",500,500]\nInspect.'
        self.assertEqual(
            worker.choose_thinking(step2, "玩一下这个游戏"), ("fast", False, 160)
        )
        step7 = (
            "ui\nActions already delivered to Windows:\n"
            + "\n".join(['["click",500,500]'] * 6)
            + "\nInspect."
        )
        self.assertEqual(
            worker.choose_thinking(step7, "玩一下这个游戏"), ("plan", True, 280)
        )
        # Stalls (wait or duplicate blocked) escalate to bounded recovery thinking.
        stalled = 'ui\nActions already delivered to Windows:\n["wait",0.5]\nInspect.'
        self.assertEqual(
            worker.choose_thinking(stalled, "打开浏览器"), ("recover", True, 240)
        )
        blocked = "ui\nThe duplicate action was blocked."
        self.assertEqual(
            worker.choose_thinking(blocked, "click next"), ("recover", True, 240)
        )

    async def test_preencode_skips_gpu_during_active_action(self):
        v = worker.Video(stream_id="c" * 32, units=["a", "b"], stamp=10)
        worker.active_actions = 1
        try:
            with (
                patch.object(
                    worker, "picture", return_value={"image_url": {"url": "img"}}
                ),
                patch.object(
                    worker, "chat", AsyncMock(side_effect=AssertionError("no GPU warm"))
                ),
            ):
                self.assertEqual(await worker.warm(v), {"busy": True})
        finally:
            worker.active_actions = 0

    async def test_adaptive_preencode_backoff_and_cooldown(self):
        sid = "d" * 32
        v = worker.Video(stream_id=sid, units=["a", "b"], stamp=10)
        # During the inter-step cooldown after an action, /preencode yields GPU.
        worker.last_action_done = worker.time.monotonic()
        with (
            patch.object(
                worker, "picture", return_value={"image_url": {"url": "frame1"}}
            ),
            patch.object(
                worker, "chat", AsyncMock(side_effect=AssertionError("cooldown"))
            ),
        ):
            self.assertEqual(await worker.warm(v), {"busy": True})

        # Idle stream warms normally, then backs off after 2 invalidated warms.
        worker.last_action_done = 0.0
        chat_mock = AsyncMock(return_value="ok")
        with (
            patch.object(worker, "chat", chat_mock),
            patch.object(
                worker,
                "picture",
                side_effect=[
                    {"image_url": {"url": "warm1"}},
                    {"image_url": {"url": "warm2"}},
                    {"image_url": {"url": "warm3"}},
                ],
            ),
        ):
            self.assertEqual(await worker.warm(v), {"ok": True})
            worker.note_frame_usage(sid, sha256(b"different1").digest())
            self.assertEqual(await worker.warm(v), {"ok": True})
            worker.note_frame_usage(sid, sha256(b"different2").digest())
            self.assertEqual(await worker.warm(v), {"backoff": True})
        self.assertEqual(chat_mock.await_count, 2)

        # Static frame match clears backoff state.
        worker.warmed_frames[sid] = b"same"
        worker.note_frame_usage(sid, b"same")
        self.assertNotIn(sid, worker.preencode_until)

    async def test_listen_ahead_disables_thinking_and_skips_when_busy_or_animated(self):
        sid = "e" * 32
        worker.frames[sid] = (1, b"digest", {"image_url": {"url": "img"}})
        s = worker.Speech()
        s.context = (sid, 1, "ui")

        # Strategic speech in listen-ahead must never enable thinking.
        gen = AsyncMock(return_value='["click",500,500]')
        with patch.object(worker, "generate", gen):
            s.predict("玩一下这个游戏")
            self.assertIsNotNone(s.draft)
            await s.draft[1]
            self.assertEqual(gen.await_args.kwargs.get("allow_thinking"), False)

        # Active action suppresses listen-ahead.
        s2 = worker.Speech()
        s2.context = (sid, 1, "ui")
        worker.active_actions = 1
        with patch.object(worker, "generate", AsyncMock()) as gen2:
            s2.predict("玩游戏")
            self.assertIsNone(s2.draft)
            gen2.assert_not_called()
        worker.active_actions = 0

        # Animated backoff suppresses listen-ahead.
        worker.preencode_until[sid] = worker.time.monotonic() + 10.0
        with patch.object(worker, "generate", AsyncMock()) as gen3:
            s2.predict("玩游戏")
            self.assertIsNone(s2.draft)
            gen3.assert_not_called()

    async def test_generate_accepts_annotate_and_clear_actions(self):
        img = {"image_url": {"url": "img"}}
        ann = '["annotate",{"shape":"circle","points":[[500,400]],"label":"点这里"}]'
        with patch.object(
            worker, "chat_with_usage", AsyncMock(return_value=(ann, 0, "stop"))
        ):
            self.assertEqual(await worker.generate("ui", "圈出这里", img), ann)
        with patch.object(
            worker, "chat_with_usage", AsyncMock(return_value=('["clear"]', 0, "stop"))
        ):
            self.assertEqual(await worker.generate("ui", "清除标注", img), '["clear"]')

    async def test_long_text_budget_and_truncation_retry(self):
        self.assertEqual(
            worker.choose_thinking("ui", "打开记事本写一篇500字的作文"),
            ("fast", False, 800),
        )
        img = {"image_url": {"url": "img"}}
        truncated = '["type","从前有一个叫小明的小男孩'
        complete = '["type","从前有一个叫小明的小男孩，他住在山脚下。"]'
        mock_chat = AsyncMock(
            side_effect=[(truncated, 0, "length"), (complete, 0, "stop")]
        )
        with patch.object(worker, "chat_with_usage", mock_chat):
            got = await worker.generate("ui", "帮我改一下", img)
        self.assertEqual(got, complete)
        self.assertEqual(mock_chat.await_count, 2)
        self.assertEqual(mock_chat.await_args_list[0].args[2], 160)
        self.assertGreaterEqual(mock_chat.await_args_list[1].args[2], 768)

    async def test_intent_passes_recent_task_context(self):
        worker.last_task_text = "打开浏览器。"
        worker.last_task_at = worker.time.monotonic()
        chat_mock = AsyncMock(return_value="TASK")
        with patch.object(worker, "chat", chat_mock):
            label = await worker.classify("第一个用户。", True)
        self.assertEqual(label, "TASK")
        sent = chat_mock.await_args.args[1]
        self.assertIn('"recent_task": "打开浏览器。"', sent)
        self.assertIn('"speech": "第一个用户。"', sent)

        # Stale recent_task (>30s) is omitted.
        worker.last_task_at = worker.time.monotonic() - 45.0
        chat_mock.reset_mock()
        with patch.object(worker, "chat", chat_mock):
            await worker.classify("第一个用户。", False)
        self.assertNotIn("recent_task", chat_mock.await_args.args[1])

    def test_normalize_action_handles_wrappers_and_repeated_output(self):
        self.assertEqual(
            worker.normalize_action('```json\n["key","alt+left"]\n```'),
            '["key","alt+left"]',
        )
        self.assertEqual(
            worker.normalize_action('["key","alt","left"]'),
            '["key","alt+left"]',
        )
        self.assertEqual(
            worker.normalize_action('["back"]'),
            '["key","alt+left"]',
        )
        self.assertEqual(
            worker.normalize_action('["click",18,52]\n["click",18,52]'),
            '["click",18,52]',
        )
        self.assertEqual(
            worker.normalize_action('[["click",18,52],["click",18,52]]'),
            '["click",18,52]',
        )
        self.assertEqual(
            worker.normalize_action('{"action":"click","x":18,"y":52}'),
            '["click",18,52]',
        )
        self.assertEqual(
            worker.normalize_action('["draw",[[300,400],[350,450]]]'),
            '["draw",[[[300,400],[350,450]]]]',
        )
        self.assertEqual(
            worker.normalize_action(
                '{"action":"draw","strokes":[[[400,400],[450,350],[500,400]]]}'
            ),
            '["draw",[[[400,400],[450,350],[500,400]]]]',
        )
        self.assertEqual(
            worker.normalize_action('[{"draw":[[[400,400],[450,350],[500,400]]]}]'),
            '["draw",[[[400,400],[450,350],[500,400]]]]',
        )
        self.assertEqual(
            worker.normalize_action('["draw":[[[400,400],[450,350],[500,400]]]]'),
            '["draw",[[[400,400],[450,350],[500,400]]]]',
        )
        self.assertEqual(
            worker.normalize_action('["draw":[[[400,400],[450,350],[500,400]]]}'),
            '["draw",[[[400,400],[450,350],[500,400]]]]',
        )
        self.assertEqual(
            worker.normalize_action(
                "[[500,420],[465,395],[500,320]],[[545,445],[605,385],[545,445]]"
            ),
            '["draw",[[[500,420],[465,395],[500,320]],[[545,445],[605,385],[545,445]]]]',
        )
        self.assertEqual(
            worker.normalize_action('["click",[130,550]]'),
            '["click",130,550]',
        )
        self.assertEqual(
            worker.normalize_action('["draw"] [[[400, 450], [380, 420], [400, 450]]]'),
            '["draw",[[[400,450],[380,420],[400,450]]]]',
        )
        self.assertIsNone(worker.normalize_action('["unknown", 1]'))
        self.assertIsNone(worker.normalize_action("not json"))

    def test_drawing_task_uses_canvas_budget_and_planning(self):
        paint_inst = "Foreground window: 无标题 - 画图\nPointer tools..."
        self.assertEqual(
            worker.choose_thinking(paint_inst, "画一朵花"), ("draw", False, 1800)
        )
        self.assertEqual(
            worker.choose_thinking("Foreground window: Desktop", "画一朵花"),
            ("draw", False, 1800),
        )
        loop_inst = (
            "Foreground window: 无标题 - 画图\nActions already delivered to Windows:\n"
            '["click",663,210]\n["click",533,212]\nInspect.'
        )
        self.assertEqual(
            worker.choose_thinking(loop_inst, "画一个蓝色的飞机"),
            ("recover", True, 1800),
        )
        draw_loop_inst = (
            "Foreground window: 无标题 - 画图\nActions already delivered to Windows:\n"
            '["draw","6 strokes (35 pts)"]\n["draw","6 strokes (35 pts)"]\nInspect.'
        )
        self.assertEqual(
            worker.choose_thinking(draw_loop_inst, "画一个黑色的小人"),
            ("recover", True, 280),
        )
        # Rename/replace commands should not trigger long-form writing mode.
        self.assertEqual(
            worker.choose_thinking("ui", "把这篇文章的主角名字从小明改成阿星"),
            ("fast", False, 160),
        )

    async def test_classify_strips_markdown_and_punctuation(self):
        # Ambiguous utterances use VLM classifier and strip markdown/arrows.
        for raw, expected in [
            ("**TASK**", "TASK"),
            ("-> TASK.", "TASK"),
            ("`PAUSE`", "PAUSE"),
            ("IGNORE\n", "IGNORE"),
            ("unexpected prose", "IGNORE"),
        ]:
            with patch.object(worker, "chat", AsyncMock(return_value=raw)):
                self.assertEqual(await worker.classify("第一个用户", True), expected)

        # Unambiguous imperative commands fast-path without hitting VLM.
        with patch.object(
            worker, "chat", AsyncMock(side_effect=AssertionError("should fast-path"))
        ):
            self.assertEqual(
                await worker.classify(
                    "Search for S. G. Lang and open the page.", False
                ),
                "TASK",
            )
            self.assertEqual(
                await worker.classify("Play Minesweeper and win the game.", False),
                "TASK",
            )
            self.assertEqual(await worker.classify("打开浏览器", False), "TASK")
            self.assertEqual(await worker.classify("继续", True), "RESUME")
            self.assertEqual(await worker.classify("嗯嗯", True), "BACKCHANNEL")

    def test_instant_action_shortcuts(self):
        desktop = 'Foreground: "Desktop"'
        paint = 'Foreground: "无标题 - 画图 (Paint)"'
        self.assertEqual(
            worker.instant_action(desktop, "打开画图，画一朵花"), '["launch","paint"]'
        )
        # Already in Paint -> do not shortcut launch again.
        self.assertIsNone(worker.instant_action(paint, "打开画图，画一朵花"))
        self.assertEqual(
            worker.instant_action(desktop, "打开记事本，写一篇500字作文"),
            '["launch","notepad"]',
        )
        self.assertEqual(worker.instant_action(desktop, "向下滚动"), '["scroll",-5]')
        self.assertEqual(
            worker.instant_action(desktop, "返回，返回"), '["key","alt+left"]'
        )
        self.assertEqual(worker.instant_action(desktop, "清除标注"), '["clear"]')
        # Never shortcut after step 1.
        step2 = desktop + '\nActions already delivered to Windows:\n["scroll",-5]'
        self.assertIsNone(worker.instant_action(step2, "向下滚动"))

    def test_normalize_action_recovers_type_brace_and_unescaped_quotes(self):
        self.assertEqual(
            worker.normalize_action('["type","小明走进森林，开启了冒险。"}'),
            '["type","小明走进森林，开启了冒险。"]',
        )
        self.assertEqual(
            worker.normalize_action('["type","小明感激地说："我们一起走吧！""]'),
            '["type","小明感激地说：\\"我们一起走吧！\\""]',
        )
        self.assertEqual(
            worker.normalize_action(
                '["draw", [[100, 200], [150, 250]], [[200, 200], [250, 250]]]'
            ),
            '["draw",[[[100,200],[150,250]],[[200,200],[250,250]]]]',
        )
        self.assertEqual(
            worker.normalize_action('["draw","[[100,200],[150,250]]"]'),
            '["draw",[[[100,200],[150,250]]]]',
        )
        self.assertIsNone(worker.normalize_action('["draw","not-json"]'))
        self.assertIsNone(worker.normalize_action('["draw"]'))
        self.assertIsNone(
            worker.normalize_action(
                '["draw",[[[240,300],[240,301]],[[240,300],[240,301]]]]'
            )
        )
        # Recover flat coordinate pairs and missing trailing ] in ["draw", ...]
        self.assertEqual(
            worker.normalize_action(
                '["draw",[[[640,300,645,290,655,285]],[[655,315,655,380]]]'
            ),
            '["draw",[[[640,300],[645,290],[655,285]],[[655,315],[655,380]]]]',
        )

    def test_frames_similar_tolerates_tiny_noise_and_rejects_ui_change(self):
        base = np.full((560, 896, 3), 240, dtype=np.uint8)
        noisy = base.copy()
        noisy[10:20, 10:12] = 0  # tiny blinking caret (<0.1% of block)
        changed = base.copy()
        changed[100:220, 100:260] = 30  # real UI change
        img_a = worker.jpeg(worker.Image.fromarray(base))
        img_b = worker.jpeg(worker.Image.fromarray(noisy))
        img_c = worker.jpeg(worker.Image.fromarray(changed))
        da, db, dc = (
            worker.image_digest(img_a),
            worker.image_digest(img_b),
            worker.image_digest(img_c),
        )
        self.assertTrue(worker.frames_similar(da, db))
        self.assertFalse(worker.frames_similar(da, dc))

    async def test_preencode_vit_only_warms_vision_without_vlm_chat(self):
        pixels = np.full((544, 896, 3), 180, dtype=np.uint8)
        req = worker.Video(
            stream_id="a" * 32, units=["a", "b"], stamp=100, vit_only=True
        )
        worker.active_actions = 1
        with (
            patch.object(worker, "decode_pair", return_value=[pixels]),
            patch.object(worker, "chat", AsyncMock()) as mock_chat,
            patch.object(
                worker, "warm_vision", AsyncMock(return_value=True)
            ) as mock_warm,
        ):
            res = await worker.warm(req)
        self.assertEqual(res, {"vit_warm": True})
        mock_warm.assert_awaited_once()
        mock_chat.assert_not_awaited()

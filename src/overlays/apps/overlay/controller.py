import datetime as dt
import difflib
import sys
import traceback
from concurrent.futures import Future, ThreadPoolExecutor

from PIL import Image
from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QGuiApplication, QImage
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from ...core.models import Region
from ...ocr.ocr_engine import OcrEngine
from ...utils.paths import get_project_root
from .ui import ControlPanel, OverlayWindow


class OverlayController:
    _MAX_LOG_BYTES = 5 * 1024 * 1024
    _DEFAULT_LOG_NAME = "overlay.log"

    def __init__(self, overlay: OverlayWindow, panel: ControlPanel) -> None:
        self.overlay = overlay
        self.panel = panel
        self.overlay.controller = self
        self.live = False
        self._busy = False
        self._last_texts: dict[int, str] = {}
        self._last_results: dict[int, dict] = {}
        self._last_percent_results: dict[int, dict] = {}
        self._last_frame_signature: dict[int, int] = {}
        self._pending_texts: dict[int, tuple[str, int]] = {}
        self._last_logged_at: dict[int, dt.datetime] = {}
        self.log_count = 0
        self.last_log_time: str | None = None
        self.realtime_mode = True
        self.numeric_mode = True
        
        self.require_percent = True
        
        self.fast_numeric_realtime = True
        self._stable_interval_ms = 500
        self._realtime_interval_ms = 90
        self._tesseract_timeout_stable_sec = 1.40
        self._tesseract_timeout_realtime_sec = 0.80
        self._region_cursor = 0
        self._ocr_error_reported = False
        self._no_log_ticks = 0
        self._last_debug_dump_ticks: int | None = None
        self._last_debug_epoch: int | None = None
        self._live_started_at: dt.datetime | None = None
        self._had_ocr_results_since_start = False
        self._regions_per_tick_realtime = 1
        self._regions_per_tick_stable = 6
        self._selection_epoch = 0
        self._live_future: Future | None = None
        self._ocr_pool = ThreadPoolExecutor(max_workers=1)
        self._log_buffer: list[str] = []
        self.ocr = OcrEngine(self._tesseract_timeout_stable_sec, self._report_ocr_error_once)
        self.timer = QTimer()
        self.timer.setInterval(self._stable_interval_ms)
        self.timer.timeout.connect(self._live_tick)
        self._log_flush_timer = QTimer()
        self._log_flush_timer.setInterval(250)
        self._log_flush_timer.timeout.connect(self._flush_log_buffer)
        self._log_flush_timer.start()
        
        self.compact_log = True
        
        self.fixed_cadence_logging = True
        self._fixed_log_interval_ms = 500
        self._fixed_log_timer = QTimer()
        self._fixed_log_timer.setInterval(self._fixed_log_interval_ms)
        self._fixed_log_timer.timeout.connect(self._emit_fixed_log_tick)

    def capture_once(self) -> None:
        if self._busy:
            return
        if not self.overlay.regions:
            self.overlay.flash_status("No regions selected")
            return
        
        self.ocr.timeout_sec = self._tesseract_timeout_stable_sec
        try:
            logged = self._capture_and_log(only_changed=False, show_saved=True)
        except Exception as exc:
            self._report_ocr_error_once(exc)
            return
        if logged == 0:
            self.overlay.flash_status("Capture done: no readable text")

    def toggle_live(self) -> None:
        if self.live:
            self.live = False
            self.timer.stop()
            self._fixed_log_timer.stop()
            self._selection_epoch += 1
            self._last_frame_signature.clear()
            self._last_results.clear()
            self._last_percent_results.clear()
            self._live_started_at = None
            self._had_ocr_results_since_start = False
            self.overlay.fit_to_virtual_screen()
            self.overlay.show()
            self.overlay.raise_()
            self.overlay.activateWindow()
            self.overlay.setFocus()
            self.overlay.flash_status("Live: OFF")
            self.panel.refresh()
            return
        if not self.overlay.regions:
            self.overlay.flash_status("No regions selected")
            return
        self.overlay.fit_to_regions(self.overlay.regions)
        self._selection_epoch += 1
        self._last_frame_signature.clear()
        
        self._last_texts.clear()
        self._last_results.clear()
        self._last_percent_results.clear()
        self._pending_texts.clear()
        self._last_logged_at.clear()
        self._no_log_ticks = 0
        self._live_started_at = dt.datetime.now()
        self._had_ocr_results_since_start = False
        self.live = True
        self._apply_timer_interval()
        
        if not self.require_percent:
            self._emit_start_log()
        self._live_tick()
        self.timer.start()
        if self.fixed_cadence_logging:
            self._fixed_log_timer.start()
        if not self.require_percent:
            QTimer.singleShot(3000, self._emit_3s_log_if_needed)
        mode_text = "Realtime" if self.realtime_mode else "Stable"
        self.overlay.flash_status(f"Live: ON ({mode_text} mode) | Selections visible")
        self.panel.refresh()

    def toggle_click_through(self) -> None:
        self.overlay.toggle_click_through()
        self.panel.refresh()

    def toggle_mode(self) -> None:
        self.realtime_mode = not self.realtime_mode
        self._no_log_ticks = 0
        self._apply_timer_interval()
        mode_text = "Realtime" if self.realtime_mode else "Stable"
        self.overlay.flash_status(f"Mode: {mode_text}")
        self.panel.refresh()

    def toggle_numeric_mode(self) -> None:
        self.numeric_mode = not self.numeric_mode
        self._selection_epoch += 1
        self._last_texts.clear()
        self._last_results.clear()
        self._last_percent_results.clear()
        self._last_frame_signature.clear()
        self._pending_texts.clear()
        self._last_logged_at.clear()
        mode_text = "ON" if self.numeric_mode else "OFF"
        self.overlay.flash_status(f"Numeric mode: {mode_text}")
        self.panel.refresh()

    def toggle_compact_log(self) -> None:
        self.compact_log = not self.compact_log
        mode_text = "ON" if self.compact_log else "OFF"
        self.overlay.flash_status(f"Compact log: {mode_text}")
        self.panel.refresh()

    def clear_regions(self) -> None:
        self._selection_epoch += 1
        self.overlay.regions.clear()
        self._last_texts.clear()
        self._last_results.clear()
        self._last_percent_results.clear()
        self._last_frame_signature.clear()
        self._pending_texts.clear()
        self._last_logged_at.clear()
        self.overlay.update()
        self.panel.refresh()

    def _live_tick(self) -> None:
        if not self.live:
            return
        self._drain_live_future()
        if self._live_future is not None:
            return
        force_refresh = self._no_log_ticks >= 6
        hidden_temporarily = False
        if self.overlay.isVisible():
            self.overlay.hide()
            QApplication.processEvents()
            hidden_temporarily = True
        try:
            samples = self._build_live_samples(force_refresh=force_refresh)
        finally:
            if hidden_temporarily:
                self.overlay.show()
                self.overlay.update()
        if not samples:
            self._no_log_ticks += 1
            self._maybe_log_realtime_diagnostic("no_samples")
            return
        self._maybe_dump_debug_samples(samples)
        self._ocr_error_reported = False
        
        fast_mode = self.realtime_mode and (
            (not self.numeric_mode) or self.fast_numeric_realtime
        ) and self._no_log_ticks < 10
        timeout_sec = self._tesseract_timeout_realtime_sec if fast_mode else self._tesseract_timeout_stable_sec
        numeric_mode = self.numeric_mode
        require_percent = self.require_percent
        epoch = self._selection_epoch
        self._live_future = self._ocr_pool.submit(
            self._ocr_batch_worker,
            samples,
            numeric_mode,
            fast_mode,
            timeout_sec,
            require_percent,
            epoch,
        )

    def _build_live_samples(self, force_refresh: bool = False) -> list[dict]:
        if not self.overlay.regions:
            return []
        qt_left, qt_top, qt_right, qt_bottom = self._get_qt_virtual_bounds()
        regions = list(enumerate(self.overlay.regions, start=1))
        total = len(regions)
        if total == 0:
            return []
        budget = self._regions_per_tick_realtime if self.realtime_mode else self._regions_per_tick_stable
        if self.realtime_mode and self.fixed_cadence_logging:
            
            budget = total
        budget = max(1, min(total, budget))
        start = self._region_cursor % total
        chosen_positions = [(start + i) % total for i in range(budget)]
        self._region_cursor = (start + budget) % total

        samples: list[dict] = []
        for pos in chosen_positions:
            idx, region = regions[pos]
            n = region.normalized()
            left = max(qt_left, n.x0)
            top = max(qt_top, n.y0)
            right = min(qt_right, n.x1)
            bottom = min(qt_bottom, n.y1)
            if self.numeric_mode:
                base_w = max(1, right - left)
                base_h = max(1, bottom - top)
                
                if self.require_percent:
                    
                    pad_x = max(6, int(base_w * 0.12))
                    pad_y = max(4, int(base_h * 0.12))
                    right_bias = max(6, int(base_w * 0.12))
                else:
                    pad_x = max(14, int(base_w * 0.25))
                    pad_y = max(6, int(base_h * 0.20))
                    right_bias = max(16, int(base_w * 0.30))
                left = max(qt_left, left - pad_x)
                top = max(qt_top, top - pad_y)
                right = min(qt_right, right + pad_x + right_bias)
                bottom = min(qt_bottom, bottom + pad_y)
            width = max(1, right - left)
            height = max(1, bottom - top)
            if width < 5 or height < 5:
                continue
            img = self._grab_region_qt(left, top, width, height)
            if img is None:
                continue
            sig = self._frame_signature(img)
            if not force_refresh and self._last_frame_signature.get(idx) == sig:
                continue
            samples.append(
                {
                    "idx": idx,
                    "selected": (n.x0, n.y0, n.x1, n.y1),
                    "capture": (left, top, right, bottom),
                    "sig": sig,
                    "img": img,
                }
            )
        return samples

    def _drain_live_future(self) -> None:
        if self._live_future is None or not self._live_future.done():
            return
        future = self._live_future
        self._live_future = None
        try:
            payload = future.result()
        except Exception as exc:
            self._report_ocr_error_once(exc)
            return
        if not isinstance(payload, dict):
            return
        if payload.get("epoch") != self._selection_epoch:
            return
        for msg in payload.get("errors", []):
            ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"[{ts}] OCR error: {msg}", file=sys.stderr)
            self._buffer_log_lines([f"[{ts}] OCR error: {msg}"])
        results = payload.get("results", [])
        if not results:
            self._no_log_ticks += 1
            self._maybe_log_realtime_diagnostic("no_ocr_results")
            return
        self._had_ocr_results_since_start = True
        now = dt.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        lines: list[str] = [f"[{timestamp}] OCR results:"]
        appended = 0
        for item in results:
            idx = int(item["idx"])
            text = str(item["text"])
            if self.numeric_mode and self.require_percent:
                normalized = self.ocr.extract_percent_numeric_tokens(text)
                if not normalized:
                    continue
                else:
                    text = normalized
            if not self.ocr.is_meaningful_text(text, prefer_numeric=self.numeric_mode):
                continue
            if self.numeric_mode and self.realtime_mode:
                
                if not self.ocr.is_plausible_numeric_text(
                    text,
                    min_digits=2,
                    min_abs_value=10.0,
                    allow_percent_below_min=True,
                ):
                    continue
            sig = item.get("sig")
            if isinstance(sig, int):
                self._last_frame_signature[idx] = sig
            prev = self._last_texts.get(idx)
            if prev is not None and self._is_similar_text(prev, text):
                if self._no_log_ticks < 8:
                    continue
            if not self.realtime_mode:
                last_logged_at = self._last_logged_at.get(idx)
                if last_logged_at is not None and prev is not None:
                    elapsed = (now - last_logged_at).total_seconds()
                    if elapsed < 1.5 and self._is_related_text(prev, text):
                        continue
            self._last_texts[idx] = text
            self._last_logged_at[idx] = now
            self._last_results[idx] = {
                "text": text,
                "selected": item["selected"],
                "capture": item["capture"],
                "timestamp": now,
            }
            if self.require_percent:
                self._last_percent_results[idx] = self._last_results[idx]
            sx0, sy0, sx1, sy1 = item["selected"]
            cx0, cy0, cx1, cy1 = item["capture"]
            if not self.fixed_cadence_logging:
                lines.append(
                    f"  Region {idx} selected ({sx0},{sy0})-({sx1},{sy1}) "
                    f"capture ({cx0},{cy0})-({cx1},{cy1}):"
                )
                for ln in text.splitlines():
                    lines.append(f"    {ln}")
                appended += 1
        if not self.fixed_cadence_logging and appended == 0:
            self._no_log_ticks += 1
            self._maybe_log_realtime_diagnostic("filtered_or_duplicate")
            return
        if not self.fixed_cadence_logging:
            self._no_log_ticks = 0
            self._buffer_log_lines(lines)
            self.log_count += 1
            self.last_log_time = timestamp
            self.panel.refresh()

    @staticmethod
    def _ocr_batch_worker(
        samples: list[dict],
        numeric_mode: bool,
        fast_mode: bool,
        timeout_sec: float,
        require_percent: bool,
        epoch: int,
    ) -> dict:
        errors: list[str] = []

        def on_error(exc: Exception) -> None:
            msg = str(exc).strip() or exc.__class__.__name__
            if msg not in errors:
                errors.append(msg)

        engine = OcrEngine(timeout_sec, on_error)
        results: list[dict] = []
        for sample in samples:
            img = sample["img"]
            if numeric_mode:
                if require_percent:
                    text = engine.extract_best_percent_value(
                        img,
                        fast_mode=fast_mode,
                    )
                    if not text and fast_mode:
                        
                        text = engine.extract_best_percent_value(
                            img,
                            fast_mode=False,
                        )
                else:
                    text = engine.extract_best_numeric_value(
                        img,
                        fast_mode=fast_mode,
                        preserve_percent=True,
                        require_percent=False,
                    )
            else:
                text = engine.extract_text_raw(
                    img,
                    prefer_numeric=False,
                    fast_mode=fast_mode,
                )
            if not text:
                continue
            results.append(
                {
                    "idx": sample["idx"],
                    "selected": sample["selected"],
                    "capture": sample["capture"],
                    "sig": sample.get("sig"),
                    "text": text,
                }
            )
        return {"epoch": epoch, "results": results, "errors": errors}

    def _capture_and_log(self, only_changed: bool, show_saved: bool) -> int:
        self._busy = True
        hidden_temporarily = False
        logged_count = 0
        if not self.live and self.overlay.isVisible():
            self.overlay.hide()
            QApplication.processEvents()
            hidden_temporarily = True
        try:
            self._ocr_error_reported = False
            logged_count = self._ocr_and_log(only_changed=only_changed)
            if show_saved and logged_count > 0:
                self.overlay.flash_status("Saved to overlay.log")
        except Exception as exc:
            self._report_ocr_error_once(exc)
            logged_count = 0
        finally:
            if hidden_temporarily:
                self.overlay.show()
                if self.live:
                    self.overlay.update()
                else:
                    self.overlay.fit_to_virtual_screen()
                    self.overlay.raise_()
                    self.overlay.activateWindow()
                    self.overlay.setFocus()
            self._busy = False
        return logged_count

    def _ocr_and_log(self, only_changed: bool) -> int:
        now = dt.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_lines: list[str] = []
        logged_regions = 0

        qt_left, qt_top, qt_right, qt_bottom = self._get_qt_virtual_bounds()
        regions_iter = list(enumerate(self.overlay.regions, start=1))
        for idx, region in regions_iter:
            n = region.normalized()
            left = max(qt_left, n.x0)
            top = max(qt_top, n.y0)
            right = min(qt_right, n.x1)
            bottom = min(qt_bottom, n.y1)
            if self.numeric_mode:
                
                base_w = max(1, right - left)
                base_h = max(1, bottom - top)
                if self.require_percent:
                    pad_x = max(6, int(base_w * 0.12))
                    pad_y = max(4, int(base_h * 0.12))
                    right_bias = max(6, int(base_w * 0.12))
                else:
                    pad_x = max(14, int(base_w * 0.25))
                    pad_y = max(6, int(base_h * 0.20))
                    right_bias = max(16, int(base_w * 0.30))
                left = max(qt_left, left - pad_x)
                top = max(qt_top, top - pad_y)
                right = min(qt_right, right + pad_x + right_bias)
                bottom = min(qt_bottom, bottom + pad_y)
            width = max(1, right - left)
            height = max(1, bottom - top)
            if width < 5 or height < 5:
                continue

            img = self._grab_region_qt(left, top, width, height)
            if img is None:
                continue
            if self.live and self.realtime_mode:
                sig = self._frame_signature(img)
                if self._last_frame_signature.get(idx) == sig:
                    continue
                self._last_frame_signature[idx] = sig

            if self.numeric_mode:
                fast_numeric = self.live and self.realtime_mode
                if self.require_percent:
                    text = self.ocr.extract_best_percent_value(
                        img,
                        fast_mode=fast_numeric,
                    )
                else:
                    text = self.ocr.extract_best_numeric_value(
                        img,
                        fast_mode=fast_numeric,
                        preserve_percent=True,
                        require_percent=False,
                    )
            else:
                text = self.ocr.extract_text_raw(
                    img,
                    prefer_numeric=False,
                    fast_mode=self.live and self.realtime_mode,
                )
            if self.numeric_mode and self.require_percent:
                normalized = self.ocr.extract_percent_numeric_tokens(text)
                if not normalized:
                    continue
                text = normalized
            if not self.ocr.is_meaningful_text(text, prefer_numeric=self.numeric_mode):
                continue
            if self.numeric_mode and self.live and self.realtime_mode:
                if not self.ocr.is_plausible_numeric_text(
                    text,
                    min_digits=2,
                    min_abs_value=10.0,
                    allow_percent_below_min=True,
                ):
                    continue

            canonical = text
            if only_changed:
                prev = self._last_texts.get(idx)
                if prev is not None and self._is_similar_text(prev, canonical):
                    self._pending_texts.pop(idx, None)
                    continue
                
                if not self.realtime_mode:
                    last_logged_at = self._last_logged_at.get(idx)
                    if last_logged_at is not None and prev is not None:
                        elapsed = (now - last_logged_at).total_seconds()
                        if elapsed < 1.5 and self._is_related_text(prev, canonical):
                            continue
                self._last_texts[idx] = canonical
                self._pending_texts.pop(idx, None)
                self._last_logged_at[idx] = now

            if not log_lines:
                log_lines.append(f"[{timestamp}] OCR results:")
            log_lines.append(
                f"  Region {idx} selected ({n.x0},{n.y0})-({n.x1},{n.y1}) "
                f"capture ({left},{top})-({right},{bottom}):"
            )
            for line in text.splitlines():
                log_lines.append(f"    {line}")
            logged_regions += 1
            if not only_changed:
                self._last_logged_at[idx] = now

        if log_lines:
            self._append_log_lines(log_lines)
            self.log_count += 1
            self.last_log_time = timestamp
            self.panel.refresh()
        return logged_regions

    @staticmethod
    def _is_similar_text(a: str, b: str) -> bool:
        if a == b:
            return True
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        return ratio >= 0.90

    @staticmethod
    def _is_related_text(a: str, b: str) -> bool:
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.75:
            return True
        a_tokens = set(a.split())
        b_tokens = set(b.split())
        if not a_tokens or not b_tokens:
            return False
        overlap = len(a_tokens & b_tokens) / max(len(a_tokens), len(b_tokens))
        return overlap >= 0.65

    def _apply_timer_interval(self) -> None:
        interval = self._realtime_interval_ms if self.realtime_mode else self._stable_interval_ms
        self.timer.setInterval(interval)
        self.ocr.timeout_sec = (
            self._tesseract_timeout_realtime_sec if self.realtime_mode else self._tesseract_timeout_stable_sec
        )

    @staticmethod
    def _frame_signature(img: Image.Image) -> int:
        
        probe = img.convert("L").resize((24, 12), Image.Resampling.BILINEAR)
        return hash(probe.tobytes())

    @staticmethod
    def _get_qt_virtual_bounds() -> tuple[int, int, int, int]:
        left = None
        top = None
        right = None
        bottom = None
        for screen in QApplication.screens():
            g = screen.geometry()
            if left is None:
                left = g.left()
                top = g.top()
                right = g.right()
                bottom = g.bottom()
            else:
                left = min(left, g.left())
                top = min(top, g.top())
                right = max(right, g.right())
                bottom = max(bottom, g.bottom())
        if left is None:
            return 0, 0, 1920, 1080
        return left, top, right + 1, bottom + 1

    @staticmethod
    def _grab_region_qt(left: int, top: int, width: int, height: int) -> Image.Image | None:
        center = QPoint(left + max(0, width // 2), top + max(0, height // 2))
        screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
        if screen is None:
            return None
        pixmap = screen.grabWindow(0, left, top, width, height)
        if pixmap.isNull():
            return None
        qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
        bits = qimg.bits()
        data = bytes(bits.asstring(qimg.sizeInBytes()))
        return Image.frombytes("RGB", (qimg.width(), qimg.height()), data)

    def _report_ocr_error_once(self, exc: Exception) -> None:
        if self._ocr_error_reported:
            return
        self._ocr_error_reported = True
        msg = str(exc).strip() or exc.__class__.__name__
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        print(f"[{ts}] OCR error: {msg}", file=sys.stderr)
        self._buffer_log_lines([f"[{ts}] OCR error: {msg}"])
        traceback.print_exception(exc.__class__, exc, exc.__traceback__, file=sys.stderr)

    def _buffer_log_lines(self, lines: list[str]) -> None:
        if not lines:
            return
        self._log_buffer.extend(lines)

    def _flush_log_buffer(self) -> None:
        if not self._log_buffer:
            return
        lines = self._log_buffer
        self._log_buffer = []
        try:
            self._append_log_lines(lines)
        except Exception as exc:
            self._report_ocr_error_once(exc)

    def _append_log_lines(self, lines: list[str]) -> None:
        self._write_log_lines(lines, overwrite=False)

    def _write_log_lines(self, lines: list[str], overwrite: bool) -> None:
        
        project_root = get_project_root()
        log_path = project_root / self._DEFAULT_LOG_NAME
        backup_path = project_root / f"{self._DEFAULT_LOG_NAME}.1"
        try:
            safe_lines = [str(line).replace("\x00", "") for line in lines]
            if overwrite:
                with log_path.open("w", encoding="utf-8", errors="replace") as f:
                    f.write("\n".join(safe_lines) + "\n")
                return
            if log_path.exists() and log_path.stat().st_size >= self._MAX_LOG_BYTES:
                try:
                    if backup_path.exists():
                        backup_path.unlink()
                except OSError:
                    pass
                try:
                    log_path.replace(backup_path)
                except OSError:
                    pass
            with log_path.open("a", encoding="utf-8", errors="replace") as f:
                f.write("\n".join(safe_lines) + "\n")
        except Exception as exc:
            self._report_ocr_error_once(exc)

    def _emit_start_log(self) -> None:
        if not self.live:
            return
        if not self.overlay.regions:
            return
        now = dt.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        lines: list[str] = [f"[{timestamp}] OCR results:"]
        for idx, region in enumerate(self.overlay.regions, start=1):
            n = region.normalized()
            lines.append(
                f"  Region {idx} selected ({n.x0},{n.y0})-({n.x1},{n.y1}) capture (pending):"
            )
            lines.append("    (pending)")
        if self.compact_log:
            self._write_log_lines(lines, overwrite=True)
        else:
            self._buffer_log_lines(lines)
        self.log_count += 1
        self.last_log_time = timestamp
        self.panel.refresh()

    def _emit_fixed_log_tick(self) -> None:
        if not self.live or not self.fixed_cadence_logging:
            return
        now = dt.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        lines: list[str] = [f"[{timestamp}] OCR results:"]
        source = self._last_percent_results if self.require_percent else self._last_results
        if source:
            for idx in sorted(source.keys()):
                item = source[idx]
                text = str(item.get("text", ""))
                if not text:
                    continue
                sx0, sy0, sx1, sy1 = item.get("selected", (0, 0, 0, 0))
                cx0, cy0, cx1, cy1 = item.get("capture", (0, 0, 0, 0))
                lines.append(
                    f"  Region {idx} selected ({sx0},{sy0})-({sx1},{sy1}) "
                    f"capture ({cx0},{cy0})-({cx1},{cy1}):"
                )
                for ln in text.splitlines():
                    lines.append(f"    {ln}")
        else:
            return
        if self.compact_log:
            self._write_log_lines(lines, overwrite=True)
        else:
            self._buffer_log_lines(lines)
        self.log_count += 1
        self.last_log_time = timestamp
        self.panel.refresh()

    def _emit_3s_log_if_needed(self) -> None:
        if not self.live:
            return
        if self._had_ocr_results_since_start:
            return
        now = dt.datetime.now()
        if self._live_started_at is not None:
            elapsed = (now - self._live_started_at).total_seconds()
            if elapsed < 3.0:
                QTimer.singleShot(3000, self._emit_3s_log_if_needed)
                return
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        lines: list[str] = [f"[{timestamp}] OCR results:"]
        for idx, region in enumerate(self.overlay.regions, start=1):
            n = region.normalized()
            lines.append(
                f"  Region {idx} selected ({n.x0},{n.y0})-({n.x1},{n.y1}) capture (pending):"
            )
            lines.append("    (pending, 3s timeout)")
        if self.compact_log:
            self._write_log_lines(lines, overwrite=True)
        else:
            self._buffer_log_lines(lines)
        self.log_count += 1
        self.last_log_time = timestamp
        self.panel.refresh()

    def _maybe_log_realtime_diagnostic(self, reason: str) -> None:
        if not self.live or not self.realtime_mode:
            return
        if self._no_log_ticks not in (10, 30, 60):
            return
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        mode = "Realtime" if self.realtime_mode else "Stable"
        lines = [
            f"[{ts}] Live diagnostic: reason={reason} no_log_ticks={self._no_log_ticks}",
            f"  mode={mode} numeric_mode={self.numeric_mode} regions={len(self.overlay.regions)}",
        ]
        self._buffer_log_lines(lines)

    def _maybe_dump_debug_samples(self, samples: list[dict]) -> None:
        if not self.live or not self.realtime_mode:
            return
        if self._no_log_ticks not in (10, 30, 60):
            return
        if self._last_debug_dump_ticks == self._no_log_ticks and self._last_debug_epoch == self._selection_epoch:
            return
        if not samples:
            return
        try:
            debug_dir = get_project_root() / "debug_captures"
            debug_dir.mkdir(parents=True, exist_ok=True)
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            for sample in samples:
                idx = sample.get("idx")
                img = sample.get("img")
                if not isinstance(img, Image.Image):
                    continue
                path = debug_dir / f"{ts}_region{idx}.png"
                img.save(path)
            self._last_debug_dump_ticks = self._no_log_ticks
            self._last_debug_epoch = self._selection_epoch
        except Exception as exc:
            self._report_ocr_error_once(exc)

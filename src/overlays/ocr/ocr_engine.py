import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageStat
from rapidocr import RapidOCR


class OcrEngine:
    def __init__(self, timeout_sec: float, on_error) -> None:
        self.timeout_sec = timeout_sec
        self.on_error = on_error

    @staticmethod
    @lru_cache(maxsize=1)
    def _engine() -> RapidOCR:
        return RapidOCR()

    def _rapidocr_rec(self, img: Image.Image) -> list[tuple[str, float]]:
        engine = self._engine()
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        try:
            # Use full detection+recognition for robustness on UI text regions.
            result = engine(arr)
        except Exception as exc:
            self.on_error(exc)
            return []
        if result is None:
            return []
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        if txts is None and isinstance(result, (list, tuple)) and len(result) >= 1:
            txts = result[0]
            if len(result) >= 2:
                scores = result[1]
        if txts is None:
            return []
        if isinstance(txts, str):
            txts = (txts,)
        if scores is None:
            scores = [0.0] * len(txts)
        pairs: list[tuple[str, float]] = []
        for i, text in enumerate(txts):
            if not text:
                continue
            score = 0.0
            if isinstance(scores, (list, tuple)) and i < len(scores):
                try:
                    score = float(scores[i])
                except (TypeError, ValueError):
                    score = 0.0
            pairs.append((str(text), score))
        return pairs

    def _rapidocr_rec_only(self, img: Image.Image) -> list[tuple[str, float]]:
        engine = self._engine()
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        try:
            result = engine(arr, use_det=False, use_cls=False, use_rec=True)
        except Exception as exc:
            self.on_error(exc)
            return []
        if result is None:
            return []
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        if txts is None and isinstance(result, (list, tuple)) and len(result) >= 1:
            txts = result[0]
            if len(result) >= 2:
                scores = result[1]
        if txts is None:
            return []
        if isinstance(txts, str):
            txts = (txts,)
        if scores is None:
            scores = [0.0] * len(txts)
        pairs: list[tuple[str, float]] = []
        for i, text in enumerate(txts):
            if not text:
                continue
            score = 0.0
            if isinstance(scores, (list, tuple)) and i < len(scores):
                try:
                    score = float(scores[i])
                except (TypeError, ValueError):
                    score = 0.0
            pairs.append((str(text), score))
        return pairs

    def _candidate_texts(self, img: Image.Image, fast_mode: bool) -> list[str]:
        return [text for text, _score in self._candidate_texts_with_scores(img, fast_mode=fast_mode)]

    def _candidate_texts_with_scores(self, img: Image.Image, fast_mode: bool) -> list[tuple[str, float]]:
        rgb = img.convert("RGB")
        gray = self._prep_grayscale(img)
        min_dim = min(img.width, img.height)
        if min_dim < 35:
            scale = 6
        elif min_dim < 50:
            scale = 5
        elif min_dim < 70:
            scale = 4
        else:
            scale = 2 if (img.width < 260 or img.height < 120) else 1
        if not fast_mode:
            scale = max(scale, 2)
        upscaled_rgb = rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.LANCZOS)
        upscaled = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.LANCZOS)
        cleaned = ImageOps.autocontrast(upscaled).filter(ImageFilter.MedianFilter(size=3))
        sharpened = cleaned.filter(ImageFilter.SHARPEN)
        binary = sharpened.point(lambda p: 255 if p > 155 else 0)
        binary_soft = sharpened.point(lambda p: 255 if p > 140 else 0)
        binary_hard = sharpened.point(lambda p: 255 if p > 170 else 0)
        binary_otsu = self._otsu_binarize(sharpened)

        variants: list[Image.Image] = [upscaled_rgb, cleaned, binary, binary_soft, binary_hard, binary_otsu]
        if not fast_mode:
            variants.append(sharpened)

        # If the background is dark, try inverted color as well.
        try:
            mean = ImageStat.Stat(gray).mean[0]
        except Exception:
            mean = 255
        if mean < 128:
            variants.insert(1, ImageOps.invert(upscaled_rgb))

        texts: list[tuple[str, float]] = []
        for variant in variants:
            pairs = self._rapidocr_rec(variant)
            if pairs:
                combined = " ".join(text for text, _ in pairs).strip()
                score = max((s for _t, s in pairs), default=0.0)
                if combined:
                    texts.append((combined, score))
            # Rec-only can help on tight crops.
            rec_pairs = self._rapidocr_rec_only(variant)
            if rec_pairs:
                combined = " ".join(text for text, _ in rec_pairs).strip()
                score = max((s for _t, s in rec_pairs), default=0.0)
                if combined:
                    texts.append((combined, score))
        return texts

    def extract_text_raw(
        self,
        img: Image.Image,
        prefer_numeric: bool = False,
        fast_mode: bool = False,
    ) -> str:
        candidates = self._candidate_texts(img, fast_mode=fast_mode)
        if not candidates and fast_mode:
            # Retry with the slower pass for tiny/difficult regions.
            candidates = self._candidate_texts(img, fast_mode=False)
        if not candidates:
            return ""
        if prefer_numeric:
            best = ""
            best_score = -1
            for text in candidates:
                digits = sum(ch.isdigit() for ch in text)
                score = digits * 10 + len(text)
                if score > best_score:
                    best = text
                    best_score = score
            return best
        return max(candidates, key=len)

    def extract_percent_values(self, img: Image.Image, fast_mode: bool = False) -> str:
        candidates = self._candidate_texts(img, fast_mode=fast_mode)
        ordered: list[str] = []
        seen: set[str] = set()
        for raw in candidates:
            tokens = self.extract_percent_numeric_tokens(raw).split()
            for token in tokens:
                if token not in seen:
                    seen.add(token)
                    ordered.append(token)
        return " ".join(ordered)

    def extract_best_numeric_value(
        self,
        img: Image.Image,
        fast_mode: bool = False,
        preserve_percent: bool = False,
        require_percent: bool = False,
    ) -> str:
        if require_percent:
            percent_values = self.extract_percent_values(img, fast_mode=fast_mode)
            if percent_values:
                pct_tokens = [t.replace("%", "") for t in percent_values.split() if t]
                chosen_pct = self._choose_best_percent_numeric(pct_tokens)
                if chosen_pct:
                    return f"{chosen_pct}%" if preserve_percent else chosen_pct
            return ""

        candidates = self._candidate_texts(img, fast_mode=fast_mode)
        best = ""
        best_score = -1
        percent_candidates: list[str] = []
        for raw in candidates:
            pct_tokens = self.extract_percent_numeric_tokens(raw).split()
            if pct_tokens:
                percent_candidates.extend(pct_tokens)
            numeric_tokens = self.extract_numeric_tokens(raw).split()
            for tok in numeric_tokens:
                digits = sum(ch.isdigit() for ch in tok)
                if digits < 2:
                    continue
                score = digits * 10 + len(tok)
                if "." in tok:
                    score += 20
                try:
                    val = float(tok)
                    if 0.0 <= val <= 100.0:
                        score += 40
                except ValueError:
                    pass
                if score > best_score:
                    best = tok
                    best_score = score

        if preserve_percent and percent_candidates:
            pct_numeric = [t.replace("%", "") for t in percent_candidates if t]
            chosen = self._choose_best_percent_numeric(pct_numeric)
            if chosen:
                return f"{chosen}%"
        return best

    def extract_best_percent_value(
        self,
        img: Image.Image,
        fast_mode: bool = False,
    ) -> str:
        if fast_mode and self._is_small_region(img):
            fast = self._extract_percent_rec_only(img)
            if fast:
                return fast
        # Score percent candidates by OCR confidence and numeric heuristics.
        scored = self._collect_percent_candidates(img, fast_mode=fast_mode)
        if scored:
            return self._choose_best_percent_scored(scored)
        # If the region is busy/large, try tiled OCR to isolate percent tokens.
        tiled = self._extract_percent_tiled(img)
        if tiled:
            return tiled
        # Fallback: if we see numeric text in a small region, assume it's percent.
        raw = self.extract_text_raw(img, prefer_numeric=True, fast_mode=fast_mode)
        numeric = self.extract_numeric_tokens(raw).split()
        if numeric and self._is_small_region(img):
            return f"{numeric[0]}%"
        return ""

    def _collect_percent_candidates(self, img: Image.Image, fast_mode: bool) -> list[tuple[str, float]]:
        candidates: list[tuple[str, float]] = []
        texts = self._candidate_texts_with_scores(img, fast_mode=fast_mode)
        saw_percent_hint = False
        for raw, score in texts:
            if re.search(r"(%|o/o|0/0|/o|\u00B0)", raw, flags=re.IGNORECASE):
                saw_percent_hint = True
            pct_tokens = self.extract_percent_numeric_tokens(raw).split()
            for token in pct_tokens:
                candidates.append((token, score))
        if candidates:
            return candidates
        if saw_percent_hint:
            # No explicit percent token; attach % to the best numeric token.
            numeric = self.extract_numeric_tokens(" ".join(t for t, _ in texts)).split()
            if numeric:
                candidates.append((f"{numeric[0]}%", 0.0))
        return candidates

    @staticmethod
    def _choose_best_percent_scored(candidates: list[tuple[str, float]]) -> str:
        if not candidates:
            return ""
        def score_item(item: tuple[str, float]) -> tuple[float, int, int, int, int]:
            token, ocr_score = item
            digits = sum(ch.isdigit() for ch in token)
            has_decimal = 1 if "." in token else 0
            non_zero_decimal = 0
            if "." in token:
                frac = token.split(".", 1)[1]
                non_zero_decimal = 1 if any(ch.isdigit() and ch != "0" for ch in frac) else 0
            in_percent_range = 0
            try:
                value = float(token.replace("%", ""))
                in_percent_range = 1 if 0.0 <= value <= 100.0 else 0
            except ValueError:
                pass
            return (ocr_score, in_percent_range, non_zero_decimal, has_decimal, digits + len(token))
        best = max(candidates, key=score_item)
        token = best[0]
        return token if token.endswith("%") else f"{token}%"

    def _extract_percent_rec_only(self, img: Image.Image) -> str:
        gray = self._prep_grayscale(img)
        scale = 2 if (img.width < 260 or img.height < 120) else 1
        upscaled = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.LANCZOS)
        cleaned = ImageOps.autocontrast(upscaled).filter(ImageFilter.MedianFilter(size=3))
        sharpened = cleaned.filter(ImageFilter.SHARPEN)
        binary = sharpened.point(lambda p: 255 if p > 155 else 0)
        for variant in (cleaned, binary):
            pairs = self._rapidocr_rec_only(variant)
            if not pairs:
                continue
            combined = " ".join(text for text, _ in pairs).strip()
            tokens = self.extract_percent_numeric_tokens(combined).split()
            if tokens:
                pct_numeric = [t.replace("%", "") for t in tokens if t]
                chosen = self._choose_best_percent_numeric(pct_numeric)
                if chosen:
                    return f"{chosen}%"
        return ""

    def _extract_percent_tiled(self, img: Image.Image) -> str:
        # Split large regions into smaller tiles to reduce noise.
        if img.width * img.height < 80000:
            return ""
        tokens: list[str] = []
        for tile in self._iter_tiles(img, tile_w=180, tile_h=110, overlap=30):
            vals = self.extract_percent_values(tile, fast_mode=False)
            if vals:
                tokens.extend(vals.split())
        if not tokens:
            # Try horizontal band scan for dense text blocks.
            tokens = self._extract_percent_lines(img)
        if not tokens:
            return ""
        pct_numeric = [t.replace("%", "") for t in tokens if t]
        chosen = self._choose_best_percent_numeric(pct_numeric)
        if not chosen:
            return ""
        return f"{chosen}%"

    @staticmethod
    def _iter_tiles(img: Image.Image, tile_w: int, tile_h: int, overlap: int) -> list[Image.Image]:
        tiles: list[Image.Image] = []
        step_x = max(1, tile_w - overlap)
        step_y = max(1, tile_h - overlap)
        for y in range(0, max(1, img.height - 1), step_y):
            for x in range(0, max(1, img.width - 1), step_x):
                x1 = min(img.width, x + tile_w)
                y1 = min(img.height, y + tile_h)
                tiles.append(img.crop((x, y, x1, y1)))
            if y + tile_h >= img.height:
                break
        return tiles

    def _extract_percent_lines(self, img: Image.Image) -> list[str]:
        if img.height < 40:
            return []
        bands = 6 if img.height > 140 else 4
        band_h = max(20, img.height // bands)
        tokens: list[str] = []
        y = 0
        while y < img.height:
            y1 = min(img.height, y + band_h)
            crop = img.crop((0, y, img.width, y1))
            vals = self.extract_percent_values(crop, fast_mode=False)
            if vals:
                tokens.extend(vals.split())
            if y1 >= img.height:
                break
            y += max(10, band_h - 6)
        return tokens

    @staticmethod
    def is_meaningful_text(text: str, prefer_numeric: bool = False) -> bool:
        if not text:
            return False
        if prefer_numeric:
            return bool(re.search(r"\d", text))
        alnum_count = sum(ch.isalnum() for ch in text)
        if alnum_count < 1:
            return False
        words = re.findall(r"[A-Za-z0-9_./:-]{1,}", text)
        return len(words) >= 1

    @staticmethod
    def extract_percent_numeric_tokens(text: str) -> str:
        if not text:
            return ""
        normalized_text = (
            text.replace("\uFF05", "%")
            .replace("\uFE6A", "%")
            .replace("\u066A", "%")
        )
        normalized_text = re.sub(r"(\d)\s*([.,])\s*(\d)", r"\1\2\3", normalized_text)
        normalized_text = re.sub(
            r"\b(\d{1,4})\s+(\d{1,2})(\s*(?:%|o/o|0/0|\u00B0/o|/o|\u00B0))",
            r"\1.\2\3",
            normalized_text,
        )
        tokens = re.findall(
            r"[-+]?\d+(?:[.,]\d+)?\s*(?:%|o/o|0/0|\u00B0/o|/o|\u00B0)",
            normalized_text,
            flags=re.IGNORECASE,
        )
        if not tokens:
            return ""
        normalized: list[str] = []
        for token in tokens:
            value = re.sub(r"\s+", "", token).replace(",", ".")
            value = re.sub(r"(o/o|0/0|\u00B0/o|/o|\u00B0)$", "%", value, flags=re.IGNORECASE)
            if not value.endswith("%"):  # pragma: no cover - defensive
                value += "%"
            normalized.append(value)
        return " ".join(normalized)

    @staticmethod
    def extract_numeric_tokens(text: str) -> str:
        if not text:
            return ""
        tokens = re.findall(r"[-+]?\d+(?:[.,]\d+)?", text)
        if not tokens:
            return ""
        normalized = [t.replace(",", ".") for t in tokens]
        rebuilt: list[str] = []
        i = 0
        while i < len(normalized):
            cur = normalized[i]
            if i + 1 < len(normalized):
                nxt = normalized[i + 1]
                if "." not in cur and 1 <= len(nxt) <= 2 and len(cur) >= 1:
                    rebuilt.append(f"{cur}.{nxt}")
                    i += 2
                    continue
            rebuilt.append(cur)
            i += 1
        return " ".join(rebuilt)

    @staticmethod
    def is_plausible_numeric_text(
        text: str,
        min_digits: int = 2,
        min_abs_value: float | None = None,
        allow_percent_below_min: bool = True,
    ) -> bool:
        if not text:
            return False
        pct_tokens = OcrEngine.extract_percent_numeric_tokens(text).split()
        for token in pct_tokens:
            digits = sum(ch.isdigit() for ch in token)
            if digits < min_digits:
                continue
            if min_abs_value is None or allow_percent_below_min:
                return True
            try:
                value = float(token.replace("%", ""))
            except ValueError:
                return True
            if abs(value) >= min_abs_value:
                return True
        numeric_tokens = OcrEngine.extract_numeric_tokens(text).split()
        for token in numeric_tokens:
            digits = sum(ch.isdigit() for ch in token)
            if digits < min_digits:
                continue
            if min_abs_value is None:
                return True
            try:
                value = float(token)
            except ValueError:
                return True
            if abs(value) >= min_abs_value:
                return True
        return False

    @staticmethod
    def _choose_best_percent_numeric(candidates: list[str]) -> str:
        if not candidates:
            return ""

        freq: dict[str, int] = {}
        for token in candidates:
            if not token:
                continue
            freq[token] = freq.get(token, 0) + 1
        if not freq:
            return ""

        def score(token: str) -> tuple[int, int, int, int, int]:
            repeats = freq.get(token, 1)
            digits = sum(ch.isdigit() for ch in token)
            has_decimal = 1 if "." in token else 0
            non_zero_decimal = 0
            if "." in token:
                frac = token.split(".", 1)[1]
                non_zero_decimal = 1 if any(ch.isdigit() and ch != "0" for ch in frac) else 0
            in_percent_range = 0
            try:
                value = float(token)
                in_percent_range = 1 if 0.0 <= value <= 100.0 else 0
            except ValueError:
                pass
            return (repeats, in_percent_range, non_zero_decimal, has_decimal, digits + len(token))

        return max(freq.keys(), key=score)

    @staticmethod
    def _prep_grayscale(img: Image.Image) -> Image.Image:
        gray = ImageOps.grayscale(img)
        try:
            mean = ImageStat.Stat(gray).mean[0]
        except Exception:
            mean = 255
        if mean < 128:
            gray = ImageOps.invert(gray)
        return gray

    @staticmethod
    def _otsu_binarize(img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
        total = arr.size
        if total == 0:
            return img
        sum_total = np.dot(np.arange(256), hist)
        sum_b = 0.0
        w_b = 0.0
        max_var = -1.0
        threshold = 128
        for t in range(256):
            w_b += hist[t]
            if w_b == 0:
                continue
            w_f = total - w_b
            if w_f == 0:
                break
            sum_b += t * hist[t]
            m_b = sum_b / w_b
            m_f = (sum_total - sum_b) / w_f
            var_between = w_b * w_f * (m_b - m_f) ** 2
            if var_between > max_var:
                max_var = var_between
                threshold = t
        bin_arr = (arr > threshold).astype(np.uint8) * 255
        return Image.fromarray(bin_arr, mode="L")

    @staticmethod
    def _is_small_region(img: Image.Image) -> bool:
        return (img.width * img.height) <= 60000 and img.width <= 400 and img.height <= 200

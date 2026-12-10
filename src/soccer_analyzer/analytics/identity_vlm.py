"""Progressive 3-round Qwen2.5-VL-3B identity resolver (gloves + jersey # + bib color) & SigLIP embedder."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Iterable, Protocol

import cv2
import numpy as np

from ..match_pipeline.appearance import CropObservation, select_stratified_crops
from ..match_pipeline.schema import PitchGeometry, PlayerTrack


MULTI_IMAGE_IDENTITY_PROMPT = (
    "These images show the SAME soccer player at different moments in the match. "
    "Look closely at their hands (for goalkeeper gloves), their jersey/bib number, and their bib/shirt color. "
    "Respond ONLY with a compact JSON object with keys: "
    "\"wearing_gloves\" (boolean: true ONLY if goalkeeper gloves are clearly visible on their hands in at least one image), "
    "\"jersey_number\" (string of 1-2 digits from 1 to 99, or null if not clearly readable in any image), "
    "\"bib_color\" (short lowercase color name like \"light blue\", \"red\", \"white\", \"yellow\", or null)."
)


@dataclass(frozen=True)
class VLMIdentityAnswer:
    wearing_gloves: bool = False
    jersey_number: str | None = None
    bib_color: str | None = None
    raw_text: str = ""


class IdentityVLMBackend(Protocol):
    """Protocol for any multi-image VLM backend (real Qwen2.5-VL or deterministic test double)."""

    def query_player(self, track_id: int, crops: list[Any]) -> VLMIdentityAnswer:
        ...


def normalize_jersey_number(raw: Any) -> str | None:
    """Validate and normalize a VLM jersey number into ``'1'..'99'`` or ``None``."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("null", "none", "unknown", "n/a"):
        return None
    digits = re.findall(r"\d+", s)
    if not digits:
        return None
    val = int(digits[0][:2])
    if val <= 0 or val > 99:
        return None
    return str(val)


def normalize_bib_color(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("null", "none", "unknown", "n/a"):
        return None
    return s


def parse_vlm_identity_json(raw_text: str) -> VLMIdentityAnswer:
    """Parse a Qwen2.5-VL JSON response robustly even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return VLMIdentityAnswer(raw_text=raw_text)
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return VLMIdentityAnswer(raw_text=raw_text)
    return VLMIdentityAnswer(
        wearing_gloves=bool(data.get("wearing_gloves", False)),
        jersey_number=normalize_jersey_number(data.get("jersey_number")),
        bib_color=normalize_bib_color(data.get("bib_color")),
        raw_text=raw_text,
    )


@dataclass
class ResolutionAudit:
    rounds_run: int = 0
    total_queries: int = 0
    queries_per_round: list[int] = field(default_factory=list)
    locked_tracks: set[int] = field(default_factory=set)
    queried_frames_by_track: dict[int, list[int]] = field(default_factory=dict)


class ProgressiveIdentityResolver:
    """Progressive multi-round identity resolver that never re-queries locked players.

    - Round 1: Queries all active players with ``crops_per_round`` temporally stratified crops.
      Players with resolved ``bib_color`` and ``jersey_number`` (and not needed for a missing GK)
      are locked and skipped in subsequent rounds.
    - Round 2..``max_rounds``: Queries ONLY unresolved players (missing ``jersey_number`` or
      ``bib_color``) AND top goal-side GK candidates for any goal side where no player has
      ``wearing_gloves == True`` yet (prioritizing ball-near-goal action frames!).
    """

    def __init__(
        self,
        backend: IdentityVLMBackend,
        *,
        max_rounds: int = 3,
        crops_per_round: int = 4,
        min_frame_gap: int = 25,
        gk_candidates_per_side: int = 3,
    ):
        self.backend = backend
        self.max_rounds = max_rounds
        self.crops_per_round = crops_per_round
        self.min_frame_gap = min_frame_gap
        self.gk_candidates_per_side = gk_candidates_per_side

    def _goal_side_candidates(
        self,
        players: dict[int, PlayerTrack],
        pitch: PitchGeometry,
    ) -> tuple[set[int], set[int]]:
        """Return top-K closest tracks to left goal and right goal."""
        left_scores: list[tuple[float, int]] = []
        right_scores: list[tuple[float, int]] = []
        lg_x, lg_y = pitch.left_goal.x_mean, pitch.left_goal.y_center
        rg_x, rg_y = pitch.right_goal.x_mean, pitch.right_goal.y_center
        for gid, tr in players.items():
            if not tr.frames:
                continue
            arr = np.asarray(tr.frames, dtype=float)
            d_left = float(np.mean(np.hypot(arr[:, 2] - lg_x, arr[:, 3] - lg_y)))
            d_right = float(np.mean(np.hypot(arr[:, 2] - rg_x, arr[:, 3] - rg_y)))
            if d_left <= 14.0:
                left_scores.append((d_left, gid))
            if d_right <= 14.0:
                right_scores.append((d_right, gid))
        left_scores.sort()
        right_scores.sort()
        left_ids = {gid for _, gid in left_scores[: self.gk_candidates_per_side]}
        right_ids = {gid for _, gid in right_scores[: self.gk_candidates_per_side]}
        return left_ids, right_ids

    def resolve(
        self,
        players: dict[int, PlayerTrack],
        observations_by_track: dict[int, list[CropObservation]],
        load_crop: Callable[[CropObservation], Any],
        pitch: PitchGeometry,
    ) -> ResolutionAudit:
        """Run up to ``max_rounds`` progressive VLM rounds and populate ``players`` in-place."""
        audit = ResolutionAudit()
        used_frames: dict[int, set[int]] = {gid: set() for gid in players}
        color_votes: dict[int, Counter[str]] = {gid: Counter() for gid in players}
        num_votes: dict[int, Counter[str]] = {gid: Counter() for gid in players}
        left_cands, right_cands = self._goal_side_candidates(players, pitch)

        for round_idx in range(1, self.max_rounds + 1):
            has_left_gk = any(players[gid].glove_votes > 0 for gid in left_cands if gid in players)
            has_right_gk = any(players[gid].glove_votes > 0 for gid in right_cands if gid in players)

            to_query: list[tuple[int, bool]] = []
            for gid in sorted(players.keys()):
                tr = players[gid]
                if not observations_by_track.get(gid):
                    continue
                if round_idx == 1:
                    to_query.append((gid, False))
                    continue

                needs_gk_check = (
                    (not has_left_gk and gid in left_cands)
                    or (not has_right_gk and gid in right_cands)
                )
                if gid in audit.locked_tracks and not needs_gk_check:
                    continue
                needs_info = tr.jersey_number is None or tr.bib_color is None
                if needs_info or needs_gk_check:
                    to_query.append((gid, needs_gk_check))

            if not to_query:
                break

            round_queries = 0
            for gid, prefer_goal_action in to_query:
                selected = select_stratified_crops(
                    observations_by_track[gid],
                    num_crops=self.crops_per_round,
                    exclude_frames=used_frames[gid],
                    min_frame_gap=self.min_frame_gap,
                    prefer_goal_action=prefer_goal_action,
                )
                if not selected:
                    continue
                crops = [load_crop(obs) for obs in selected]
                crops = [c for c in crops if c is not None]
                if not crops:
                    continue

                for obs in selected:
                    used_frames[gid].add(obs.frame_idx)
                    audit.queried_frames_by_track.setdefault(gid, []).append(obs.frame_idx)

                ans = self.backend.query_player(gid, crops)
                round_queries += 1
                audit.total_queries += 1

                tr = players[gid]
                if ans.wearing_gloves:
                    tr.glove_votes += 1
                if ans.bib_color:
                    color_votes[gid][ans.bib_color] += 1
                    tr.bib_color = color_votes[gid].most_common(1)[0][0]
                if ans.jersey_number:
                    num_votes[gid][ans.jersey_number] += 1
                    tr.jersey_number = num_votes[gid].most_common(1)[0][0]

                if tr.jersey_number is not None and tr.bib_color is not None:
                    audit.locked_tracks.add(gid)

            if round_queries == 0:
                break
            audit.rounds_run = round_idx
            audit.queries_per_round.append(round_queries)

        # Enforce unique jersey numbers within the same bib_color/team
        self._deduplicate_jersey_numbers(players, num_votes)
        for gid, tr in players.items():
            if tr.jersey_number:
                tr.label = f"#{tr.jersey_number}"
        return audit

    @staticmethod
    def _deduplicate_jersey_numbers(
        players: dict[int, PlayerTrack],
        num_votes: dict[int, Counter[str]],
    ) -> None:
        """Ensure two players on the same team/bib_color do not share the same jersey number."""
        claims: list[tuple[int, int, int, str, str]] = []
        for gid, tr in players.items():
            if not tr.jersey_number:
                continue
            group = tr.team_id if tr.team_id in ("team_a", "team_b") else (tr.bib_color or "unknown")
            votes = num_votes.get(gid, Counter()).get(tr.jersey_number, 1)
            claims.append((votes, len(tr.frames), gid, group, tr.jersey_number))

        claims.sort(key=lambda item: (item[0], item[1]), reverse=True)
        taken: set[tuple[str, str]] = set()
        for _votes, _dur, gid, group, num in claims:
            if group == "unknown":
                continue
            key = (group, num)
            if key in taken:
                players[gid].jersey_number = None
            else:
                taken.add(key)


class QwenIdentityBackend:
    """Lazy-loaded Qwen2.5-VL-3B-Instruct multi-image backend (`use_kernels=False`)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        *,
        max_new_tokens: int = 64,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            use_kernels=False,
        ).eval()

    def query_player(self, track_id: int, crops: list[np.ndarray]) -> VLMIdentityAnswer:
        import torch
        from PIL import Image

        pil_images = [
            Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) if isinstance(c, np.ndarray) else c
            for c in crops
        ]
        content = [{"type": "image", "image": im} for im in pil_images]
        content.append({"type": "text", "text": MULTI_IMAGE_IDENTITY_PROMPT})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=pil_images, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            gen_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        return parse_vlm_identity_json(out_text)


class SiglipTorsoEmbedder:
    """Lazy-loaded batched SigLIP embedder & zero-shot team classifier on tight torso crops."""

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        *,
        device: str = "cuda",
        batch_size: int = 32,
    ):
        import torch
        from transformers import AutoProcessor, SiglipModel

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = SiglipModel.from_pretrained(model_name).eval().to(self.device)

    def embed_batch(self, crops_bgr: Iterable[np.ndarray]) -> np.ndarray:
        import torch
        from PIL import Image

        crops = list(crops_bgr)
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        embs: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(crops), self.batch_size):
                chunk = [
                    Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) if isinstance(c, np.ndarray) else c
                    for c in crops[i:i + self.batch_size]
                ]
                inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
                feat = self.model.get_image_features(**inputs)
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output
                feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                embs.append(feat.cpu().numpy().astype(np.float32))
        return np.vstack(embs)

    def embed_and_zero_shot_teams(
        self,
        crops_by_track: dict[int, list[np.ndarray]],
        color_a: str,
        color_b: str,
    ) -> tuple[dict[int, list[float]], dict[int, tuple[float, float]]]:
        """Return ``(mean_embedding_by_track, (prob_team_a, prob_team_b)_by_track)`` in one pass."""
        import torch
        from PIL import Image

        prompts = [
            f"a {color_a} soccer jersey bib",
            f"a {color_b} soccer jersey bib",
        ]
        embs_out: dict[int, list[float]] = {}
        probs_out: dict[int, tuple[float, float]] = {}
        with torch.inference_mode():
            for gid, crops in crops_by_track.items():
                if not crops:
                    continue
                pils = [
                    Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) if isinstance(c, np.ndarray) else c
                    for c in crops
                ]
                inputs = self.processor(
                    text=prompts, images=pils, padding="max_length", return_tensors="pt"
                ).to(self.device)
                out = self.model(**inputs)
                e = out.image_embeds
                e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                mean_e = e.mean(dim=0)
                mean_e = mean_e / mean_e.norm().clamp_min(1e-6)
                embs_out[gid] = mean_e.cpu().numpy().astype(np.float32).tolist()
                probs = torch.softmax(out.logits_per_image, dim=-1).mean(dim=0).cpu().tolist()
                probs_out[gid] = (float(probs[0]), float(probs[1]))
        return embs_out, probs_out

    def score_crops_zero_shot(
        self,
        crops_with_frames_by_track: dict[int, list[tuple[int, np.ndarray]]],
        color_a: str,
        color_b: str,
    ) -> tuple[dict[int, list[tuple[int, float, np.ndarray]]], dict[int, tuple[float, float]]]:
        """Score every crop individually with SigLIP zero-shot for temporal ID-swap detection.

        Returns:
            - ``per_crop_by_track[gid] = [(frame_idx, prob_team_a, unit_emb), ...]``
            - ``mean_probs_by_track[gid] = (mean_prob_a, mean_prob_b)``
        """
        import torch
        from PIL import Image

        prompts = [
            f"a {color_a} soccer jersey bib",
            f"a {color_b} soccer jersey bib",
        ]
        per_crop: dict[int, list[tuple[int, float, np.ndarray]]] = {}
        mean_probs: dict[int, tuple[float, float]] = {}
        with torch.inference_mode():
            for gid, items in crops_with_frames_by_track.items():
                if not items:
                    continue
                items_sorted = sorted(items, key=lambda x: x[0])
                pils = [
                    Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) if isinstance(c, np.ndarray) else c
                    for _, c in items_sorted
                ]
                inputs = self.processor(
                    text=prompts, images=pils, padding="max_length", return_tensors="pt"
                ).to(self.device)
                out = self.model(**inputs)
                embs = out.image_embeds
                embs = embs / embs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                embs_np = embs.cpu().numpy().astype(np.float32)
                probs = torch.softmax(out.logits_per_image, dim=-1).cpu().numpy()
                per_crop[gid] = [
                    (int(items_sorted[i][0]), float(probs[i, 0]), embs_np[i])
                    for i in range(len(items_sorted))
                ]
                pa = float(probs[:, 0].mean())
                mean_probs[gid] = (pa, 1.0 - pa)
        return per_crop, mean_probs

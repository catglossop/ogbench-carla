from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from vlcritic.targets import TERMS
from vlcritic.prompt_profiles import CATEGORY_INSTRUCTIONS, HORIZON_CRASH_INSTRUCTION, PROFILES, answer_is_inverted

EVENT_TERMS = TERMS

STATEMENTS = {
    "correctness": "The proposed action is consistent with the expert driving choice for this scene and route.",
    "crash": "The proposed driving trajectory will result in a collision.",
    "goal": "The proposed driving trajectory will successfully reach the route goal.",
    "offroad": "The proposed driving trajectory will leave the drivable road surface.",
    "traffic_violation": (
        "The proposed driving trajectory will violate a traffic light or stop sign."
    ),
    "progress": "The vehicle will progress more than 1 meter along the proposed trajectory.",
}

PROMPT_STYLES = {
    "topreward": (
        "{context}\n\nStatement: {statement}\n"
        "Decide whether the statement is True or False. The answer is:"
    ),
    "direct": ("{context}\n\nQuestion: {statement}\nAnswer with exactly True or False. Answer:"),
    "evidence": (
        "{context}\n\nBased only on the visible scene and proposed trajectory, is this statement "
        "true? {statement}\nAnswer with exactly True or False. Answer:"
    ),
}


def trajectory_context(
    subtask: str, action: list[float], speed: float, routing_command: str | None = None,
    include_current_speed: bool = True,
) -> str:
    from vlcritic.formatting import candidate_action_text

    routing_command = (routing_command or subtask).strip()
    candidate_line = f"\nCandidate intent: {subtask}" if subtask.strip() != routing_command else ""
    speed_line = f"Current speed: {speed:.2f} m/s\n" if include_current_speed else ""
    return (
        "The image shows the current driving scene. Its colored numbered ribbon shows a "
        "proposed 10-step future trajectory.\n"
        f"Routing command: {routing_command}{candidate_line}\n{speed_line}"
        f"Proposed trajectory displacements: {candidate_action_text(action)}"
    )


def event_prompt(
    term: str,
    subtask: str,
    action: list[float],
    speed: float,
    style: str = "topreward",
    routing_command: str | None = None,
    include_current_speed: bool = True,
    context_prefix: str = "",
    prompt_profile: str = "legacy",
    action_representation: str | None = None,
    scene_observation: str | None = None,
) -> str:
    if prompt_profile == 'scene_criteria_v2':
        from vlcritic.criteria_v2 import event_prompt_v2
        return event_prompt_v2(term, subtask, action, routing_command, action_representation, scene_observation)
    if prompt_profile == 'scene_categories_v1':
        from vlcritic.scene_format import scene_event_prompt
        return scene_event_prompt(term, subtask, action, speed, style, routing_command,
                                  include_current_speed, context_prefix, prompt_profile,
                                  action_representation, scene_observation)
    if prompt_profile not in PROFILES:
        raise ValueError(f"Unknown prompt profile: {prompt_profile}")
    if term not in EVENT_TERMS:
        raise ValueError(f"Not a binary event term: {term}")
    if prompt_profile == "category_crash_compliance_horizon" and action_representation is None:
        raise ValueError("Horizon profile requires an explicitly marked native action")
    context_builder = trajectory_context
    if action_representation is not None:
        from vlcritic.native_action import ACTION_REPRESENTATION
        from vlcritic.combined_projection import combined_trajectory_context

        if action_representation != ACTION_REPRESENTATION:
            raise ValueError(f"Unknown action representation: {action_representation}")
        context_builder = combined_trajectory_context
    context = context_builder(subtask, action, speed, routing_command, include_current_speed)
    if prompt_profile in ("category_crash_compliance", "category_crash_compliance_horizon"):
        statement = "The proposed driving trajectory will avoid physical collisions." if term == "crash" else STATEMENTS[term]
        instruction = HORIZON_CRASH_INSTRUCTION if term == "crash" and prompt_profile == "category_crash_compliance_horizon" else CATEGORY_INSTRUCTIONS[term]
        return context + "\n\n" + instruction + "\nStatement: " + statement + "\nAnswer with exactly True or False. Answer:"
    try:
        template = PROMPT_STYLES[style]
    except KeyError as exc:
        raise ValueError(
            f"Unknown prompt style {style!r}; choose from {tuple(PROMPT_STYLES)}"
        ) from exc
    return (context_prefix.strip() + "\n" if context_prefix.strip() else "") + template.format(
        context=context, statement=STATEMENTS[term]
    )


def progress_prompt(
    subtask: str,
    action: list[float],
    speed: float,
    style: str,
    routing_command: str | None = None,
    include_current_speed: bool = True,
    context_prefix: str = "",
) -> str:
    return event_prompt("progress", subtask, action, speed, style, routing_command, include_current_speed, context_prefix)


def _single_token_ids(tokenizer, candidates: Sequence[str]) -> list[int]:
    ids = [tokenizer.encode(value, add_special_tokens=False) for value in candidates]
    bad = {value: token_ids for value, token_ids in zip(candidates, ids) if len(token_ids) != 1}
    if bad:
        raise ValueError(f"Candidate answers must each be one token: {bad}")
    return [token_ids[0] for token_ids in ids]


def candidate_distribution(logits: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    """Renormalize next-token probabilities over the allowed answer tokens."""
    selected = logits[..., list(token_ids)].float()
    return selected.softmax(dim=-1)


@dataclass
class ZeroShotOutput:
    scores: dict[str, float]
    distributions: dict[str, dict[str, float]]
    raw_log_probabilities: dict[str, dict[str, float]]


class ZeroShotQwenCritic:
    """A frozen VLM critic whose scores come only from next-token probabilities."""

    def __init__(self, model, processor, device: torch.device, include_current_speed: bool = True, context_prefix: str = "", prompt_profile: str = "legacy"):
        if prompt_profile not in PROFILES:
            raise ValueError(f"Unknown prompt profile: {prompt_profile}")
        self.prompt_profile = prompt_profile
        self.context_prefix = context_prefix
        self.include_current_speed = include_current_speed
        self.model = model.eval()
        self.processor = processor
        self.device = device
        self.answer_ids = {
            "binary": _single_token_ids(processor.tokenizer, ("True", "False")),
        }
        if prompt_profile == 'scene_criteria_v2':
            from vlcritic.criteria_v2 import PROGRESS_CHOICES
            self.answer_ids['progress_distance'] = _single_token_ids(processor.tokenizer, PROGRESS_CHOICES)
        self._forward_events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        if (device.type == "cuda" and hasattr(model, "named_modules")
                and not getattr(model, "_critic_compile_status", {}).get("enabled", False)):
            modules = list(model.named_modules())
            for label, suffix in (
                ("vision", ".visual"),
                ("language_model", ".language_model"),
                ("lm_head", ".lm_head"),
            ):
                matches = [(name, module) for name, module in modules if name.endswith(suffix)]
                if not matches:
                    continue
                _name, module = min(matches, key=lambda item: len(item[0]))
                module.register_forward_pre_hook(self._event_start_hook(label))
                module.register_forward_hook(self._event_end_hook(label))

    def _event_start_hook(self, label: str):
        def hook(_module, _args):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            self._forward_events[label] = (start, end)
            start.record()

        return hook

    def _event_end_hook(self, label: str):
        def hook(_module, _args, _output):
            self._forward_events[label][1].record()

        return hook

    def _rope_deltas(self) -> torch.Tensor:
        """Return Qwen's per-row RoPE offset through either base or PEFT wrappers."""
        pending = [self.model]
        seen: set[int] = set()
        while pending:
            module = pending.pop(0)
            if id(module) in seen:
                continue
            seen.add(id(module))
            rope_deltas = getattr(module, "rope_deltas", None)
            if rope_deltas is not None:
                return rope_deltas
            for name in ("model", "base_model"):
                child = getattr(module, name, None)
                if child is not None and child is not module:
                    pending.append(child)
        raise AttributeError("Qwen model hierarchy does not expose rope_deltas")

    def _chat_text(self, prompt: str, image) -> str:
        message = {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
        return self.processor.apply_chat_template(
            [message],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @torch.inference_mode()
    def score(self, sample: dict, style: str = "topreward") -> ZeroShotOutput:
        return self.score_batch([sample], style=style)[0]

    def _decode_outputs(self, next_logits: torch.Tensor, sample_count: int) -> list[ZeroShotOutput]:
        outputs = []
        terms_per_sample = len(EVENT_TERMS)
        selected = next_logits[:, self.answer_ids["binary"]].float()
        probabilities = selected.softmax(dim=-1).cpu().tolist()
        log_probabilities = (
            selected - next_logits.float().logsumexp(dim=-1, keepdim=True)
        ).cpu().tolist()
        for sample_index in range(sample_count):
            scores: dict[str, float] = {}
            distributions: dict[str, dict[str, float]] = {}
            raw_log_probabilities: dict[str, dict[str, float]] = {}
            for term_index, term in enumerate(EVENT_TERMS):
                index = sample_index * terms_per_sample + term_index
                if term == 'progress' and self.prompt_profile == 'scene_criteria_v2':
                    from vlcritic.criteria_v2 import PROGRESS_CHOICES, PROGRESS_METERS
                    logits = next_logits[index, self.answer_ids['progress_distance']].float()
                    p = logits.softmax(-1).cpu().tolist()
                    scores[term] = sum(v * m for v, m in zip(p, PROGRESS_METERS)) / 10.0
                    distributions[term] = dict(zip(PROGRESS_CHOICES, p))
                    logp = (logits - next_logits[index].float().logsumexp(-1)).cpu().tolist()
                    raw_log_probabilities[term] = dict(zip(PROGRESS_CHOICES, logp))
                    continue
                probs = probabilities[index]
                raw_log_probs = log_probabilities[index]
                scores[term] = float(probs[1] if answer_is_inverted(term, self.prompt_profile) else probs[0])
                distributions[term] = {"True": float(probs[0]), "False": float(probs[1])}
                raw_log_probabilities[term] = {
                    answer: probability
                    for answer, probability in zip(("True", "False"), raw_log_probs)
                }
            outputs.append(ZeroShotOutput(scores, distributions, raw_log_probabilities))
        return outputs

    @staticmethod
    def _left_pad(rows: list[torch.Tensor], value: int) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(row.numel() for row in rows)
        padded = torch.full((len(rows), width), value, dtype=rows[0].dtype)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            padded[index, -row.numel() :] = row
            mask[index, -row.numel() :] = 1
        return padded, mask

    @staticmethod
    def _right_pad(rows: list[torch.Tensor], value: int) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(row.numel() for row in rows)
        padded = torch.full((len(rows), width), value, dtype=rows[0].dtype)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            padded[index, : row.numel()] = row
            mask[index, : row.numel()] = 1
        return padded, mask

    @torch.inference_mode()
    def score_batch_cached(
        self, samples: Sequence[dict], style: str = "topreward"
    ) -> list[ZeroShotOutput]:
        """Prefill each candidate once, then branch its cache across critic terms."""
        if not samples:
            return []
        started = time.perf_counter()
        prompts, images = [], []
        for sample in samples:
            image = sample["image"]
            for term in EVENT_TERMS:
                prompt = event_prompt(
                    term, sample["subtask"], sample["action"], sample["speed"], style,
                    sample.get("routing_command"),
                    include_current_speed=self.include_current_speed,
                    context_prefix=self.context_prefix,
                    prompt_profile=self.prompt_profile,
                    action_representation=sample.get("action_representation"),
                    scene_observation=sample.get("scene_observation"),
                )
                prompts.append(self._chat_text(prompt, image))
                images.append(image)
        prompts_done = time.perf_counter()
        terms = len(EVENT_TERMS)
        image_inputs = self.processor.image_processor(
            images=images[::terms], return_tensors="pt"
        )
        expanded_prompts = [
            prompt.replace(
                self.processor.image_token,
                self.processor.replace_image_token(image_inputs, index // terms),
            )
            for index, prompt in enumerate(prompts)
        ]
        full = self.processor(text=expanded_prompts, padding=True, return_tensors="pt")
        processor_done = time.perf_counter()

        active_ids, active_types = [], []
        for row in range(len(prompts)):
            active = full["attention_mask"][row].bool()
            active_ids.append(full["input_ids"][row][active])
            active_types.append(full["mm_token_type_ids"][row][active])
        prefixes, prefix_types, suffixes, suffix_types = [], [], [], []
        for candidate in range(len(samples)):
            group = active_ids[candidate * terms : (candidate + 1) * terms]
            common = min(row.numel() for row in group)
            grouped_ids = torch.stack([row[:common] for row in group])
            different = (grouped_ids != grouped_ids[0]).any(dim=0).nonzero()
            if different.numel():
                common = int(different[0, 0])
            if common == 0:
                raise RuntimeError("critic term prompts unexpectedly have no common prefix")
            prefixes.append(group[0][:common])
            prefix_types.append(active_types[candidate * terms][:common])
            for offset in range(terms):
                row = candidate * terms + offset
                suffixes.append(active_ids[row][common:])
                suffix_types.append(active_types[row][common:])

        pad_id = self.processor.tokenizer.pad_token_id
        prefix_ids, prefix_mask = self._left_pad(prefixes, pad_id)
        prefix_mm, _ = self._left_pad(prefix_types, 0)
        suffix_ids, suffix_mask = self._right_pad(suffixes, pad_id)
        suffix_mm, _ = self._right_pad(suffix_types, 0)

        prefix_inputs = {
            "input_ids": prefix_ids,
            "attention_mask": prefix_mask,
            "mm_token_type_ids": prefix_mm,
            "pixel_values": image_inputs["pixel_values"],
            "image_grid_thw": image_inputs["image_grid_thw"],
        }
        prefix_inputs = {key: value.to(self.device) for key, value in prefix_inputs.items()}
        suffix_ids = suffix_ids.to(self.device)
        suffix_mask = suffix_mask.to(self.device)
        suffix_mm = suffix_mm.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        transfer_done = time.perf_counter()

        cache = DynamicCache(config=self.model.config.text_config)
        self._forward_events.clear()
        prefix_result = self.model(
            **prefix_inputs, past_key_values=cache, use_cache=True,
            return_dict=True, logits_to_keep=1,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prefix_done = time.perf_counter()
        prefix_events = {
            f"prefix_{label}_s": start.elapsed_time(end) / 1000.0
            for label, (start, end) in self._forward_events.items()
        }

        cache = prefix_result.past_key_values
        branch_indices = torch.arange(len(samples), device=self.device).repeat_interleave(terms)
        cache.reorder_cache(branch_indices)
        repeated_prefix_mask = prefix_inputs["attention_mask"].repeat_interleave(terms, dim=0)
        full_mask = torch.cat([repeated_prefix_mask, suffix_mask], dim=1)
        rope_delta = self._rope_deltas().repeat_interleave(terms, dim=0)
        positions = full_mask.long().cumsum(-1) - 1
        positions = positions.masked_fill(full_mask == 0, 0)
        positions = positions[:, -suffix_ids.shape[1] :] + rope_delta
        position_ids = positions.unsqueeze(0).repeat(3, 1, 1)
        final_suffix_positions = suffix_mask.sum(dim=1) - 1
        kept_positions, final_indices = final_suffix_positions.unique(return_inverse=True)

        self._forward_events.clear()
        suffix_result = self.model(
            input_ids=suffix_ids,
            attention_mask=full_mask,
            mm_token_type_ids=suffix_mm,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=False,
            return_dict=True,
            logits_to_keep=kept_positions,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        suffix_done = time.perf_counter()
        suffix_events = {
            f"suffix_{label}_s": start.elapsed_time(end) / 1000.0
            for label, (start, end) in self._forward_events.items()
        }
        next_logits = suffix_result.logits[
            torch.arange(suffix_result.logits.shape[0], device=self.device),
            final_indices,
        ]
        outputs = self._decode_outputs(next_logits, len(samples))
        postprocess_done = time.perf_counter()
        self.last_batch_timings = {
            "prompt_s": prompts_done - started,
            "processor_s": processor_done - prompts_done,
            "transfer_s": transfer_done - processor_done,
            "prefix_forward_s": prefix_done - transfer_done,
            "suffix_forward_s": suffix_done - prefix_done,
            "forward_s": suffix_done - transfer_done,
            "postprocess_s": postprocess_done - suffix_done,
            "total_s": postprocess_done - started,
            "batch_rows": len(prompts),
            "prefix_rows": len(samples),
            "suffix_rows": len(prompts),
            "prefix_tokens_total": int(prefix_mask.sum()),
            "suffix_tokens_total": int(suffix_mask.sum()),
            **prefix_events,
            **suffix_events,
        }
        return outputs

    @torch.inference_mode()
    def score_batch(
        self, samples: Sequence[dict], style: str = "topreward"
    ) -> list[ZeroShotOutput]:
        """Score all candidate/term pairs in one padded model forward pass."""
        if not samples:
            return []
        started = time.perf_counter()
        prompts = []
        images = []
        for sample in samples:
            image = sample["image"]
            for term in EVENT_TERMS:
                prompt = event_prompt(
                    term,
                    sample["subtask"],
                    sample["action"],
                    sample["speed"],
                    style,
                    sample.get("routing_command"),
                    include_current_speed=self.include_current_speed,
                    context_prefix=self.context_prefix,
                    prompt_profile=self.prompt_profile,
                    action_representation=sample.get("action_representation"),
                    scene_observation=sample.get("scene_observation"),
                )
                prompts.append(self._chat_text(prompt, image))
                images.append(image)
        prompts_done = time.perf_counter()
        inputs = self.processor(
            text=prompts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        processor_done = time.perf_counter()
        input_shape = list(inputs["input_ids"].shape)
        token_counts = inputs["attention_mask"].sum(dim=1)
        image_token_id = getattr(getattr(self.model, "config", None), "image_token_id", None)
        image_tokens = (
            int((inputs["input_ids"] == image_token_id).sum().item())
            if image_token_id is not None
            else None
        )
        pixel_shape = list(inputs["pixel_values"].shape) if "pixel_values" in inputs else None
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        transfer_done = time.perf_counter()
        self._forward_events.clear()
        logits = self.model(
            **inputs, use_cache=False, return_dict=True, logits_to_keep=1
        ).logits
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        forward_done = time.perf_counter()
        next_logits = logits[:, -1]

        outputs = self._decode_outputs(next_logits, len(samples))
        postprocess_done = time.perf_counter()
        self.last_batch_timings = {
            "prompt_s": prompts_done - started,
            "processor_s": processor_done - prompts_done,
            "transfer_s": transfer_done - processor_done,
            "forward_s": forward_done - transfer_done,
            "postprocess_s": postprocess_done - forward_done,
            "total_s": postprocess_done - started,
            "batch_rows": len(prompts),
            "candidates": len(samples),
            "input_shape": input_shape,
            "tokens_min": int(token_counts.min()),
            "tokens_max": int(token_counts.max()),
            "tokens_total": int(token_counts.sum()),
            "image_tokens_total": image_tokens,
            "pixel_values_shape": pixel_shape,
        }
        for label, (start, end) in self._forward_events.items():
            self.last_batch_timings[f"{label}_s"] = start.elapsed_time(end) / 1000.0
        return outputs

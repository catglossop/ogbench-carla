"""Load and run the checkpoint-compatible InternVL2 driving models."""

from pathlib import Path

import numpy as np
import torch

DRIVING_BEHAVIOR_MARKER = "Driving Behavior:"
# Registered at SimLingo training time; must be added before any tokenization so the
# placeholder-token id range matches the checkpoint.
SIMLINGO_SPECIAL_TOKENS = [
    "<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
    "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>",
]

def resolve_simlingo_weights(path: str | Path) -> Path:
    """Weights file for a SimLingo run dir, ``epoch=XXX.ckpt`` dir, exported step dir, or file."""
    p = Path(path).expanduser()
    if p.is_file():
        return p
    if (p / "checkpoints").is_dir():
        epochs = sorted(p.glob("checkpoints/epoch=*.ckpt"), key=lambda d: int(d.name.split("=")[1].split(".")[0]))
        if epochs:
            p = epochs[-1]
    for candidate in (
        p / "converted" / "pytorch_model.bin",
        p / "pytorch_model.bin",
        p / "pytorch_model.pt",
        p / "checkpoint" / "mp_rank_00_model_states.pt",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No SimLingo weights under {p} (converted/pytorch_model.bin or DeepSpeed model states).")


def find_simlingo_hydra_config(weights: Path) -> Path:
    for parent in weights.parents:
        candidate = parent / ".hydra" / "config.yaml"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No .hydra/config.yaml above {weights}")


def _load_state_dict(weights: Path) -> dict[str, torch.Tensor]:
    # Own training checkpoints; DeepSpeed model-state pickles need weights_only=False on torch>=2.6.
    state = torch.load(str(weights), map_location="cpu", weights_only=False)
    if "module" in state and isinstance(state["module"], dict):
        state = state["module"]
    state = state.get("state_dict", state)
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


class _SimLingoModel:
    """One loaded SimLingo checkpoint plus the prompt / image plumbing its training used."""

    def __init__(self, checkpoint: str | Path, *, device: torch.device, expect_type: str):
        import hydra
        from omegaconf import OmegaConf
        from transformers import AutoConfig, AutoProcessor

        from vlas.internvl2_runtime.preprocessing import build_transform, dynamic_preprocess

        self.weights = resolve_simlingo_weights(checkpoint)
        self.config_path = find_simlingo_hydra_config(self.weights)
        cfg = OmegaConf.load(str(self.config_path))
        # Hydra configs shipped with older checkpoints use the original module names.
        cfg.model._target_ = "vlas.internvl2_runtime.driving.DrivingModel"
        cfg.model.vision_model._target_ = "vlas.internvl2_runtime.vision.VLMEncoderModel"
        cfg.model.language_model._target_ = "vlas.internvl2_runtime.language.LLM"
        model_type = str(cfg.model.get("model_type", "ll"))
        if model_type != expect_type:
            raise ValueError(f"{self.weights} is a model_type={model_type!r} checkpoint, expected {expect_type!r}")
        self.model_type = model_type
        # The source DrivingModel constructs a waypoint adaptor even for an HL-only checkpoint.
        # Give that unused adaptor a valid shape; ``generate`` bypasses it for the HL path below.
        if model_type == "hl" and not cfg.model.predict_route_as_wps and not cfg.model.speed_wps_mode:
            cfg.model.speed_wps_mode = "2d"
            cfg.model.predict_route_as_wps = True
        cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
        self.cfg = cfg
        self.dataset_cfg = cfg.data_module.base_dataset
        self.variant = str(cfg.model.vision_model.variant)
        self.device = device

        processor = AutoProcessor.from_pretrained(self.variant, trust_remote_code=True)
        self.tokenizer = processor.tokenizer if "tokenizer" in processor.__dict__ else processor
        self.tokenizer.add_special_tokens({"additional_special_tokens": SIMLINGO_SPECIAL_TOKENS})
        self.tokenizer.padding_side = "left"

        # Same construction as simlingo's agent_steervla.py: instantiate under bf16 so new modules
        # (adaptors, waypoint encoder) match the checkpoint dtype, then load the trained weights.
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = hydra.utils.instantiate(
                cfg.model,
                cfg_data_module=cfg.data_module,
                processor=processor,
                cache_dir=None,
                _recursive_=False,
            )
        finally:
            torch.set_default_dtype(default_dtype)
        missing, unexpected = model.load_state_dict(_load_state_dict(self.weights), strict=False)
        if missing or unexpected:
            print(
                f"[simlingo_steervla] {expect_type.upper()} load: {len(missing)} missing / {len(unexpected)} "
                f"unexpected keys (first: {missing[:3]} {unexpected[:3]})",
                flush=True,
            )
        # Captured before anything is frozen: exactly the parameter set SimLingo training updated
        # (LoRA on the LLM, plus the vision tower unless ``vision_model.freeze``).
        self.trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.model = model.to(device=device, dtype=torch.bfloat16).eval()
        print(f"[simlingo_steervla] loaded {expect_type.upper()} {self.weights} on {device}", flush=True)

        tmp = AutoConfig.from_pretrained(self.variant, trust_remote_code=True)
        image_size = tmp.force_image_size or tmp.vision_config.image_size
        self.image_size = int(image_size)
        self.num_image_token = int((image_size // tmp.vision_config.patch_size) ** 2 * (tmp.downsample_ratio**2))
        self._transform = build_transform(input_size=self.image_size)
        self._dynamic_preprocess = dynamic_preprocess
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self._get_conv_template = get_class_from_dynamic_module("conversation.get_conv_template", self.variant)

    def pixel_tiles(self, rgb_hwc: np.ndarray) -> torch.Tensor:
        """``(num_patches, 3, S, S)`` tiles, after the dataset's ``cut_bottom_quarter`` crop."""
        from PIL import Image

        rgb = np.asarray(rgb_hwc, dtype=np.uint8)
        if bool(self.dataset_cfg.get("cut_bottom_quarter", True)):
            h = rgb.shape[0]
            rgb = rgb[: int(h - (h * 4.8) // 16)]
        tiles = self._dynamic_preprocess(
            Image.fromarray(rgb),
            image_size=self.image_size,
            use_thumbnail=bool(self.cfg.model.vision_model.use_global_img),
            max_num=2,
        )
        return torch.stack([self._transform(t) for t in tiles])

    def question_label(self, prompts: list[str], num_patches: int):
        """Inference prompt (user turn + open assistant turn), exactly as agent_steervla.format_input."""
        from vlas.internvl2_runtime.types import LanguageLabel

        queries = []
        image_tokens = "<img>" + "<IMG_CONTEXT>" * self.num_image_token * num_patches + "</img>"
        for prompt in prompts:
            template = self._get_conv_template("internlm2-chat")
            template.append_message(template.roles[0], "<image>\n" + prompt)
            template.append_message(template.roles[1], None)
            system = template.system_template.replace("{system_message}", template.system_message) + template.sep
            queries.append(template.get_prompt().replace(system, "").replace("<image>", image_tokens, 1))
        enc = self.tokenizer(queries, padding=True, return_tensors="pt", add_special_tokens=False)
        valid = enc["input_ids"] != self.tokenizer.pad_token_id
        return LanguageLabel(
            phrase_ids=enc["input_ids"].to(self.device),
            phrase_valid=valid.to(self.device),
            phrase_mask=valid.to(self.device),
            placeholder_values=[{} for _ in prompts],
            language_string=queries,
            loss_masking=None,
        )

    def driving_input(self, pixel_tiles: torch.Tensor, prompt_label, question_label=None):
        from vlas.internvl2_runtime.types import DrivingInput

        b = int(pixel_tiles.shape[0])
        return DrivingInput(
            camera_images=pixel_tiles.to(self.device, dtype=torch.bfloat16),  # (B, T=1, patches, 3, S, S)
            image_sizes=None,
            camera_intrinsics=torch.eye(3, device=self.device).expand(b, 3, 3),
            camera_extrinsics=torch.eye(4, device=self.device).expand(b, 4, 4),
            vehicle_speed=torch.zeros(b, 1, device=self.device),
            target_point=torch.zeros(b, 2, device=self.device),
            prompt=prompt_label,
            prompt_inference=question_label if question_label is not None else prompt_label,
        )

    @torch.no_grad()
    def generate(self, rgb_hwc: np.ndarray, prompt: str):
        tiles = self.pixel_tiles(rgb_hwc)
        label = self.question_label([prompt], int(tiles.shape[0]))
        driving_input = self.driving_input(tiles[None, None], label)
        if self.model_type != "hl":
            return self.model(driving_input)

        adaptor_dict = self.model.adaptors(driving_input, inference=True)
        adaptor_dict = self.model.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=driving_input.camera_images,
            placeholder_values=driving_input.prompt_inference.placeholder_values,
            wp_encoder=self.model.wp_encoder,
        )
        if self.variant == "OpenGVLab/InternVL2-4B":
            eos = self.tokenizer.added_tokens_encoder["<|end|>"]
        elif self.variant == "OpenGVLab/InternVL2-2B":
            eos = self.tokenizer.added_tokens_encoder["<|im_end|>"]
        else:
            eos = self.tokenizer.eos_token_id
        tokens, _ = self.model.language_model.greedy_sample(
            adaptor_dict["language_inputs"],
            eos_token_id=eos,
            max_new_tokens=100,
            input_embed_matrix=self.model.adaptors.language.embed_tokens.weight,
            logit_matrix=self.model.adaptors.language.lm_head.weight,
            attention_mask=adaptor_dict["language_inputs_mask"],
        )
        return None, None, self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

    @torch.no_grad()
    def generate_batch(self, rgb_hwc: np.ndarray, prompts: list[str]):
        """Batch one scene's candidate queries without the upstream HL row loop."""
        tiles = self.pixel_tiles(rgb_hwc)
        label = self.question_label(prompts, int(tiles.shape[0]))
        inputs = self.driving_input(tiles[None, None].expand(len(prompts), -1, -1, -1, -1, -1), label)
        model = self.model
        if model.model_type != "hl":
            # Match single-query positional indexing. Padding different-length LL
            # prompts shifts the upstream model's positions and changes waypoints.
            lengths = label.phrase_valid.sum(dim=1).cpu().tolist()
            groups = {}
            for i, length in enumerate(lengths):
                groups.setdefault(length, []).append(i)
            outputs = [None] * len(prompts)
            for indices in groups.values():
                group_label = self.question_label([prompts[i] for i in indices], int(tiles.shape[0]))
                group_input = self.driving_input(
                    tiles[None, None].expand(len(indices), -1, -1, -1, -1, -1), group_label)
                speed, route, _ = model(group_input)
                if speed is None or route is None:
                    raise RuntimeError('Batched LL returned no waypoints.')
                for j, i in enumerate(indices):
                    outputs[i] = (speed[j], route[j])
            return (torch.stack([x[0] for x in outputs]), torch.stack([x[1] for x in outputs]), []), None
        # HL checkpoints can still instantiate the waypoint adaptor (it is required
        # by the shared DrivingModel config); like generate(), this path uses only
        # the language inputs and bypasses waypoint decoding.
        if not model.predict_language:
            raise RuntimeError("Batched HL requires the language-only planner.")
        adaptor = model.adaptors(inputs, inference=True)
        adaptor = model.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor, pixel_values=inputs.camera_images,
            placeholder_values=inputs.prompt_inference.placeholder_values,
            wp_encoder=model.wp_encoder,
        )
        variant = model.language_model.variant
        eos = (model.tokenizer.added_tokens_encoder['<|end|>'] if variant == 'OpenGVLab/InternVL2-4B'
               else model.tokenizer.added_tokens_encoder['<|im_end|>'] if variant == 'OpenGVLab/InternVL2-2B'
               else model.tokenizer.eos_token_id)
        tokens, _ = model.language_model.greedy_sample(
            adaptor['language_inputs'], eos_token_id=eos, max_new_tokens=512,
            input_embed_matrix=model.adaptors.language.embed_tokens.weight,
            logit_matrix=model.adaptors.language.lm_head.weight,
            attention_mask=adaptor['language_inputs_mask'],
        )
        overflow = ~(tokens == eos).any(dim=1)
        return (None, None, model.tokenizer.batch_decode(tokens, skip_special_tokens=True)), overflow.cpu().numpy()


# --------------------------------------------------------------------------------------------- #
# Actor                                                                                          #
# --------------------------------------------------------------------------------------------- #


def split_hl_output(text: str) -> tuple[str, str]:
    """``(reasoning, subtask)`` from ``"<reasoning>\\n\\nDriving Behavior: <subtask>"``."""
    text = str(text or "").strip()
    idx = text.find(DRIVING_BEHAVIOR_MARKER)
    if idx < 0:
        return "", " ".join(text.split())
    return text[:idx].strip(), " ".join(text[idx + len(DRIVING_BEHAVIOR_MARKER):].split())

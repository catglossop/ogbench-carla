# Adapted for OGBench-CARLA. Licensed under Apache-2.0 (see LICENSE).
from typing import Dict, Optional

import hydra
import torch
from torch import Tensor, nn


from .adaptors import DrivingAdaptor, LanguageAdaptor, WaypointInputAdaptor, AdaptorList
from .losses import summarise_losses
from .types import DrivingExample, DrivingInput, DrivingLabel, DrivingOutput, TrainingOutput


class DrivingModel(nn.Module):
    def __init__(
        self,
        cfg_data_module,
        processor,
        cache_dir,
        **cfg,
    ):
        super().__init__()

        for key, value in cfg.items():
            setattr(self, key, value)

        self.processor = processor

        self.prediction = {}

        self.predict_language = True

        self.cfg_data_module = cfg_data_module

        self.vision_model = hydra.utils.instantiate(
            self.vision_model,
            cfg_data_module=cfg_data_module,
            processor=self.processor,
            cache_dir=cache_dir,
            _recursive_=False,
        )

        self.language_model = hydra.utils.instantiate(self.language_model, cache_dir=cache_dir, _recursive_=False)

        self.all_predictions = {}
        self.all_losses = {}

        # DrivingAdaptor's speed_wps head is unconditional (always built once the
        # adaptor exists, regardless of speed_wps_mode) -- so a text-only model
        # (matching gemma3's input/output format) needs the whole driving adaptor
        # left off, not just predict_route_as_wps=False.
        driving = None
        if self.predict_route_as_wps or self.speed_wps_mode:
            driving = DrivingAdaptor(
                self.language_model.hidden_size,
                speed_wps_mode=self.speed_wps_mode,
                predict_route_as_wps=self.predict_route_as_wps,
            )

        self.adaptors = AdaptorList(
            language=LanguageAdaptor(self.language_model),
            driving=driving,
        )

        self.wp_encoder = WaypointInputAdaptor(
            token_size=self.language_model.hidden_size,
            hidden_size=256,
            hidden_size2=512,
        )

        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor

    def forward(
        self,
        example: DrivingExample,
        return_language: Optional[bool] = None,
        prompt_ids: Optional[Tensor] = None,
    ) -> DrivingOutput:
        """
        Samples a trajectory from the model.
        """
        self.speed_wps, self.route, self.language = None, None, []
        try:
            driving_input = example.driving_input
        except AttributeError:
            driving_input = example

        if driving_input is not None:
            adaptor_dict = self.adaptors(example, inference=True)
            adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                adaptor_dict=adaptor_dict,
                pixel_values=driving_input.camera_images,
                placeholder_values=driving_input.prompt_inference.placeholder_values,
                wp_encoder=self.wp_encoder,
            )

            input_embeds_all = adaptor_dict['language_inputs']
            attention_masks = adaptor_dict['language_inputs_mask']

        if self.predict_language:
            # per batch item because of padding
            for b_idx, (input_embed, attention_mask) in enumerate(zip(input_embeds_all, attention_masks)):
                input_embed = input_embed.unsqueeze(0)
                attention_mask = attention_mask.unsqueeze(0)
                if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
                    eos = self.tokenizer.added_tokens_encoder['<|end|>']
                elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
                    eos = self.tokenizer.added_tokens_encoder['<|im_end|>']
                else:
                    eos = self.tokenizer.eos_token_id

                # BUG: input_embeds, cot
                sampled_tokens, input_embeds = self.language_model.greedy_sample(
                    input_embed,
                    eos_token_id=eos,
                    max_new_tokens=100,
                    input_embed_matrix=self.adaptors.language.embed_tokens.weight,
                    logit_matrix=self.adaptors.language.lm_head.weight,
                    attention_mask=attention_mask,
                    # position_ids=position_ids,
                )

                if self.adaptors.driving is not None:
                    inputs_driving = self.adaptors.driving(driving_input)
                    input_embed_concat = torch.cat((input_embeds, inputs_driving['inputs'][b_idx].unsqueeze(0)), dim=1)
                    features, logits = self.language_model.forward(input_embed_concat)

                    len_driving = inputs_driving['inputs'].size(1)

                    driving_features = features[:, -len_driving:]
                    driving_logits = logits[:, -len_driving:]
                    predictions = self.adaptors.driving.get_predictions(driving_features, driving_logits)

                    for k, v in predictions.items():
                        if v is not None:
                            if hasattr(self, k) and getattr(self, k) is not None:
                                if isinstance(v, torch.Tensor):
                                    setattr(self, k, torch.cat((getattr(self, k), v), dim=0))
                                elif isinstance(v, list):
                                    getattr(self, k).append(v)
                                else:
                                    raise NotImplementedError(f'Type of {k} not supported')
                            else:
                                setattr(self, k, v)

                self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])
        else:
            # single forward pass same as during training so we can use the same function
            features = self.forward_model(driving_input, adaptor_dict)
            outputs_by_adaptor = self.adaptors.split_outputs_by_adaptor(adaptor_dict, features)
            predictions = self.adaptors.driving.get_predictions(outputs_by_adaptor['driving'])

            for k, v in predictions.items():
                if v is not None:
                    setattr(self, k, v)

        return self.speed_wps, self.route, self.language

    def forward_model(
        self,
        driving_input: DrivingInput,
        adaptor_dict: Dict,
        driving_labels: DrivingLabel = None,
        #   language_embeds: Tensor = None
    ) -> Tensor:
        """
        Forward model conditioned on the given driving input.
        """

        adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict=adaptor_dict,
            pixel_values=driving_input.camera_images,
            placeholder_values=driving_input.prompt.placeholder_values,
            wp_encoder=self.wp_encoder,
        )

        position_ids = None
        adaptor_embeds = adaptor_dict['inputs']
        adaptor_mask = adaptor_dict['inputs_mask']

        input_embeds = adaptor_embeds
        input_embeds = input_embeds.to(dtype=self.language_model.model.dtype)
        attention_mask = adaptor_mask

        outputs = self.language_model.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        features = outputs.hidden_states[-1]
        logits = outputs[0]

        vision_features, adaptor_features = features.split(
            [features.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        vision_logits, adaptor_logits = logits.split(
            [logits.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        return adaptor_features, adaptor_logits

    def forward_loss(self, example: DrivingExample, per_sample=False) -> TrainingOutput:
        """
        Forward pass of the model for a driving input, followed by
        computing the next token cross-entropy loss.

        Args:
            driving_input: input to the vision encoder.
            text_ids: Text ids tensor of shape [B, T]. These are input to the model and used in the loss.
            text_mask: Text mask tensor of shape [B, T].
        """

        adaptor_dict = self.adaptors(example)
        adaptor_embeds = adaptor_dict['inputs']
        adaptor_mask = adaptor_dict['inputs_mask']

        adaptor_features, adaptor_logits = self.forward_model(
            example.driving_input, adaptor_dict, driving_labels=example.driving_label
        )
        loss_dict = self.adaptors.compute_loss(adaptor_features, adaptor_logits, adaptor_dict, example)

        loss_dict_only_losses = {k: v for k, v in loss_dict.items() if k.endswith('loss')}
        loss_logs = {k: v for k, v in loss_dict.items() if k.endswith('log')}

        pred_labels = {k: v for k, v in loss_dict.items() if not k.endswith('loss') and not k.endswith('log')}
        if per_sample:
            return loss_dict_only_losses, pred_labels

        return summarise_losses(loss_dict_only_losses), loss_logs

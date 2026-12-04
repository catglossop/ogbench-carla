"""Checkpoint architecture and preprocessing for the CARLA Pi0-CoT actor."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from flax import nnx

from openpi import transforms
from openpi.models.context_smoothing import ContextSmoothingConfig
from openpi.models.pi0_config import Pi0CoTConfig
from openpi.models.tokenizer import CoTPaligemmaTokenizer
from openpi.policies.steervla_policy import SteerVLAInputs, SteerVLAOutputs
from openpi.training import optimizer as _optimizer, weight_loaders
from openpi.shared import nnx_utils


@dataclass(frozen=True)
class DataConfig:
    asset_id: str
    data_transforms: transforms.Group
    model_transforms: transforms.Group
    steervla_include_ego_history: bool
    steervla_proprio_norm: bool
    use_quantile_norm: bool = True


@dataclass(frozen=True)
class PolicyDataConfig:
    asset_id: str = 'steervla_simlingo_cot'
    include_ego_history: bool = True
    speed_in_prompt: bool = True
    proprio_norm: bool = True
    action_dim: int = 4
    output_action_format: str = 'DELTA_XY_T_DELTA_XY_SPACE'
    hl_cot_reasoning_key: str = 'gemini_refined_label'

    def create(self, assets_dirs: Path, model: Pi0CoTConfig) -> DataConfig:
        # Both actor entry points load normalization stats from the checkpoint itself.
        tokenizer = CoTPaligemmaTokenizer(
            max_prompt_len=model.max_token_len,
            max_subtask_len=model.max_subtask_len,
            max_reasoning_len=model.max_reasoning_len,
            max_fast_len=model.max_fast_len,
            use_fast_tokens=model.use_fast_tokens,
        )
        return DataConfig(
            asset_id=self.asset_id,
            data_transforms=transforms.Group(
                inputs=[
                    SteerVLAInputs(
                        model_type=model.model_type,
                        speed_in_prompt=self.speed_in_prompt,
                        include_ego_history=self.include_ego_history,
                        proprio_norm=False,
                        image_keys=model.image_keys,
                    )
                ],
                outputs=[SteerVLAOutputs(action_dim=self.action_dim)],
            ),
            model_transforms=transforms.Group(
                inputs=[
                    transforms.ResizeImages(224, 224),
                    transforms.PadStatesAndActions(model.action_dim),
                    transforms.TokenizeCoTPrompt(tokenizer, prompt_state_dim=8 if self.include_ego_history else 2),
                ]
            ),
            steervla_include_ego_history=self.include_ego_history,
            steervla_proprio_norm=self.proprio_norm,
        )


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model: Pi0CoTConfig
    data: PolicyDataConfig
    weight_loader: weight_loaders.WeightLoader = field(default_factory=weight_loaders.NoOpWeightLoader)
    lr_schedule: _optimizer.LRScheduleConfig = field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99
    freeze_filter: nnx.filterlib.Filter = field(default_factory=nnx.Nothing)
    policy_metadata: dict | None = None

    @property
    def assets_dirs(self) -> Path:
        return Path('assets', self.name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))


_CONFIGS = {
    config.name: config
    for config in (
        TrainConfig(
            name='pi05_steervla_cot_fast',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=112,
                max_subtask_len=48,
                max_reasoning_len=96,
                max_fast_len=64,
                cot_loss_weight=1.0,
                use_fast_tokens=True,
                knowledge_insulation=False,
            ),
            data=PolicyDataConfig(include_ego_history=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=0.0001, decay_steps=100000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=112,
                max_subtask_len=48,
                max_reasoning_len=96,
                cot_loss_weight=1.0,
                knowledge_insulation=False,
            ),
            data=PolicyDataConfig(include_ego_history=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=0.0001, decay_steps=100000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_ki',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=112,
                max_subtask_len=48,
                max_reasoning_len=96,
                cot_loss_weight=1.0,
                knowledge_insulation=True,
            ),
            data=PolicyDataConfig(include_ego_history=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=0.0001, decay_steps=100000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_ki_inference',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=112,
                max_subtask_len=48,
                max_reasoning_len=96,
                cot_loss_weight=1.0,
                knowledge_insulation=True,
                inference_image_keys=('base_0_rgb',),
            ),
            data=PolicyDataConfig(include_ego_history=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=0.0001, decay_steps=100000, decay_lr=1e-05
            ),
            freeze_filter=nnx.Not(nnx_utils.PathRegex('.*(action_out_proj|time_mlp).*')),
            ema_decay=None,
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_ego_history',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
            ),
            data=PolicyDataConfig(proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_no_ego_history',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cast_hl_finetune',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=100, peak_lr=5e-06, decay_steps=2000, decay_lr=1e-06
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cast_hl_finetune_cot_only',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=1.0,
                knowledge_insulation=False,
                use_fast_tokens=False,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=100, peak_lr=5e-06, decay_steps=2000, decay_lr=1e-06
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cast_hl_wall1095_500',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=1.0,
                knowledge_insulation=False,
                use_fast_tokens=False,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=20, peak_lr=1e-06, decay_steps=300, decay_lr=1e-07),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_commentary',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False, hl_cot_reasoning_key='commentary'),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_norm',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=72,
                max_subtask_len=40,
                max_reasoning_len=56,
                max_fast_len=48,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
                image_keys=('base_0_rgb',),
            ),
            data=PolicyDataConfig(
                include_ego_history=False, proprio_norm=False, asset_id='steervla_simlingo_cot_normed'
            ),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_norm_ll_heavy',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=72,
                max_subtask_len=40,
                max_reasoning_len=56,
                max_fast_len=48,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
                image_keys=('base_0_rgb',),
            ),
            data=PolicyDataConfig(
                include_ego_history=False, proprio_norm=False, asset_id='steervla_simlingo_cot_normed'
            ),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_ll_heavy',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=72,
                max_subtask_len=40,
                max_reasoning_len=56,
                max_fast_len=48,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
                image_keys=('base_0_rgb',),
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
        TrainConfig(
            name='pi05_steervla_cot_simplified_reasoning_no_attention',
            model=Pi0CoTConfig(
                action_dim=32,
                action_horizon=10,
                max_token_len=200,
                max_subtask_len=64,
                max_reasoning_len=64,
                cot_loss_weight=0.1,
                knowledge_insulation=False,
                use_fast_tokens=True,
                action_attend_subtask=False,
            ),
            data=PolicyDataConfig(include_ego_history=False, proprio_norm=False),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=1000, peak_lr=2e-05, decay_steps=200000, decay_lr=1e-05
            ),
        ),
    )
}

_csp_base = _CONFIGS['pi05_steervla_cot_simplified_reasoning']
_csp_name = 'pi05_steervla_cot_simplified_reasoning_csp'
_CONFIGS[_csp_name] = replace(
    _csp_base,
    name=_csp_name,
    model=replace(_csp_base.model, context_smoothing=ContextSmoothingConfig()),
)


def get_config(name: str) -> TrainConfig:
    try:
        return _CONFIGS[name]
    except KeyError:
        raise ValueError(f'Unknown CARLA Pi0-CoT checkpoint config {name!r}.') from None

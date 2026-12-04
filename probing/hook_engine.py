"""Unified PyTorch Forward-Hook & Causal Intervention Engine for Track A and Track B."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class InterventionSpec:
    module_name: str
    mode: str = "none"  # none | zero_ablation | mean_ablation | steering | conditional_gate | random_ablation
    neuron_indices: Optional[List[int]] = None
    cs_pass_mean: Optional[torch.Tensor] = None
    steering_vector: Optional[torch.Tensor] = None
    alpha: float = 1.0
    gate_threshold: Optional[float] = None
    gate_metric: str = "am_lm_divergence"
    lock_blank_logit: bool = False
    blank_id: int = 0


class NeuronHookManager:
    """Model-agnostic hook manager for recording, causal attribution, and interventions."""

    def __init__(
        self,
        model: nn.Module,
        record_modules: Optional[Sequence[str]] = None,
        interventions: Optional[Sequence[InterventionSpec]] = None,
        retain_grad: bool = False,
        track_am_lm_stats: bool = False,
        blank_id: int = 0,
        measure_drift: bool = True,
    ) -> None:
        self.model = model
        self.record_modules = list(record_modules or [])
        self.interventions = [spec for spec in (interventions or []) if spec.mode != "none"]
        self.retain_grad = bool(retain_grad)
        self.track_am_lm_stats = bool(track_am_lm_stats)
        self.blank_id = int(blank_id)
        self.measure_drift = bool(measure_drift)

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._bypass: bool = False
        self._in_joiner_pre: bool = False
        self._pending_clean_blank: Optional[torch.Tensor] = None

        self.recorded: Dict[str, List[torch.Tensor]] = {m: [] for m in self.record_modules}
        self._latest_am: Optional[torch.Tensor] = None
        self._latest_lm: Optional[torch.Tensor] = None
        self.am_norms: List[float] = []
        self.lm_norms: List[float] = []
        self.am_lm_divergences: List[float] = []
        self.blank_logit_drifts: List[float] = []
        self.gated_trigger_count: int = 0
        self.gated_total_count: int = 0

        self._intervene_map: Dict[str, List[InterventionSpec]] = {}
        for spec in self.interventions:
            self._intervene_map.setdefault(spec.module_name, []).append(spec)

        self._any_lock_blank = any(spec.lock_blank_logit for spec in self.interventions)
        self._has_encoder_intervention = any(
            spec.module_name.startswith("encoder.") for spec in self.interventions
        )
        self._tensor_cache: Dict[tuple, Any] = {}

    def needs_clean_blank_ref(self) -> bool:
        return bool(self.interventions) and (self._any_lock_blank or self.measure_drift)

    def reset_buffers(self) -> None:
        for k in self.recorded:
            self.recorded[k].clear()
        self._latest_am = None
        self._latest_lm = None
        self._pending_clean_blank = None

    def pop_recorded(self) -> Dict[str, List[torch.Tensor]]:
        out = {k: list(v) for k, v in self.recorded.items()}
        for k in self.recorded:
            self.recorded[k].clear()
        return out

    def mean_blank_logit_drift(self) -> float:
        if not self.blank_logit_drifts:
            return 0.0
        return float(sum(self.blank_logit_drifts) / len(self.blank_logit_drifts))

    @torch.no_grad()
    def prepare_clean_blank_logit(
        self,
        model: nn.Module,
        clean_enc_out: torch.Tensor,
        dec_out: torch.Tensor,
        blank_id: int = 0,
    ) -> None:
        """Compute exact pre-intervention blank logit for drift measurement and --lock-blank-logit."""
        prev = self._bypass
        self._bypass = True
        try:
            ref_logits = model.joiner(clean_enc_out, dec_out, project_input=True)
            self._pending_clean_blank = ref_logits[..., blank_id].detach()
        finally:
            self._bypass = prev

    def _compute_am_lm_divergence(self) -> Optional[torch.Tensor]:
        if self._latest_am is None or self._latest_lm is None:
            return None
        am_b, lm_b = torch.broadcast_tensors(self._latest_am.float(), self._latest_lm.float())
        cos = F.cosine_similarity(am_b, lm_b, dim=-1)
        return 1.0 - cos  # in [0, 2], higher means AM and LM disagree more

    def _get_cached_idx(self, spec: InterventionSpec, dev: torch.device) -> torch.Tensor:
        key = ("idx", id(spec), str(dev))
        t = self._tensor_cache.get(key)
        if t is None:
            t = torch.tensor(spec.neuron_indices, dtype=torch.long, device=dev)
            self._tensor_cache[key] = t
        return t

    def _get_cached_vec(
        self, kind: str, src: torch.Tensor, spec: InterventionSpec, out_dim: int, dev: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        key = (kind, id(spec), out_dim, str(dev), str(dtype))
        t = self._tensor_cache.get(key)
        if t is None:
            v = src.to(device=dev, dtype=dtype)
            if spec.neuron_indices and v.numel() == out_dim:
                v = v[self._get_cached_idx(spec, dev)]
            self._tensor_cache[key] = v
            t = v
        return t

    def _apply_intervention(self, tensor: torch.Tensor, spec: InterventionSpec) -> torch.Tensor:
        out = tensor.clone()
        dev = out.device
        dtype = out.dtype

        if spec.mode in ("zero_ablation", "random_ablation"):
            if spec.neuron_indices:
                idx = self._get_cached_idx(spec, dev)
                out[..., idx] = 0.0
            return out

        if spec.mode == "mean_ablation":
            if spec.neuron_indices and spec.cs_pass_mean is not None:
                idx = self._get_cached_idx(spec, dev)
                mean_vals = self._get_cached_vec("mean", spec.cs_pass_mean, spec, out.shape[-1], dev, dtype)
                out[..., idx] = mean_vals
            return out

        if spec.mode == "steering":
            if spec.steering_vector is not None:
                v_sub = self._get_cached_vec("steer", spec.steering_vector, spec, out.shape[-1], dev, dtype) * float(spec.alpha)
                if spec.neuron_indices:
                    idx = self._get_cached_idx(spec, dev)
                    out[..., idx] = out[..., idx] - v_sub
                else:
                    out = out - v_sub
            return out

        if spec.mode == "conditional_gate":
            div = self._compute_am_lm_divergence()
            thresh = 0.8 if spec.gate_threshold is None else float(spec.gate_threshold)
            if div is None:
                mask = torch.ones(out.shape[:-1], dtype=torch.bool, device=dev)
            else:
                mask = div.to(dev) >= thresh
                if mask.shape != out.shape[:-1]:
                    mask = torch.broadcast_to(mask, out.shape[:-1])
            self.gated_total_count += int(mask.numel())
            self.gated_trigger_count += int(mask.sum().item())
            if not bool(mask.any().item()):
                return out

            edited = out.clone()
            if spec.steering_vector is not None:
                v_sub = self._get_cached_vec("steer", spec.steering_vector, spec, out.shape[-1], dev, dtype) * float(spec.alpha)
                if spec.neuron_indices:
                    idx = self._get_cached_idx(spec, dev)
                    edited[..., idx] = edited[..., idx] - v_sub
                else:
                    edited = edited - v_sub
            elif spec.neuron_indices and spec.cs_pass_mean is not None:
                idx = self._get_cached_idx(spec, dev)
                mean_vals = self._get_cached_vec("mean", spec.cs_pass_mean, spec, out.shape[-1], dev, dtype)
                edited[..., idx] = mean_vals

            return torch.where(mask.unsqueeze(-1), edited, out)

        raise ValueError(f"Unknown intervention mode: {spec.mode}")

    def _make_hook(self, module_name: str):
        need_record = module_name in self.recorded
        specs = self._intervene_map.get(module_name, [])

        def hook(_mod: nn.Module, _inputs, output: torch.Tensor):
            if self._bypass:
                return output

            edited = output
            if specs:
                for spec in specs:
                    edited = self._apply_intervention(edited, spec)

            if need_record:
                if self.retain_grad:
                    if edited.requires_grad:
                        edited.retain_grad()
                    self.recorded[module_name].append(edited)
                else:
                    self.recorded[module_name].append(edited.detach())

            if module_name == "joiner.hook_am":
                self._latest_am = edited.detach()
                if self.track_am_lm_stats:
                    self.am_norms.append(float(edited.detach().float().norm(dim=-1).mean().item()))
            elif module_name == "joiner.hook_lm":
                self._latest_lm = edited.detach()
                if self.track_am_lm_stats:
                    self.lm_norms.append(float(edited.detach().float().norm(dim=-1).mean().item()))
                    div = self._compute_am_lm_divergence()
                    if div is not None:
                        self.am_lm_divergences.append(float(div.mean().item()))

            return edited

        return hook

    def _make_joiner_pre_hook(self):
        def pre_hook(_mod: nn.Module, args, kwargs):
            if self._bypass or self._in_joiner_pre:
                return None
            if not self.interventions or self._has_encoder_intervention:
                return None
            if self._pending_clean_blank is not None:
                return None
            if len(args) >= 2:
                enc_out, dec_out = args[0], args[1]
                proj = kwargs.get("project_input", args[2] if len(args) > 2 else True)
                self._in_joiner_pre = True
                prev = self._bypass
                self._bypass = True
                try:
                    with torch.no_grad():
                        ref_logits = self.model.joiner(enc_out, dec_out, project_input=proj)
                        self._pending_clean_blank = ref_logits[..., self.blank_id].detach()
                finally:
                    self._bypass = prev
                    self._in_joiner_pre = False
            return None

        return pre_hook

    def _make_output_linear_hook(self):
        def out_hook(_mod: nn.Module, _inputs, output: torch.Tensor):
            if self._bypass or self._pending_clean_blank is None:
                return output
            clean_blank = self._pending_clean_blank.to(device=output.device, dtype=output.dtype)
            self._pending_clean_blank = None
            intervened_blank = output[..., self.blank_id].detach()
            drift = float((intervened_blank.float() - clean_blank.float()).mean().item())
            self.blank_logit_drifts.append(drift)
            if self._any_lock_blank:
                locked = output.clone()
                locked[..., self.blank_id] = clean_blank
                return locked
            return output

        return out_hook

    def __enter__(self) -> "NeuronHookManager":
        hook_modules = set(self.record_modules) | set(self._intervene_map.keys())
        need_am_lm = self.track_am_lm_stats or any(s.mode == "conditional_gate" for s in self.interventions)
        if need_am_lm:
            hook_modules.add("joiner.hook_am")
            hook_modules.add("joiner.hook_lm")

        for name in sorted(hook_modules):
            submod = self.model.get_submodule(name)
            self._handles.append(submod.register_forward_hook(self._make_hook(name)))

        if self.interventions and (self._any_lock_blank or self.measure_drift):
            self._handles.append(
                self.model.joiner.register_forward_pre_hook(self._make_joiner_pre_hook(), with_kwargs=True)
            )
            self._handles.append(
                self.model.joiner.output_linear.register_forward_hook(self._make_output_linear_hook())
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.reset_buffers()

"""
Domain-Specific BatchNorm (DSBN)

This file adapts the simple DSBN idea from:
https://github.com/woozch/DSBN/blob/master/model/dsbn.py

Key difference for this repo:
- ATCoN/TRN forward signatures do not carry (x, domain_label) tuples.
- We therefore expose a DSBN module that can be switched via `set_domain(...)`
  (or passing `domain_id` into forward).
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple, Union

import torch
from torch import nn


DomainId = Union[int, torch.Tensor]


def _normalize_domain_id(domain_id: Optional[DomainId]) -> int:
	if domain_id is None:
		return 0
	if isinstance(domain_id, int):
		return domain_id
	# Tensor: allow scalar or shape [B]
	if not torch.is_tensor(domain_id):
		raise TypeError(f"domain_id must be int or torch.Tensor, got {type(domain_id)}")
	if domain_id.numel() == 0:
		raise ValueError("domain_id tensor is empty")
	return int(domain_id.view(-1)[0].item())


class _DomainSpecificBatchNorm(nn.Module):
	"""
	Like woozch/DSBN: maintain one BN per domain.

	We keep `bns` naming to match the original file's semantics.
	"""

	def __init__(
		self,
		num_features: int,
		num_domains: int,
		bn_ctor,
		eps: float = 1e-5,
		momentum: float = 0.1,
		affine: bool = True,
		track_running_stats: bool = True,
	):
		super().__init__()
		if num_domains <= 0:
			raise ValueError(f"num_domains must be positive, got {num_domains}")
		self.num_features = int(num_features)
		self.num_domains = int(num_domains)
		self.bns = nn.ModuleList(
			[
				bn_ctor(
					num_features,
					eps=eps,
					momentum=momentum,
					affine=affine,
					track_running_stats=track_running_stats,
				)
				for _ in range(num_domains)
			]
		)
		# Stored as python int intentionally (not a parameter/buffer).
		self._domain: int = 0

	def set_domain(self, domain_id: DomainId) -> None:
		d = _normalize_domain_id(domain_id)
		if d < 0 or d >= self.num_domains:
			raise ValueError(f"domain_id out of range: {d} not in [0, {self.num_domains})")
		self._domain = d

	def reset_running_stats(self) -> None:
		for bn in self.bns:
			bn.reset_running_stats()

	def reset_parameters(self) -> None:
		for bn in self.bns:
			bn.reset_parameters()

	def _select_bn(self, domain_id: Optional[DomainId]) -> nn.Module:
		if domain_id is None:
			d = self._domain
		else:
			d = _normalize_domain_id(domain_id)
		if d < 0 or d >= self.num_domains:
			raise ValueError(f"domain_id out of range: {d} not in [0, {self.num_domains})")
		return self.bns[d]


class DomainSpecificBatchNorm2d(_DomainSpecificBatchNorm):
	def __init__(
		self,
		num_features: int,
		num_domains: int,
		eps: float = 1e-5,
		momentum: float = 0.1,
		affine: bool = True,
		track_running_stats: bool = True,
	):
		super().__init__(
			num_features=num_features,
			num_domains=num_domains,
			bn_ctor=nn.BatchNorm2d,
			eps=eps,
			momentum=momentum,
			affine=affine,
			track_running_stats=track_running_stats,
		)

	def forward(self, x: torch.Tensor, domain_id: Optional[DomainId] = None) -> torch.Tensor:
		if x.dim() != 4:
			raise ValueError(f"expected 4D input (got {x.dim()}D input)")
		return self._select_bn(domain_id)(x)


class DomainSpecificBatchNorm3d(_DomainSpecificBatchNorm):
	def __init__(
		self,
		num_features: int,
		num_domains: int,
		eps: float = 1e-5,
		momentum: float = 0.1,
		affine: bool = True,
		track_running_stats: bool = True,
	):
		super().__init__(
			num_features=num_features,
			num_domains=num_domains,
			bn_ctor=nn.BatchNorm3d,
			eps=eps,
			momentum=momentum,
			affine=affine,
			track_running_stats=track_running_stats,
		)

	def forward(self, x: torch.Tensor, domain_id: Optional[DomainId] = None) -> torch.Tensor:
		if x.dim() != 5:
			raise ValueError(f"expected 5D input (got {x.dim()}D input)")
		return self._select_bn(domain_id)(x)


def set_dsbn_domain(model: nn.Module, domain_id: DomainId) -> None:
	"""Set domain_id for all DSBN modules in a network."""
	for m in model.modules():
		if isinstance(m, (DomainSpecificBatchNorm2d, DomainSpecificBatchNorm3d)):
			m.set_domain(domain_id)


def _copy_bn_stats(src_bn: nn.Module, dst_bn: nn.Module) -> None:
	# weight / bias
	if getattr(src_bn, "affine", False) and getattr(dst_bn, "affine", False):
		if src_bn.weight is not None and dst_bn.weight is not None:
			dst_bn.weight.data.copy_(src_bn.weight.data)
		if src_bn.bias is not None and dst_bn.bias is not None:
			dst_bn.bias.data.copy_(src_bn.bias.data)
	# running stats
	if getattr(src_bn, "track_running_stats", False) and getattr(dst_bn, "track_running_stats", False):
		if getattr(src_bn, "running_mean", None) is not None and getattr(dst_bn, "running_mean", None) is not None:
			dst_bn.running_mean.data.copy_(src_bn.running_mean.data)
		if getattr(src_bn, "running_var", None) is not None and getattr(dst_bn, "running_var", None) is not None:
			dst_bn.running_var.data.copy_(src_bn.running_var.data)
		# num_batches_tracked exists for PyTorch BN
		if hasattr(src_bn, "num_batches_tracked") and hasattr(dst_bn, "num_batches_tracked"):
			dst_bn.num_batches_tracked.data.copy_(src_bn.num_batches_tracked.data)


def convert_bn_to_dsbn(model: nn.Module, num_domains: int = 2, inplace: bool = True) -> nn.Module:
	"""
	Recursively replace BatchNorm2d/3d with DSBN (keeping original hyperparams).

	Note: to keep pretrained loading unchanged, call this AFTER loading pretrained weights.
	"""
	if not inplace:
		import copy

		model = copy.deepcopy(model)

	def _convert(module: nn.Module) -> None:
		for name, child in list(module.named_children()):
			# Recurse first
			_convert(child)

			if isinstance(child, nn.BatchNorm2d):
				dsbn = DomainSpecificBatchNorm2d(
					num_features=child.num_features,
					num_domains=num_domains,
					eps=child.eps,
					momentum=child.momentum,
					affine=child.affine,
					track_running_stats=child.track_running_stats,
				)
				# Copy stats/params to every domain BN
				for bn in dsbn.bns:
					_copy_bn_stats(child, bn)
				setattr(module, name, dsbn)
			elif isinstance(child, nn.BatchNorm3d):
				dsbn = DomainSpecificBatchNorm3d(
					num_features=child.num_features,
					num_domains=num_domains,
					eps=child.eps,
					momentum=child.momentum,
					affine=child.affine,
					track_running_stats=child.track_running_stats,
				)
				for bn in dsbn.bns:
					_copy_bn_stats(child, bn)
				setattr(module, name, dsbn)

	_convert(model)
	return model


_DSBN_KEY_RE = re.compile(
	r"^(?P<prefix>.+?)\.bns\.(?P<idx>\d+)\.(?P<suffix>weight|bias|running_mean|running_var|num_batches_tracked)$"
)


def adapt_state_dict_for_dsbn(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
	"""
	Compatibility helper:
	If current model expects DSBN keys (...bns.<d>....) but checkpoint has plain BN keys,
	expand/copy those BN tensors into every DSBN slot that is missing.
	"""
	out: Dict[str, torch.Tensor] = dict(state_dict)
	model_keys = list(model.state_dict().keys())
	for k in model_keys:
		if k in out:
			continue
		m = _DSBN_KEY_RE.match(k)
		if not m:
			continue
		plain_key = f"{m.group('prefix')}.{m.group('suffix')}"
		if plain_key in state_dict:
			out[k] = state_dict[plain_key]
	return out


"""
Heterogeneous Graph Attention Encoder (Platform LandIntel land domain).
Author: Lead AI Solutions Architect
Description:
Processes macro-regional land data. Uses the GATv2 / RGCN attention
architecture to reward parcel "development density" (FAR realisation +
rezoning uplift) and proximity to predictive catalysts (transit nodes,
ports, SEZs). The message-passing code is the faithful Platform encoder;
only the input feature/taxonomy labels are land-domain. Retraining
against true land features is deferred.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, RGCNConv

from src.config.acceleration import (
    autocast_context,
    get_acceleration_profile,
    maybe_compile_module,
    synchronize,
)
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import config
from src.neural_graphs.dataset_builder import GraphDatasetBuilder

logger = get_logger("HeterogeneousGAT")


def _triton_available() -> bool:
    """Check whether a working Triton installation exists (required by torch.compile)."""
    try:
        import triton  # noqa: F401
        return True
    except (ImportError, ModuleNotFoundError):
        return False


def should_compile_gat(acceleration_profile) -> bool:
    """Gate torch.compile for the GAT runtime on known-stable profiles only."""

    if not acceleration_profile.enabled or not acceleration_profile.compile_enabled:
        return False
    if acceleration_profile.device_type != "cuda":
        return False
    if acceleration_profile.device_type == "cuda" and acceleration_profile.tf32_enabled:
        return False
    if not _triton_available():
        logger.info("torch.compile disabled: Triton is not installed. Running in eager float32 mode.")
        return False
    return True


class TemporalEncoder(nn.Module):
    """Roadmap 2.3 (Step 14) — TGN-lite 1D conv over the monthly index.

    Takes a `[N, 12]` tensor of per-node monthly seasonality indices
    (mean ≈ 1.0) and emits a `[N, temporal_embed_dim]` tensor that the
    GAT encoder concatenates with the static node-feature vector
    before message passing. The head is intentionally small (two 1D
    convs + a tanh) so it adds negligible parameters relative to the
    GATv2Conv layers.

    Tanh on the final layer keeps activations bounded — important when
    the static features are unnormalized (CAPEX, prices) so the
    temporal contribution doesn't drown them out.
    """

    def __init__(
        self,
        *,
        temporal_dim: int = 12,
        hidden_channels: int = 8,
        embed_dim: int = 8,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.temporal_dim = int(temporal_dim)
        # Two 1D conv layers — first widens to `hidden_channels`,
        # second collapses to a 1-channel summary. Kernel 3 captures
        # local seasonal trends (e.g. quarterly bumps); padding 1
        # preserves the 12-month length so the final aggregate sees the
        # whole signal at once.
        self.conv1 = nn.Conv1d(1, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(hidden_channels, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        # Linear collapse to the requested embedding dim. Keeps the
        # head deterministically sized regardless of conv hyperparams.
        self.project = nn.Linear(self.temporal_dim, int(embed_dim))
        self.embed_dim = int(embed_dim)

    def forward(self, monthly_index: torch.Tensor) -> torch.Tensor:
        # `monthly_index`: [N, 12] → reshape to [N, 1, 12] for Conv1d.
        if monthly_index.dim() != 2 or monthly_index.size(1) != self.temporal_dim:
            raise ValueError(
                f"TemporalEncoder expects [N, {self.temporal_dim}]; got {tuple(monthly_index.shape)}"
            )
        z = monthly_index.unsqueeze(1)
        z = F.elu(self.conv1(z))
        z = self.conv2(z)
        # Collapse channel dim → [N, 12]
        z = z.squeeze(1)
        # Center on the mean-1.0 prior so a flat seasonality maps to a
        # near-zero embedding (the encoder neither helps nor hurts).
        z = z - z.mean(dim=1, keepdim=True)
        z = torch.tanh(self.project(z))
        return z


class PhysicsInformedGAT(nn.Module):
    """
    Heterogeneous Graph Attention Network that learns logistical chemistry.
    Input Feature Vector (X): [Primary_Parcel_Signal, Secondary_Parcel_Signal, Is_Catalyst, Centrality]

    Roadmap 2.3 (Step 14) — when `temporal_dim > 0`, the encoder
    concatenates a small temporal embedding (derived from the 12-month
    seasonality index via `TemporalEncoder`) with the static `x` tensor
    before message passing. Default `temporal_dim=0` reproduces the
    pre-Step-14 architecture exactly.
    """
    def __init__(
        self,
        num_features: int = 12,
        hidden_dim: int = 64,
        heads: int = 4,
        *,
        temporal_dim: int = 0,
        temporal_embed_dim: int = 8,
    ):
        super(PhysicsInformedGAT, self).__init__()
        self.num_features = int(num_features)
        self.temporal_dim = int(temporal_dim)
        self.temporal_embed_dim = int(temporal_embed_dim) if temporal_dim > 0 else 0
        self.temporal_encoder: TemporalEncoder | None = None
        effective_in_features = self.num_features
        if self.temporal_dim > 0:
            self.temporal_encoder = TemporalEncoder(
                temporal_dim=self.temporal_dim,
                embed_dim=self.temporal_embed_dim,
            )
            effective_in_features += self.temporal_embed_dim

        # Message passing layers to aggregate regional logistical accessibility
        self.gat1 = GATv2Conv(effective_in_features, hidden_dim, heads=heads, edge_dim=1, concat=True)
        self.gat2 = GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=1, concat=False)

        self.synergy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.finance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 3),
        )

        self.target_c_n = config.Hyperparameters.TARGET_C_N_RATIO

    def forward(self, x, edge_index, edge_attr, *, temporal_features: torch.Tensor | None = None):
        # Roadmap 2.3 — when this model was constructed with a temporal
        # head (`temporal_dim > 0`), GAT1 expects `num_features +
        # temporal_embed_dim` inputs. We satisfy that contract in one
        # of two ways:
        #   • temporal_features provided → run the encoder, concat.
        #   • temporal_features missing  → concat a zero pad so the
        #     model still behaves correctly (an architecturally
        #     temporal model has to receive a temporal-shaped input).
        # When the model was built without a temporal head
        # (`temporal_dim == 0`, the legacy default), neither branch
        # runs and `x` flows through unchanged — bit-identical to the
        # pre-Step-14 forward path.
        if self.temporal_encoder is not None:
            if temporal_features is not None and temporal_features.numel() > 0:
                temporal_embed = self.temporal_encoder(temporal_features.float())
            else:
                temporal_embed = torch.zeros(
                    x.size(0), self.temporal_embed_dim, device=x.device, dtype=x.dtype,
                )
            x = torch.cat([x, temporal_embed], dim=1)

        # 1. Logistical Aggregation (Message Passing via Road Network)
        latent = self.gat1(x, edge_index, edge_attr)
        latent = F.elu(latent)
        latent = F.dropout(latent, p=0.2, training=self.training)

        latent = self.gat2(latent, edge_index, edge_attr)
        latent_embeddings = F.elu(latent)
        
        synergy_vars = torch.abs(self.synergy_head(latent_embeddings))
        finance_vars = torch.sigmoid(self.finance_head(latent_embeddings))
        agg_primary = synergy_vars[:, 0] + x[:, 0]
        agg_secondary = synergy_vars[:, 1] + x[:, 1]
        agg_port = synergy_vars[:, 2] + x[:, 2]

        # 3. Physics-Informed Scoring (The "Logistical Chemistry")
        total_parcel_signal = agg_primary + agg_secondary

        # Synergy: penalize a node that only carries one dominant land signal.
        # Ideal mix rewards parcels that balance the two dominant signals
        # (assembly diversity / mixed-use optionality).
        mix_ratio = agg_secondary / (total_parcel_signal + 1e-6)

        # Gaussian reward centered at a balanced mix (e.g., 30% secondary / 70% primary signal)
        optimal_mix = 0.3
        recipe_reward = torch.exp(-0.5 * ((mix_ratio - optimal_mix) / 0.15) ** 2)

        # Catalyst Gravity Reward: boost score if connected to transit / export catalysts
        port_reward = torch.tanh(agg_port)
        energy_reward = 0.5 * finance_vars[:, 0] + 0.5 * x[:, 4].clamp(min=0.0, max=1.0)
        gateway_reward = 0.5 * finance_vars[:, 1] + 0.5 * x[:, 5].clamp(min=0.0, max=1.0)
        sez_reward = 0.5 * finance_vars[:, 2] + 0.5 * x[:, 6].clamp(min=0.0, max=1.0)

        # Total heuristic score (Signal Volume * Mix Quality * Catalyst Proximity)
        volume_reward = torch.log1p(total_parcel_signal)
        synergy_score = volume_reward * recipe_reward * (1.0 + port_reward)
        finance_score = 0.4 * energy_reward + 0.35 * gateway_reward + 0.25 * sez_reward
        financial_scores = (0.6 * synergy_score) + (0.4 * finance_score)
        
        # Min-Max Normalization to [0, 1] range for the ALNS heuristic
        f_min, f_max = financial_scores.min(), financial_scores.max()
        financial_scores = (financial_scores - f_min) / (f_max - f_min + 1e-8)
        score_components = {
            "synergy_score": synergy_score.unsqueeze(1),
            "finance_score": finance_score.unsqueeze(1),
            "recipe_reward": recipe_reward.unsqueeze(1),
            "energy_reward": energy_reward.unsqueeze(1),
            "gateway_reward": gateway_reward.unsqueeze(1),
            "sez_reward": sez_reward.unsqueeze(1),
            "port_reward": port_reward.unsqueeze(1),
        }

        return financial_scores.unsqueeze(1), latent_embeddings, score_components


class HeterogeneousRGCN(nn.Module):
    """Roadmap 2.2 (Step 15) — RGCN backbone with type-specific message passing.

    Drop-in alternative to :class:`PhysicsInformedGAT`: same return contract
    ``(financial_scores, latent_embeddings, score_components)`` and the same
    physics-informed scoring head, so downstream callers (ALNS heuristic,
    score export, label resolver) don't need to branch on the encoder type.

    The two architectural differences vs. :class:`PhysicsInformedGAT` are:

      1. Message passing uses :class:`RGCNConv` with a *separate* learnable
         linear transform per edge relation id (``num_relations`` distinct
         transforms, basis-decomposed to keep the parameter count
         comparable to the GAT baseline). This is the core HetGNN
         hypothesis: a parcel-to-junction edge should carry different
         information than a catalyst-to-junction edge.

      2. The forward signature takes ``edge_type`` (long ``[E]``) instead
         of ``edge_attr`` (float ``[E, edge_dim]``). Edge weights are
         carried by the relation embedding, not a continuous edge feature,
         which is the standard RGCN formulation.

    Basis decomposition (``num_bases=4`` by default) regularises the
    relation-specific transforms by expressing each as a learned mixture
    of 4 shared basis matrices. For our 4-relation taxonomy this keeps
    parameter count flat vs. the GAT baseline while still allowing
    relation-specific routing.
    """

    def __init__(
        self,
        num_features: int = 12,
        hidden_dim: int = 64,
        *,
        num_relations: int = 4,
        num_bases: int = 4,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.hidden_dim = int(hidden_dim)
        self.num_relations = int(num_relations)
        # Basis count clamped to ``num_relations`` so we don't ask
        # RGCNConv to learn more bases than there are distinct relations.
        effective_bases = max(1, min(int(num_bases), int(num_relations)))
        self.num_bases = effective_bases

        self.rgcn1 = RGCNConv(
            in_channels=self.num_features,
            out_channels=self.hidden_dim,
            num_relations=self.num_relations,
            num_bases=self.num_bases,
        )
        self.rgcn2 = RGCNConv(
            in_channels=self.hidden_dim,
            out_channels=self.hidden_dim,
            num_relations=self.num_relations,
            num_bases=self.num_bases,
        )

        # Re-use the same physics-informed scoring head shape as
        # PhysicsInformedGAT — that head's invariants are baked into
        # downstream callers (3-dim synergy_vars + 3-dim finance_vars).
        self.synergy_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 3),
        )
        self.finance_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 3),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run RGCN message passing then the physics-informed scoring head.

        Parameters
        ----------
        x : torch.Tensor
            Static node-feature tensor ``[N, num_features]``. Identical
            schema to :class:`PhysicsInformedGAT` so a HetGNN model can
            consume the same dataset.
        edge_index : torch.Tensor
            ``[2, E]`` long tensor of edge endpoints (PyG convention).
        edge_type : torch.Tensor
            ``[E]`` long tensor of relation ids in ``[0, num_relations)``.
            Built by the dataset builder via
            :func:`dataset_builder._resolve_edge_relation_id`.
        """
        if edge_type.dim() != 1 or edge_type.size(0) != edge_index.size(1):
            raise ValueError(
                "HeterogeneousRGCN requires edge_type shape [E] aligned with "
                f"edge_index[:, :{edge_index.size(1)}]; got {tuple(edge_type.shape)}"
            )

        latent = self.rgcn1(x, edge_index, edge_type)
        latent = F.elu(latent)
        latent = F.dropout(latent, p=0.2, training=self.training)
        latent = self.rgcn2(latent, edge_index, edge_type)
        latent_embeddings = F.elu(latent)

        # ── Physics-informed scoring head ────────────────────────────
        # Identical to PhysicsInformedGAT so downstream consumers
        # (ALNS roulette, label resolver) see the same component dict.
        synergy_vars = torch.abs(self.synergy_head(latent_embeddings))
        finance_vars = torch.sigmoid(self.finance_head(latent_embeddings))
        agg_primary = synergy_vars[:, 0] + x[:, 0]
        agg_secondary = synergy_vars[:, 1] + x[:, 1]
        agg_port = synergy_vars[:, 2] + x[:, 2]
        total_parcel_signal = agg_primary + agg_secondary
        mix_ratio = agg_secondary / (total_parcel_signal + 1e-6)
        optimal_mix = 0.3
        recipe_reward = torch.exp(-0.5 * ((mix_ratio - optimal_mix) / 0.15) ** 2)
        port_reward = torch.tanh(agg_port)
        energy_reward = 0.5 * finance_vars[:, 0] + 0.5 * x[:, 4].clamp(min=0.0, max=1.0)
        gateway_reward = 0.5 * finance_vars[:, 1] + 0.5 * x[:, 5].clamp(min=0.0, max=1.0)
        sez_reward = 0.5 * finance_vars[:, 2] + 0.5 * x[:, 6].clamp(min=0.0, max=1.0)
        volume_reward = torch.log1p(total_parcel_signal)
        synergy_score = volume_reward * recipe_reward * (1.0 + port_reward)
        finance_score = 0.4 * energy_reward + 0.35 * gateway_reward + 0.25 * sez_reward
        financial_scores = (0.6 * synergy_score) + (0.4 * finance_score)
        f_min, f_max = financial_scores.min(), financial_scores.max()
        financial_scores = (financial_scores - f_min) / (f_max - f_min + 1e-8)
        score_components = {
            "synergy_score": synergy_score.unsqueeze(1),
            "finance_score": finance_score.unsqueeze(1),
            "recipe_reward": recipe_reward.unsqueeze(1),
            "energy_reward": energy_reward.unsqueeze(1),
            "gateway_reward": gateway_reward.unsqueeze(1),
            "sez_reward": sez_reward.unsqueeze(1),
            "port_reward": port_reward.unsqueeze(1),
        }
        return financial_scores.unsqueeze(1), latent_embeddings, score_components


def is_gnn_hetero_enabled() -> bool:
    """Mirror of :func:`dataset_builder.is_gnn_hetero_enabled` for the
    encoder side. Kept here as well so consumers that import the encoder
    don't need to also import the dataset builder just to check the flag.
    """
    raw = os.getenv("REOS_GNN_HETERO", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def build_hetero_encoder_from_data(
    data,
    *,
    hidden_dim: int = 64,
    num_bases: int | None = None,
) -> HeterogeneousRGCN:
    """Factory that constructs a :class:`HeterogeneousRGCN` from a PyG
    ``Data`` object that was built with ``REOS_GNN_HETERO=1``.

    Reads ``data.x.shape[1]`` for the input feature dim and
    ``data.num_edge_relations`` for the relation count. Falls back to
    safe defaults so the factory never raises on a partially-populated
    Data object (relevant when the legacy builder is in play).
    """
    num_features = int(getattr(data, "x", torch.zeros(0, 12)).shape[1]) if hasattr(data, "x") else 12
    num_relations = int(getattr(data, "num_edge_relations", 4))
    bases = num_bases if num_bases is not None else num_relations
    return HeterogeneousRGCN(
        num_features=num_features,
        hidden_dim=hidden_dim,
        num_relations=num_relations,
        num_bases=bases,
    )


class ContrastiveProjectionHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialFinancialEncoder:
    def __init__(self, run_context: RunContext | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.acceleration_profile = get_acceleration_profile()
        self.device = self.acceleration_profile.device
        self.runtime_device = self.device
        self.output_embeddings = self.run_context.processed_dir / "node_financial_scores.pt"
        self.dataset_builder = GraphDatasetBuilder(run_context=self.run_context)
        self.execution_metadata = self.acceleration_profile.to_metadata()
        self.contrastive_epochs = 4
        self.contrastive_temperature = 0.20
        self.pretraining_mode = "graphcl_short"
        self.transfer_non_blocking = self.acceleration_profile.device_type == "cuda"
        if self.acceleration_profile.device_type == "mps":
            # PyTorch Geometric remains unstable on MPS for this graph path; keep the pipeline alive via CPU fallback.
            self.runtime_device = torch.device("cpu")
            self.execution_metadata["runtime_device"] = "cpu"
            self.execution_metadata["runtime_fallback"] = "mps_to_cpu_for_pyg_stability"
        else:
            self.execution_metadata["runtime_device"] = self.runtime_device.type

    def _move_data_to_device(self, data):
        if self.transfer_non_blocking and hasattr(data, "pin_memory"):
            data = data.pin_memory()
        return data.to(self.runtime_device, non_blocking=self.transfer_non_blocking)

    def _forward_pass(self, model: nn.Module, data):
        use_amp = self.runtime_device.type == "cuda" and self.acceleration_profile.enabled and self.acceleration_profile.amp_enabled
        x = data.x.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking)
        edge_index = data.edge_index.to(device=self.runtime_device, non_blocking=self.transfer_non_blocking)
        edge_attr = data.edge_attr.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking)

        def _run_forward(amp_enabled: bool):
            with torch.inference_mode():
                with autocast_context(self.acceleration_profile, enabled=amp_enabled):
                    return model(x, edge_index, edge_attr)

        try:
            return _run_forward(use_amp)
        except RuntimeError as exc:
            if use_amp:
                logger.warning(
                    "Reduced-precision CUDA inference failed. Retrying in eager float32 mode. Error: %s",
                    exc,
                )
                return _run_forward(False)
            raise

    def _node_contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        logits = torch.matmul(z1, z2.T) / max(float(temperature), 1e-6)
        labels = torch.arange(z1.shape[0], device=logits.device)
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_a + loss_b)

    def _contrastive_pretrain(self, encoder: PhysicsInformedGAT, data) -> float:
        projection_head = ContrastiveProjectionHead(hidden_dim=64).to(self.runtime_device)
        optimizer = torch.optim.Adam(list(encoder.parameters()) + list(projection_head.parameters()), lr=1e-3)
        encoder.train()
        projection_head.train()
        final_loss = 0.0

        for epoch in range(self.contrastive_epochs):
            view_a = self._move_data_to_device(self.dataset_builder.augment_view(data.cpu(), seed=epoch + 11))
            view_b = self._move_data_to_device(self.dataset_builder.augment_view(data.cpu(), seed=epoch + 97))
            optimizer.zero_grad(set_to_none=True)
            _, latent_a, _ = encoder(
                view_a.x.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking),
                view_a.edge_index.to(device=self.runtime_device, non_blocking=self.transfer_non_blocking),
                view_a.edge_attr.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking),
            )
            _, latent_b, _ = encoder(
                view_b.x.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking),
                view_b.edge_index.to(device=self.runtime_device, non_blocking=self.transfer_non_blocking),
                view_b.edge_attr.to(device=self.runtime_device, dtype=torch.float32, non_blocking=self.transfer_non_blocking),
            )
            z1 = projection_head(latent_a)
            z2 = projection_head(latent_b)
            loss = self._node_contrastive_loss(z1, z2, self.contrastive_temperature)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().cpu().item())

        encoder.eval()
        projection_head.eval()
        return final_loss

    def execute(self):
        """Orchestrates the neural encoding phase."""
        logger.info(
            "Initializing Physics-Informed GAT Encoder with acceleration profile: %s | runtime_device=%s",
            self.acceleration_profile.summary(),
            self.runtime_device,
        )

        # Ingesta del grafo métrico con los datos reales del operador (Paso 2.1)
        base_data = self.dataset_builder.build_from_metric_graph()
        data = self._move_data_to_device(base_data)

        eager_model = PhysicsInformedGAT(num_features=int(data.x.shape[1])).to(self.runtime_device)

        # TD-008 — optional warm-start from a versioned checkpoint. The
        # registry/training pipeline (`scripts/train_gatv2.py`) produces
        # weight files under `data/models/gatv2/v_<ts>/`; setting
        # `REOS_GATV2_LOAD_LATEST=1` makes inference start from those
        # weights instead of cold-initializing. Defaults to OFF so the
        # legacy contrastive-only path remains the documented baseline.
        warm_start_meta: dict[str, str | bool | None] = {"loaded": False}
        if os.getenv("REOS_GATV2_LOAD_LATEST", "0").strip() in {"1", "true", "yes", "on"}:
            try:
                from src.neural_graphs.model_registry import GATv2ModelRegistry

                registry = GATv2ModelRegistry()
                registered = registry.load_into(eager_model.cpu(), strict=False)
                eager_model = eager_model.to(self.runtime_device)
                if registered is not None:
                    warm_start_meta = {
                        "loaded": True,
                        "version": registered.version,
                        "training_source": registered.manifest.training_source,
                        "validation_loss": registered.manifest.validation_loss,
                        "samples_seen": registered.manifest.samples_seen,
                    }
                    logger.info(
                        "GATv2 warm-started from registered model %s (source=%s, val_loss=%s)",
                        registered.version,
                        registered.manifest.training_source,
                        registered.manifest.validation_loss,
                    )
                else:
                    warm_start_meta = {"loaded": False, "reason": "no_registered_version"}
                    logger.info(
                        "REOS_GATV2_LOAD_LATEST set but no registered version found; cold-initializing."
                    )
            except Exception as exc:  # noqa: BLE001 — never let warm-start crash the pipeline
                warm_start_meta = {"loaded": False, "reason": f"warm_start_failed: {exc}"}
                logger.warning(
                    "GATv2 warm-start failed (%s) — continuing with cold init.", exc,
                )

        contrastive_loss_final = self._contrastive_pretrain(eager_model, base_data)
        self.execution_metadata["pretraining_mode"] = self.pretraining_mode
        self.execution_metadata["contrastive_epochs"] = int(self.contrastive_epochs)
        self.execution_metadata["contrastive_loss_final"] = float(contrastive_loss_final)
        self.execution_metadata["gatv2_warm_start"] = warm_start_meta
        if should_compile_gat(self.acceleration_profile):
            model = maybe_compile_module(eager_model, self.acceleration_profile, logger=logger)
            self.execution_metadata["compile_runtime"] = "enabled"
        else:
            model = eager_model
            self.execution_metadata["compile_runtime"] = "disabled_non_cuda_or_tf32_profile"
            if self.acceleration_profile.device_type == "cuda" and self.acceleration_profile.enabled and self.acceleration_profile.tf32_enabled:
                logger.info(
                    "Skipping torch.compile for the CUDA GAT runtime to avoid PyTorch TF32 matmul precision warnings."
                )
        model.eval()
        eager_model.eval()

        logger.info("Executing Physics-Informed Graph Attention Forward Pass...")
        try:
            financial_scores, latent_embeddings, score_components = self._forward_pass(model, data)
        except RuntimeError as exc:
            if model is not eager_model:
                logger.warning("Compiled CUDA GAT path failed. Falling back to eager execution. Error: %s", exc)
                financial_scores, latent_embeddings, score_components = self._forward_pass(eager_model, data)
            else:
                raise
        synchronize(self.acceleration_profile)

        logger.info("Neural computation complete. Serializing intelligence tensors...")
        
        self.output_embeddings.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "financial_scores": financial_scores.detach().float().cpu(),
                "latent_embeddings": latent_embeddings.detach().float().cpu(),
                "score_components": {
                    key: value.detach().float().cpu() for key, value in score_components.items()
                },
                "feature_names": list(getattr(data, "feature_names", [])),
                "feature_schema_version": getattr(data, "feature_schema_version", "unknown"),
                "macro_region": config.Spatial.REGION_NAME,
                "accelerator": self.execution_metadata,
                "pretraining_mode": self.pretraining_mode,
                "contrastive_epochs": int(self.contrastive_epochs),
                "contrastive_loss_final": float(contrastive_loss_final),
            },
            self.output_embeddings,
        )

        logger.info(f"Successfully generated {financial_scores.shape[0]} Recipe Density scores.")
        logger.info("Phase 2.2 (Neural Logistical Chemistry) completed successfully.")
        
        return self.output_embeddings

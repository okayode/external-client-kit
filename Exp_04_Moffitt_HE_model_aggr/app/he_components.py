"""Job-local TenSEAL context loading for NVFLARE HE components."""

import json
import pickle
import time
from pathlib import Path

import psutil
import tenseal as ts
import torch

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey

from nvflare.app_opt.he.model_encryptor import HEModelEncryptor
from nvflare.app_opt.he.model_decryptor import HEModelDecryptor
from nvflare.app_opt.he.model_serialize_filter import HEModelSerializeFilter
from nvflare.app_opt.he.model_shareable_generator import HEModelShareableGenerator
from nvflare.app_opt.he.intime_accumulate_model_aggregator import (
    HEInTimeAccumulateWeightedAggregator,
)
from nvflare.apis.dxo import MetaKey, from_shareable
from nvflare.app_common.app_constant import AppConstants


def load_job_local_context(context_file, fl_ctx):
    """Load a TenSEAL context from the current site's job custom directory."""

    workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
    # job_id = fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID)
    job_id = fl_ctx.get_job_id()

    if workspace is None:
        raise RuntimeError("NVFLARE workspace object is unavailable.")

    if not job_id:
        raise RuntimeError("NVFLARE current job ID is unavailable.")

    filename = Path(context_file)

    if filename.is_absolute() or ".." in filename.parts:
        raise ValueError(
            f"Invalid job-local HE context filename: {context_file}"
        )

    custom_dir = Path(workspace.get_app_custom_dir(job_id)).resolve()
    context_path = (custom_dir / filename).resolve()

    if custom_dir not in context_path.parents:
        raise ValueError("HE context path escapes the job custom directory.")

    if not context_path.is_file():
        raise FileNotFoundError(
            f"Job-local HE context not found: {context_path}"
        )

    context = ts.context_from(context_path.read_bytes())

    return context


def _handle_context_event(component, event_type, fl_ctx):
    if event_type == EventType.START_RUN:
        component.tenseal_context = load_job_local_context(
            component.tenseal_context_file,
            fl_ctx,
        )
    elif event_type == EventType.END_RUN:
        component.tenseal_context = None


def _serialized_size(value):
    try:
        return int(len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)))
    except Exception:
        return None


def _resource_snapshot():
    snapshot = {
        "cpu_memory_current_mb": float(
            psutil.Process().memory_info().rss / (1024 ** 2)
        ),
        "gpu_memory_allocated_mb": None,
        "gpu_memory_reserved_mb": None,
    }
    if torch.cuda.is_available():
        snapshot["gpu_memory_allocated_mb"] = float(
            torch.cuda.memory_allocated() / (1024 ** 2)
        )
        snapshot["gpu_memory_reserved_mb"] = float(
            torch.cuda.memory_reserved() / (1024 ** 2)
        )
    return snapshot


def _round_num(fl_ctx):
    try:
        return fl_ctx.get_prop(AppConstants.CURRENT_ROUND)
    except Exception:
        return None


def _perf_log(fl_ctx, operation, phase, elapsed=None, **fields):
    site_name = None
    if hasattr(fl_ctx, "get_identity_name"):
        site_name = fl_ctx.get_identity_name()
    record = {
        "site": site_name,
        "round": _round_num(fl_ctx),
        "operation": operation,
        "phase": phase,
    }
    if elapsed is not None:
        record["elapsed_seconds"] = float(elapsed)
    record.update({
        key: value
        for key, value in fields.items()
        if value is not None
    })
    print("PERF " + json.dumps(record, sort_keys=True), flush=True)


class JobLocalHEModelEncryptor(HEModelEncryptor):
    """NVFLARE HE encryptor using a job-local TenSEAL context."""

    def handle_event(self, event_type, fl_ctx):
        _handle_context_event(self, event_type, fl_ctx)

        if event_type == EventType.START_RUN:
            if self.encrypt_layers is None:
                self.encrypt_layers = [True]
                self.logger.info("Encrypting all layers")

    def encryption(self, params, fl_ctx):
        plaintext_size = _serialized_size(params)
        start_rss = _resource_snapshot()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = super().encryption(params=params, fl_ctx=fl_ctx)
        elapsed = float(time.perf_counter() - started)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_rss = _resource_snapshot()

        encrypted_params, encryption_dict = result
        n_encrypted_tensors = int(
            sum(bool(value) for value in encryption_dict.values())
        )
        encrypted_size = _serialized_size(encrypted_params)
        expansion_ratio = (
            float(encrypted_size / plaintext_size)
            if plaintext_size and encrypted_size is not None
            else None
        )
        _perf_log(
            fl_ctx,
            "he_encrypt",
            "he_encryption",
            elapsed=elapsed,
            plaintext_payload_size_bytes=plaintext_size,
            encrypted_payload_size_bytes=encrypted_size,
            encryption_expansion_ratio=expansion_ratio,
            encrypted_tensor_count=n_encrypted_tensors,
            cpu_memory_start_mb=start_rss["cpu_memory_current_mb"],
            cpu_memory_end_mb=end_rss["cpu_memory_current_mb"],
            gpu_memory_allocated_mb=end_rss["gpu_memory_allocated_mb"],
            gpu_memory_reserved_mb=end_rss["gpu_memory_reserved_mb"],
        )
        return result

class JobLocalHEModelDecryptor(HEModelDecryptor):
    """NVFLARE HE decryptor using a job-local TenSEAL context."""

    def handle_event(self, event_type, fl_ctx):
        _handle_context_event(self, event_type, fl_ctx)

    def decryption(self, params: dict, encrypted_layers: dict, fl_ctx):
        """Decrypt encrypted model variables while preserving unencrypted buffers."""

        if encrypted_layers is None:
            raise ValueError("encrypted_layers is None!")

        # Identify model variables missing from the encryption metadata.
        missing_layers = [
            name for name in params
            if name not in encrypted_layers
        ]

        # Only allow missing BatchNorm tracking counters.
        unexpected_layers = [
            name for name in missing_layers
            if not name.endswith(".num_batches_tracked")
        ]

        if unexpected_layers:
            raise KeyError(
                "Unexpected model variables missing from HE encryption "
                f"metadata: {unexpected_layers}"
            )

        # Mark BatchNorm tracking counters as unencrypted.
        normalized_layers = dict(encrypted_layers)

        for name in missing_layers:
            normalized_layers[name] = False

        plaintext_size = _serialized_size(params)
        start_rss = _resource_snapshot()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = super().decryption(
            params=params,
            encrypted_layers=normalized_layers,
            fl_ctx=fl_ctx,
        )
        elapsed = float(time.perf_counter() - started)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_rss = _resource_snapshot()
        n_decrypted_tensors = int(
            sum(bool(value) for value in normalized_layers.values())
        )
        _perf_log(
            fl_ctx,
            "he_decrypt",
            "he_decryption",
            elapsed=elapsed,
            plaintext_payload_size_bytes=plaintext_size,
            decrypted_tensor_count=n_decrypted_tensors,
            cpu_memory_start_mb=start_rss["cpu_memory_current_mb"],
            cpu_memory_end_mb=end_rss["cpu_memory_current_mb"],
            gpu_memory_allocated_mb=end_rss["gpu_memory_allocated_mb"],
            gpu_memory_reserved_mb=end_rss["gpu_memory_reserved_mb"],
        )
        return result


# class JobLocalHEModelDecryptor(HEModelDecryptor):
#     """NVFLARE HE decryptor using a job-local TenSEAL context."""

#     def handle_event(self, event_type, fl_ctx):
#         _handle_context_event(self, event_type, fl_ctx)


class JobLocalHEModelSerializeFilter(HEModelSerializeFilter):
    """NVFLARE HE persistor filter using a job-local TenSEAL context."""

    def handle_event(self, event_type, fl_ctx):
        _handle_context_event(self, event_type, fl_ctx)

    def process_pre_save(self, learnable, fl_ctx):
        started = time.perf_counter()
        result = super().process_pre_save(learnable, fl_ctx)
        elapsed = float(time.perf_counter() - started)
        _perf_log(
            fl_ctx,
            "server_model_serialization",
            "server_aggregation",
            elapsed=elapsed,
        )
        return result

    def process_post_load(self, learnable, fl_ctx):
        started = time.perf_counter()
        result = super().process_post_load(learnable, fl_ctx)
        elapsed = float(time.perf_counter() - started)
        _perf_log(
            fl_ctx,
            "server_model_deserialization",
            "server_aggregation",
            elapsed=elapsed,
        )
        return result


class JobLocalHEModelShareableGenerator(HEModelShareableGenerator):
    """NVFLARE HE shareable generator using a job-local TenSEAL context."""

    def handle_event(self, event_type, fl_ctx):
        _handle_context_event(self, event_type, fl_ctx)

    def learnable_to_shareable(self, model_learnable, fl_ctx):
        started = time.perf_counter()
        result = super().learnable_to_shareable(model_learnable, fl_ctx)
        elapsed = float(time.perf_counter() - started)
        _perf_log(
            fl_ctx,
            "model_serialization",
            "server_global_distribution",
            elapsed=elapsed,
            global_model_payload_size_bytes=_serialized_size(result),
        )
        return result


class InstrumentedHEInTimeAccumulateWeightedAggregator(
    HEInTimeAccumulateWeightedAggregator
):
    """Instrument the existing HE aggregation operation without changing it."""

    def aggregate(self, fl_ctx):
        update_count = int(sum(
            dxo_aggregator.aggregation_helper.get_len()
            for dxo_aggregator in self.dxo_aggregators.values()
        ))
        start_rss = _resource_snapshot()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = super().aggregate(fl_ctx)
        elapsed = float(time.perf_counter() - started)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_rss = _resource_snapshot()

        encrypted_tensor_count = 0
        try:
            dxo = from_shareable(result)
            if isinstance(dxo.data, dict):
                encrypted_tensor_count = int(
                    sum(
                        bool(value)
                        for value in (
                            dxo.get_meta_prop(MetaKey.PROCESSED_KEYS)
                            or {}
                        ).values()
                    )
                )
        except Exception:
            encrypted_tensor_count = 0

        _perf_log(
            fl_ctx,
            "he_aggregate",
            "server_aggregation",
            elapsed=elapsed,
            encrypted_model_update_count=update_count,
            encrypted_tensor_count=encrypted_tensor_count,
            cpu_memory_start_mb=start_rss["cpu_memory_current_mb"],
            cpu_memory_end_mb=end_rss["cpu_memory_current_mb"],
            gpu_memory_allocated_mb=end_rss["gpu_memory_allocated_mb"],
            gpu_memory_reserved_mb=end_rss["gpu_memory_reserved_mb"],
        )
        return result

    def shareable_to_learnable(self, shareable, fl_ctx):
        started = time.perf_counter()
        result = super().shareable_to_learnable(shareable, fl_ctx)
        elapsed = float(time.perf_counter() - started)
        _perf_log(
            fl_ctx,
            "server_shareable_to_learnable",
            "server_aggregation",
            elapsed=elapsed,
            aggregation_payload_size_bytes=_serialized_size(shareable),
        )
        return result

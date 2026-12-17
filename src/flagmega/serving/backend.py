# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence paged-attention artifact execution and CUDA graph ownership.

Prefill is a causal scan using the compiled one-token entry, not a separate
framework forward or a claimed batched-prefill implementation. A second
Artifact compiled for a fixed token chunk can be attached: it then consumes
the whole chunks of an uncached prompt through ``backend.prefill`` and the
scan covers only the tail.
"""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import time

from .sampling import SamplingConfig, sample_logits


class ArtifactBackend:
    def __init__(self, model, *, sampling=SamplingConfig(), cuda_graph=True, warmups=3,
                 prefill_model=None):
        import torch
        self.model = model
        self.device = torch.device(model.device)
        self.sampling = sampling
        self.graph = None
        self.length = 0
        self.closed = False
        self._has_logits = False
        self.load_ms = 0.0
        if model.result_kind not in {"tensor_state", "logits_token_state"}:
            raise ValueError("Text serving requires a token-input, logits-output paged-attention artifact")
        from flagmega.ir.ops.nn._paged_attention_state import PagedAttentionStateConfig
        if not isinstance(getattr(model, "state_config", None), PagedAttentionStateConfig):
            raise ValueError("Text serving currently requires the paged-attention state ABI")
        self.capacity = model.state_config.max_sequence_length
        self.state = model.create_state()
        self.input_ids = torch.zeros((1,), dtype=torch.int32, device=self.device)
        outputs = model.create_outputs()
        self.logits, self.token = outputs if model.result_kind == "logits_token_state" else (outputs, None)
        vocab = model.ir_module.metadata.get("vocab_size")
        if not isinstance(vocab, int) or tuple(self.logits.shape) != (1, vocab):
            raise ValueError("Artifact must return full vocabulary logits, not layer hidden states")
        self.vocab_size = vocab
        self.generator = torch.Generator(device=self.device).manual_seed(sampling.seed)
        self._builtin_token = self.token is not None
        if self.token is None:
            self.token = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._cpu_token = torch.empty((1,), dtype=torch.int32, device="cpu",
                                      pin_memory=self.device.type == "cuda")
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("CUDA graph execution requires a CUDA device; select eager explicitly")
        if warmups < 0:
            raise ValueError("warmups must be nonnegative")
        total_started = time.perf_counter()
        started = time.perf_counter()
        self._prepare()
        self.prepare_only_ms = (time.perf_counter() - started) * 1000
        # The first step pays the cold costs a prepare-time figure used to hide
        # (first touch of the rdata pages, lazy binding), so it is its own number.
        started = time.perf_counter()
        self._launch()
        self.synchronize()
        self.first_step_ms = (time.perf_counter() - started) * 1000
        if self.state.sequence_length != 1:
            raise ValueError("Artifact must advance the paged-attention state once per input token")
        self.reset()
        if cuda_graph:
            # Prepared compiler scratch is stream-owned; the capture needs its
            # own binding, separate from the eager compilation launch.
            self._prepare()
            self.graph = torch.cuda.CUDAGraph()
            with self._device_context(), torch.cuda.graph(self.graph):
                self._launch()
        started = time.perf_counter()
        for _ in range(warmups):
            self.state.seq_lens.zero_()
            self._replay()
        self.reset()
        self.synchronize()
        self.warmup_ms = (time.perf_counter() - started) * 1000
        # Baseline口径: prepare_ms spans prepare + first launch + capture + warmups.
        self.prepare_ms = (time.perf_counter() - total_started) * 1000
        # The engine probes this attribute; None keeps the one-token scan.
        self.prefill = self.prefill_model = None
        if prefill_model is not None:
            self._attach_prefill(prefill_model)

    def _attach_prefill(self, prefill_model):
        import torch
        if getattr(prefill_model, "result_kind", None) != "logits_state":
            raise ValueError("Batched prefill requires a logits-output paged-attention prefill artifact")
        if getattr(prefill_model, "state_config", None) != self.model.state_config:
            raise ValueError("Prefill and decode artifacts must share one paged-attention cache ABI")
        if tuple(prefill_model.create_outputs().shape) != tuple(self.logits.shape):
            raise ValueError("Prefill and decode artifacts must return the same vocabulary logits")
        self.prefill_model = prefill_model
        self.prefill_chunk = prefill_model.num_tokens
        self.prefill_logits = prefill_model.create_outputs()
        self.prefill_ids = torch.zeros((self.prefill_chunk,), dtype=torch.int32, device=self.device)
        prefill_model.prepare(self.prefill_ids, self.state, logits=self.prefill_logits)
        prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
        self.synchronize()
        if self.state.sequence_length != self.prefill_chunk:
            raise ValueError("Prefill artifact must advance the paged-attention state by its chunk size")
        self.reset()
        self.prefill = self._prefill_chunks

    def _prefill_chunks(self, prompt_tokens):
        """Append an uncached prompt: whole chunks, then one-token steps for the tail."""
        import torch
        self._require_open()
        prompt = tuple(prompt_tokens)
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < self.vocab_size
               for t in prompt):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length != 0:
            raise ValueError("Batched prefill requires an empty cache; reset the conversation")
        step = self.prefill_chunk
        if len(prompt) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        chunks = len(prompt) // step
        for start in range(0, chunks * step, step):
            self.prefill_ids.copy_(torch.tensor(prompt[start:start + step], dtype=torch.int32,
                                                device=self.device))
            self.prefill_model.run_into(self.prefill_logits, self.prefill_ids, self.state)
            self.length += step
        if chunks:
            self.logits.copy_(self.prefill_logits)
            self._greedy_token()
            self._has_logits = True
        for token in prompt[chunks * step:]:
            self.append(token)

    @classmethod
    def load(cls, artifact, *, device="cuda:0", frozen_native=None, worker_count=None,
             prefill_artifact=None, **kwargs):
        from flagmega.runtime import load
        started = time.perf_counter()
        options = {} if frozen_native is None else {"frozen_native": frozen_native}
        if worker_count is not None and _worker_team_artifact(artifact):
            options["worker_count"] = worker_count
        model = load(artifact, device=device, **options)
        elapsed = (time.perf_counter() - started) * 1000
        prefill_model = None
        if prefill_artifact is not None:
            prefill_options = ({"worker_count": worker_count}
                               if worker_count is not None and _worker_team_artifact(prefill_artifact) else {})
            try:
                prefill_model = load(prefill_artifact, device=device, **prefill_options)
            except BaseException:
                model.close()
                raise
        try:
            result = cls(model, prefill_model=prefill_model, **kwargs)
        except BaseException:
            if prefill_model is not None:
                prefill_model.close()
            model.close()
            raise
        result.load_ms = elapsed
        return result

    def _greedy_token(self):
        if self.sampling.temperature == 0:
            self.token.copy_(self.logits.argmax(dim=-1))

    def _prepare(self):
        with self._device_context():
            self._prepare_on_device()

    def _device_context(self):
        import torch
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def _prepare_on_device(self):
        if self._builtin_token:
            self.model.prepare(self.input_ids, self.state, logits=self.logits, next_token=self.token)
        else:
            self.model.prepare(self.input_ids, self.state, output=self.logits)

    def _launch(self):
        with self._device_context():
            self._launch_on_device()

    def _launch_on_device(self):
        if self._builtin_token:
            self.model.run_into(self.logits, self.token, self.input_ids, self.state)
        else:
            self.model.run_into(self.logits, self.input_ids, self.state)
        if not self._builtin_token:
            self._greedy_token()

    def _replay(self):
        with self._device_context():
            if self.graph is None:
                self._launch()
            else:
                self.graph.replay()

    def append(self, token):
        self._require_open()
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        self.input_ids.fill_(token)
        self._replay()
        self.length += 1
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self.sampling.temperature != 0:
            self.token.copy_(sample_logits(self.logits, self.sampling, generator=self.generator))
        self._cpu_token.copy_(self.token, non_blocking=self.device.type == "cuda")
        self.synchronize()
        return int(self._cpu_token.item())

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Cannot rewind beyond the cached prefix")
        # Past cache bytes remain unreachable until overwritten. This operation
        # is specific to the paged-attention ABI, not recurrent state rewind.
        self.state.seq_lens.fill_(length)
        self.length = length
        self._has_logits = False

    def reset(self):
        self._require_open()
        self.state.kv_caches.zero_()
        self.state.seq_lens.zero_()
        self.state.slot_mapping.zero_()
        self.length = 0
        self._has_logits = False

    def synchronize(self):
        if self.device.type == "cuda":
            import torch
            torch.cuda.current_stream(self.device).synchronize()

    def info(self):
        import torch
        self._require_open()
        artifact = Path(self.model.artifact)
        serving_source = hashlib.sha256()
        for source in sorted(Path(__file__).parent.glob("*.py")):
            serving_source.update(source.name.encode())
            serving_source.update(source.read_bytes())
        library = getattr(self.model, "_library_handle", None)
        return {"backend": "flagmega",
                "prefill": "compiled_chunk_scan" if self.prefill is not None else "compiled_token_scan",
                "prefill_chunk_tokens": getattr(self, "prefill_chunk", None), "vllm": False,
                "execution_policy": getattr(library, "execution_policy", None),
                "artifact_worker_count": getattr(library, "worker_count", None),
                "runtime_worker_count": getattr(library, "selected_worker_count", None),
                "device": str(self.device),
                "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "cuda_graph": self.graph is not None, "capacity": self.capacity,
                "num_layers": self.model.state_config.num_layers, "vocab_size": self.vocab_size,
                "load_ms": self.load_ms, "prepare_ms": self.prepare_ms,
                "prepare_only_ms": self.prepare_only_ms,
                "first_step_ms": self.first_step_ms, "warmup_ms": self.warmup_ms,
                "allocated_bytes": torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else None,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
                # The generated source's filename depends on the codegen
                # backend (`generated_kernels.py` for Triton, `.cpp` for the
                # C++/FTT backend), so take it from the manifest's own codegen
                # descriptor rather than assuming one.
                "artifact_source_sha256": hashlib.sha256(
                    (artifact / str(self.model.manifest["codegen"]["source"])).read_bytes()
                ).hexdigest(),
                "artifact_semantic_hash": self.model.manifest["semantic_hash"],
                "serving_source_sha256": serving_source.hexdigest(),
                "numerical_contract": self.model.ir_module.metadata.get("numerical_contract"),
                "resource": self.model.resource_report, "torch": torch.__version__}

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            self.synchronize()
            self.graph = None
            if self.prefill_model is not None:
                self.prefill_model.close()
            self.prefill_model = self.prefill = None
            self.model.close()
            self.state = self.input_ids = self.logits = self.token = self._cpu_token = None
            self.generator = None
            self.closed = True


def _worker_team_artifact(artifact):
    manifest = json.loads((Path(artifact) / "artifact.json").read_text("utf-8"))
    return manifest.get("codegen", {}).get("cpu_execution", {}).get("execution_policy") == "cpu-worker/v1"

# SPDX-License-Identifier: Apache-2.0
"""oQ-T milestone 2: the streamed sweep, end to end on a tiny Qwen4-Exp
checkpoint (the same fixture shape as test_oq.py::TestStreamedCalibration)."""

import json
from dataclasses import asdict

import mlx.core as mx
import numpy as np
import pytest


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    from mlx.utils import tree_flatten
    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config
    import omlx.oq as oq
    from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime, configure_ple_runtime
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    cfg = _tiny_config()
    cfg.text_config.linear_key_head_dim = 32
    cfg.text_config.linear_value_head_dim = 32
    source = tmp_path / "source"
    source.mkdir()
    index = source / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}}))
    configure_ple_runtime(source, mode="resident")
    configure_mtp_runtime(source, enabled=True)
    mx.random.seed(7)
    model = Model(cfg)
    model.eval()
    weights = {k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
               for k, v in tree_flatten(model.parameters())}
    scale_key = next(k for k in weights if k.endswith("ngram_embedding.weight_scale"))
    weights[scale_key] = mx.array([0.25], dtype=mx.bfloat16)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    config = asdict(cfg)
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["text_config"]["mtp_num_hidden_layers"] = 1
    (source / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    index.write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in weights}}))
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9],
                       [3, 4, 5, 6, 7, 8, 9, 10], [4, 5, 6, 7, 8, 9, 10, 11]], dtype=mx.int32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    yield source, tokens
    configure_mtp_runtime(source, enabled=False)
    configure_ple_runtime(source, mode="resident")
    mx.synchronize()
    mx.clear_cache()


def _build(source, out, cache, **extra):
    import omlx.oq as oq

    oq.quantize_oq_streaming(
        str(source), str(out), 4, group_size=32, enhanced=True, stream_calibration=True,
        imatrix_num_samples=4, imatrix_seq_length=8, sensitivity_map_override={0: 1, 1: 1},
        teacher_matched=True, oqt_cache_path=str(cache), **extra)


def _load_all(path):
    out = {}
    for f in sorted(path.glob("*.safetensors")):
        out.update(mx.load(str(f)))
    return out


def test_oqt_build_loads_uses_cache_and_resumes(checkpoint, tmp_path):
    from mlx_vlm.utils import load_model
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    source, tokens = checkpoint
    cache = tmp_path / "oqt-cache"
    out1 = tmp_path / "out1"
    _build(source, out1, cache)

    # 1. The output is a normal oQ checkpoint that loads and runs.
    configure_qwen4_exp_runtime(out1, mode="resident", mtp_enabled=False)
    loaded = load_model(out1, lazy=True, strict=True)
    assert mx.isfinite(loaded(tokens).logits).all().item()

    # 2. The writer used the sweep's tensors, byte for byte.
    report = json.loads((out1 / "oqt_report.json").read_text())
    used = report["used"]
    assert any(".mlp.switch_mlp." in u for u in used), used
    assert any(".self_attn." in u or ".linear_attn." in u for u in used), used
    assert report["declined_by_writer"] == []
    written = _load_all(out1)
    cached = {}
    for f in sorted(cache.glob("layer-*.safetensors")):
        cached.update(mx.load(str(f)))
    for base in used:
        np.testing.assert_array_equal(np.array(written[f"{base}.weight"]),
                                      np.array(cached[f"{base}.weight"]))

    # 3. Every quantized tensor recorded both errors; oQ-T is not worse overall.
    s = report["summary"]
    assert s["tensors_compared"] == len(used)
    assert s["median_err_ratio_oqt_vs_oqe"] < 1.05

    # 4. A rerun with the same cache reuses every layer and writes the same bytes.
    out2 = tmp_path / "out2"
    _build(source, out2, cache)
    report2 = json.loads((out2 / "oqt_report.json").read_text())
    assert all(layer.get("reused") for layer in report2["layers"].values())
    written2 = _load_all(out2)
    for base in used:
        np.testing.assert_array_equal(np.array(written[f"{base}.weight"]),
                                      np.array(written2[f"{base}.weight"]))


def test_oqt_cache_invalidates_on_setting_change(checkpoint, tmp_path):
    source, _ = checkpoint
    cache = tmp_path / "oqt-cache"
    _build(source, tmp_path / "a", cache)
    _build(source, tmp_path / "b", cache, oqt_options={"damp": 0.05})
    report = json.loads((tmp_path / "b" / "oqt_report.json").read_text())
    assert not any(layer.get("reused") for layer in report["layers"].values())


def test_deepseek_v41_is_refused_clearly():
    from omlx import oqt

    with pytest.raises(NotImplementedError, match="DeepSeek V4.1"):
        oqt.run_streaming_sweep("/nonexistent", {"model_type": "deepseek_v41"}, 4, 64,
                                cache_dir="/tmp/unused-oqt", calib_dataset="x")


def test_exact_script_flags_with_mtp_and_ngram8(checkpoint, tmp_path):
    """The flags scripts/omlx_oqt.sh passes: MTP kept, n-gram table at 8 bits,
    imatrix cache reused, calibration from a file path."""
    from mlx_vlm.utils import load_model
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    import omlx.oq as oq

    source, tokens = checkpoint
    bundle = tmp_path / "bundle.txt"
    bundle.write_text("calibration text\n")
    out = tmp_path / "out"
    kwargs = dict(
        enhanced=True, stream_calibration=True, teacher_matched=True,
        oqt_cache_path=str(tmp_path / "cache"), preserve_mtp=True, ngram_bits=8,
        calib_dataset=str(bundle), sensitivity_calib_dataset=str(bundle),
        imatrix_cache_path=str(tmp_path / "imatrix.npz"), imatrix_reuse_cache=True,
        imatrix_num_samples=4, imatrix_seq_length=8, group_size=32,
        sensitivity_map_override={0: 1, 1: 1},
    )
    oq.quantize_oq_streaming(str(source), str(out), 4, **kwargs)
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=True)
    loaded = load_model(out, lazy=True, strict=True)
    assert mx.isfinite(loaded(tokens).logits).all().item()
    report = json.loads((out / "oqt_report.json").read_text())
    assert report["used"] and report["declined_by_writer"] == []
    # Second run (the script's resume path): imatrix and every oQ-T layer reused.
    oq.quantize_oq_streaming(str(source), str(tmp_path / "out2"), 4, **kwargs)
    report2 = json.loads((tmp_path / "out2" / "oqt_report.json").read_text())
    assert all(layer.get("reused") for layer in report2["layers"].values())


def _flat_config_quant(out):
    cfg = json.loads((out / "config.json").read_text())
    return cfg.get("quantization") or cfg.get("quantization_config") or {}


def test_routing_protection_upgrades_and_writer_accepts(checkpoint, tmp_path):
    """M4: with a zero threshold every MoE block exceeds it, so pre-router
    tensors get more bits; the writer must write those bits and record them."""
    from mlx_vlm.utils import load_model
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    source, tokens = checkpoint
    out = tmp_path / "out"
    _build(source, out, tmp_path / "cache", oqt_options={
        "routing_mass_threshold": 0.0, "routing_max_layers_frac": 1.0, "routing_max_extra_bits": 1})
    report = json.loads((out / "oqt_report.json").read_text())
    assert report["declined_by_writer"] == []
    routed = {k: v for k, v in report["layers"].items() if v.get("routing")}
    assert routed, "no MoE block reported routing stats"
    upgraded = {t: fb for v in routed.values() for t, fb in (v["routing"].get("upgraded") or {}).items()}
    q = _flat_config_quant(out)
    if upgraded:
        # Every upgraded tensor is written at its new width and recorded per layer.
        for rel, (frm, to) in upgraded.items():
            full = next(k for k in report["tensors"] if k.endswith(rel))
            assert report["tensors"][full]["bits"] == to and to > frm
            assert q[full]["bits"] == to, (full, q.get(full))
    assert "routing_mass_shift_median" in report["summary"]
    # M5 measurement is present for MoE blocks.
    assert any(v.get("expert_usage") for v in report["layers"].values())
    assert report["summary"]["expert_tiering_signal"] in {"strong", "moderate", "weak"}
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)
    loaded = load_model(out, lazy=True, strict=True)
    assert mx.isfinite(loaded(tokens).logits).all().item()


def test_writer_resume_produces_identical_output(checkpoint, tmp_path, monkeypatch):
    import omlx.oq as oq
    import omlx.oqt as oqt

    source, _ = checkpoint
    monkeypatch.setattr(oq, "_MAX_SHARD_BYTES", 2048)          # many small shards
    cache = tmp_path / "cache"
    ref = tmp_path / "ref"
    _build(source, ref, cache, resume_writer=True)
    assert not (ref / oqt.WriterJournal.NAME).exists()          # journal removed on success

    # Interrupted run: crash after the second shard is journaled.
    crashed = tmp_path / "crashed"
    real_record = oqt.WriterJournal.record
    calls = {"n": 0}

    def record_then_crash(self, *a, **kw):
        real_record(self, *a, **kw)
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated crash")

    monkeypatch.setattr(oqt.WriterJournal, "record", record_then_crash)
    with pytest.raises(KeyboardInterrupt):
        _build(source, crashed, cache, resume_writer=True)
    assert (crashed / oqt.WriterJournal.NAME).exists()
    monkeypatch.setattr(oqt.WriterJournal, "record", real_record)

    skipped = {"n": 0}
    real_restore = oqt.WriterJournal.restore

    def counting_restore(self):
        r = real_restore(self)
        skipped["n"] = r[0]
        return r

    monkeypatch.setattr(oqt.WriterJournal, "restore", counting_restore)
    _build(source, crashed, cache, resume_writer=True)           # resume
    assert skipped["n"] > 0, "resume did not skip any tensors"
    a, b = _load_all(ref), _load_all(crashed)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(np.array(a[k].astype(mx.float32) if a[k].dtype == mx.bfloat16 else a[k]),
                                      np.array(b[k].astype(mx.float32) if b[k].dtype == mx.bfloat16 else b[k]), err_msg=k)
    assert _flat_config_quant(ref) == _flat_config_quant(crashed)
    assert json.loads((ref / "model.safetensors.index.json").read_text())["weight_map"] == \
        json.loads((crashed / "model.safetensors.index.json").read_text())["weight_map"]


def test_writer_resume_starts_over_when_inputs_change(checkpoint, tmp_path, monkeypatch):
    import omlx.oq as oq
    import omlx.oqt as oqt

    source, _ = checkpoint
    monkeypatch.setattr(oq, "_MAX_SHARD_BYTES", 2048)
    out = tmp_path / "out"
    out.mkdir()
    (out / "model-00001-of-PLACEHOLDER.safetensors").write_bytes(b"stale")
    (out / oqt.WriterJournal.NAME).write_text(json.dumps({
        "digest": "something-else", "tensors_done": 5, "shards": 1,
        "weight_map": {"x": "model-00001-of-PLACEHOLDER.safetensors"}, "per_layer_config": {}}))
    _build(source, out, tmp_path / "cache", resume_writer=True)
    assert not (out / oqt.WriterJournal.NAME).exists()
    assert not (out / "model-00001-of-PLACEHOLDER.safetensors").exists()


class _CharTok:
    """Tiny stand-in tokenizer for long-window packing (ids fit a 64-token vocab)."""

    def encode(self, text):
        return [1 + (ord(c) % 60) for c in text]


def test_long_windows_pack_whole_documents_and_build(checkpoint, tmp_path, monkeypatch):
    from mlx_vlm.utils import load_model
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from omlx import oqt

    source, tokens = checkpoint
    import omlx.oq as oq

    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: _CharTok())
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: _CharTok())
    docs = tmp_path / "long.jsonl"
    docs.write_text("".join(json.dumps({"text": f"session {i}: " + "abc " * 10}) + "\n" for i in range(6)))

    # Packing: every window starts at a document start and has exactly `length` tokens.
    w = oqt._pack_long_windows(_CharTok(), str(docs), 16, 3, seed=0)
    assert w.shape == (3, 16)
    starts = {tuple(_CharTok().encode(json.loads(l)["text"])[:16]) for l in docs.read_text().splitlines()}
    assert all(tuple(row.tolist()) in starts for row in w)

    out = tmp_path / "out"
    _build(source, out, tmp_path / "cache", oqt_options={
        "long_calib_path": str(docs), "long_seq_length": 16, "long_share": 0.5})
    cal = json.loads((out / "oqt_report.json").read_text())["summary"]["calibration_windows"]
    assert cal["long_windows"] == 1 and cal["long_len"] == 16 and cal["short_windows"] == 2, cal
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)
    loaded = load_model(out, lazy=True, strict=True)
    assert mx.isfinite(loaded(tokens).logits).all().item()

    # Changing the long-window settings invalidates the cached layers.
    out2 = tmp_path / "out2"
    _build(source, out2, tmp_path / "cache", oqt_options={
        "long_calib_path": str(docs), "long_seq_length": 8, "long_share": 0.5})
    rep2 = json.loads((out2 / "oqt_report.json").read_text())
    assert not any(l.get("reused") for l in rep2["layers"].values())


def test_m3_reference_matches_full_model_and_scores_quants(checkpoint, tmp_path):
    from mlx_vlm.utils import load_model
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from omlx import oqt

    source, tokens = checkpoint
    config = json.loads((source / "config.json").read_text())
    ref = tmp_path / "ref.npz"
    meta = oqt.record_reference(str(source), config, tokens, str(ref), slices=["se", "se", "gen", "gen"],
                                top_k=8)
    data = np.load(ref)
    assert data["top_ids"].shape == (4, 8, 8) and meta["moe_layers"]

    # 1. The streamed reference equals the whole float model's output.
    configure_qwen4_exp_runtime(source, mode="resident", mtp_enabled=False)
    full = load_model(source, lazy=True, strict=True)
    for s in range(4):
        logits = oqt._forward_window_logits(full, mx.array(data["windows"][s])).astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        np.testing.assert_array_equal(np.array(mx.argmax(logp, axis=-1)), data["top_ids"][s][:, 0])
        np.testing.assert_allclose(
            np.array(mx.take_along_axis(logp, mx.array(data["top_ids"][s]), axis=-1)),
            data["top_logp"][s].astype(np.float32), atol=2e-2)

    # 2. The original model scored against itself: no divergence, no flips.
    own = oqt.score_against_reference(full, str(ref))
    assert own["overall"]["kl"] < 1e-3 and own["overall"]["top1"] == 1.0
    assert own["routing_by_layer"] and own["overall"]["routing_flip_rate"] == 0.0
    assert set(own["slices"]) == {"se", "gen"}

    # 3. A quant diverges a little and every MoE layer is measured.
    out = tmp_path / "quant"
    _build(source, out, tmp_path / "cache")
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)
    quant = load_model(out, lazy=True, strict=True)
    sc = oqt.score_against_reference(quant, str(ref))
    assert sc["overall"]["kl"] > 0 and 0 < sc["overall"]["top1"] <= 1
    assert set(sc["routing_by_layer"]) == {str(l) for l in meta["moe_layers"]}


def test_oqt_with_oqh_is_refused_before_any_work(tmp_path):
    """oQ-T and oQh both replace the decoder linears at write time, so asking
    for both must fail up front instead of one silently discarding the other."""
    import omlx.oq as oq

    with pytest.raises(ValueError, match="cannot be combined with hadamard"):
        oq.quantize_oq_streaming(str(tmp_path / "missing-source"), str(tmp_path / "out"),
                                 4, enhanced=True, teacher_matched=True, hadamard=True)
    assert not (tmp_path / "out").exists()


def test_oqt_build_skips_oqe_rounding_refinement(checkpoint, tmp_path, monkeypatch):
    """The oQe refine step (#5292) would re-round oQ-T's GPTQ tensors; an
    oQ-T build must skip it while a plain oQe build of the same source runs it."""
    import omlx.oq as oq

    calls = []
    monkeypatch.setattr(oq, "_refine_oqe_output",
                        lambda *a, **kw: calls.append(a[1]) or {"skipped": "spy"})
    source, _ = checkpoint

    _build(source, tmp_path / "oqt", tmp_path / "oqt-cache")
    assert calls == []

    oq.quantize_oq_streaming(
        str(source), str(tmp_path / "oqe"), 4, group_size=32, enhanced=True,
        stream_calibration=True, imatrix_num_samples=4, imatrix_seq_length=8,
        sensitivity_map_override={0: 1, 1: 1})
    assert calls == [tmp_path / "oqe"]

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training import t4_fp16_experiment as pilot


class Tokenizer:
    eos_token_id = 1
    all_special_ids = [1, 2]

    def apply_chat_template(self, messages, **kwargs):
        return pilot.render_chat(messages)

    def __call__(self, text, **kwargs):
        spans = list(re.finditer(r"<\|[^|]+\|>|\w+|[^\w\s]", text))
        ids = [1 if m.group() == "<|im_end|>" else 2 if m.group() == "<|im_start|>" else 3 for m in spans]
        return SimpleNamespace(input_ids=ids, offset_mapping=[m.span() for m in spans])


class Number:
    dtype = "float32"
    shape = ()
    def numel(self):
        return 1
    def __init__(self, value):
        self.value = value
    def detach(self):
        return self
    def item(self):
        return self.value
    def reshape(self, *_):
        return self
    def split(self, *_):
        return (self,)
    def all(self):
        return self
    def __mul__(self, other):
        return Number(self.value * other)


class Optimizer:
    def __init__(self, param, log):
        self.log = log
        self.state = {param: {"exp_avg": Number(0.), "exp_avg_sq": Number(1.), "step": Number(0.)}}
        self.hook = None
    def zero_grad(self, **kwargs):
        self.log.append("zero")
    def register_step_post_hook(self, hook):
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))
    def step(self):
        self.log.append("step")
        for state in self.state.values():
            state["step"].value += 1
        self.hook()


class Scaler:
    def __init__(self, log, skip=False, decrease=False):
        self.log, self.skip, self.decrease = log, skip, decrease
        self.current = 1024.
    def get_scale(self):
        return self.current
    def scale(self, loss):
        return SimpleNamespace(backward=lambda: self.log.append(("backward", loss.item())))
    def unscale_(self, optimizer):
        self.log.append("unscale")
    def step(self, optimizer):
        if not self.skip:
            optimizer.step()
    def update(self):
        self.log.append("update")
        if self.decrease:
            self.current /= 2


def mock_stack():
    log = []
    param = Number(1.)
    param.grad = Number(2.)
    optimizer = Optimizer(param, log)
    torch = SimpleNamespace(float32="float32", isfinite=lambda t: Number(math.isfinite(t.item())),
                            nn=SimpleNamespace(utils=SimpleNamespace(
                                clip_grad_norm_=lambda *args, **kwargs: log.append("clip"))))
    return torch, optimizer, param, log


class Vector:
    def __init__(self, values):
        self.values = tuple(values)

    def detach(self):
        return self

    def reshape(self, *_):
        return self

    def split(self, size):
        return [Vector(self.values[i:i+size]) for i in range(0, len(self.values), size)]

    def numel(self):
        return len(self.values)

    def item(self):
        return self.values[0]

    def sum(self):
        return Number(sum(self.values))

    def all(self):
        return Number(all(self.values))

    def abs(self):
        return Vector(abs(x) for x in self.values)

    def max(self):
        return Number(max(self.values))

    def __eq__(self, other):
        return Vector(x == other for x in self.values)


def diagnostic_torch(torch=None):
    torch = torch or SimpleNamespace()
    torch.isfinite = lambda t: Vector(map(math.isfinite, t.values)) if isinstance(t, Vector) else Number(math.isfinite(t.item()))
    torch.isnan = lambda t: Vector(map(math.isnan, t.values))
    torch.isinf = lambda t: Vector(map(math.isinf, t.values))
    torch.where = lambda mask, values, other: Vector(x if flag else other for flag, x in zip(mask.values, values.values, strict=True))
    return torch


class PilotTests(unittest.TestCase):
    def test_diagnostic_counts_missing_nonfinite_mixed_and_finite(self):
        torch = diagnostic_torch()
        missing = SimpleNamespace(grad=None, numel=lambda: 3)
        mixed = SimpleNamespace(grad=Vector([float("nan"), float("inf"), -float("inf"), -3.5, 0.]), numel=lambda: 5)
        finite = SimpleNamespace(grad=Vector([0., 1.5]), numel=lambda: 2)
        for params, expected in (([missing], "MISSING"), ([mixed], "NONFINITE"),
                                 ([missing, mixed, finite], "MIXED"), ([finite], "FINITE")):
            with self.subTest(expected=expected):
                result = pilot.gradient_statistics(torch, params, lambda: None)
                self.assertEqual(result["classification"], expected)
                self.assertEqual(len(result["parameters"]), len(params))
                pilot.canonical(result)
        result = pilot.gradient_statistics(torch, [missing, mixed, finite], lambda: None)
        self.assertEqual(result["totals"], {"elements": 10, "finite_elements": 4, "nan_elements": 1,
            "inf_elements": 2, "zero_elements": 2, "missing_parameters": 1, "missing_elements": 3})
        self.assertEqual(result["parameters"][1]["max_abs_finite"], 3.5)
        self.assertIsNone(result["parameters"][0]["max_abs_finite"])
        with patch.object(pilot, "DIAGNOSTIC_MAX_PARAMETERS", 1), self.assertRaisesRegex(RuntimeError, "size limit"):
            pilot.gradient_statistics(torch, [missing, mixed], lambda: None)
        with patch.object(pilot, "DIAGNOSTIC_MAX_ELEMENTS", 4), self.assertRaisesRegex(RuntimeError, "size limit"):
            pilot.gradient_statistics(torch, [mixed], lambda: None)

    def test_diagnostic_records_scaled_and_unscaled_before_failed_step(self):
        torch, opt, p, log = mock_stack()
        diagnostic_torch(torch)
        scaler = Scaler(log)
        p.grad = Vector([float("inf")])
        def unscale(_):
            log.append("unscale")
            p.grad = Vector([float("nan")])
        scaler.unscale_ = unscale
        reports = []
        window = [([1,2,3], [-100,2,3])]*16
        with self.assertRaisesRegex(RuntimeError, "missing or nonfinite"):
            pilot.effective_update(torch,opt,scaler,[p],window,lambda _: Number(1.),lambda: None,
                   lambda: None,contextlib.nullcontext,3,reports.append)
        report, = reports
        self.assertEqual(report["attempted_window"], 3)
        self.assertEqual(report["completed_updates_before_window"], 2)
        self.assertEqual(report["stage"], "PRE_OPTIMIZER_STEP")
        self.assertTrue(report["gradient_guard_failed"])
        self.assertTrue(report["NON_PROMOTABLE"])
        self.assertEqual(report["scaled"]["totals"]["inf_elements"], 1)
        self.assertEqual(report["unscaled"]["totals"]["nan_elements"], 1)
        self.assertEqual(report["unscaled"]["classification"], "NONFINITE")
        self.assertEqual(len(report["microbatches"]),16)
        self.assertEqual(sum(row["supervised_tokens"] for row in report["microbatches"]),32)
        self.assertNotIn("optimizer_updates",report)
        self.assertNotIn("clip",log)
        self.assertNotIn("step",log)
        self.assertNotIn("update",log)
        pilot.canonical(report)

    def test_diagnostic_success_metrics_do_not_claim_step_early(self):
        torch,opt,p,log = mock_stack()
        diagnostic_torch(torch)
        p.grad=Vector([2.])
        scaler=Scaler(log)
        observed=[]
        def record(report):
            self.assertEqual(log[-1],"unscale")
            self.assertFalse(report["gradient_guard_failed"])
            self.assertEqual(report["stage"],"PRE_OPTIMIZER_STEP")
            self.assertNotIn("optimizer_updates",report)
            observed.append(report)
        result=pilot.effective_update(torch,opt,scaler,[p],[([1,2],[-100,2])]*16,
                    lambda _: Number(1.),lambda: None,lambda: None,contextlib.nullcontext,1,record)
        self.assertEqual(result["optimizer_updates"],1)
        self.assertEqual(len(observed),1)
        self.assertEqual(log[-4:],["unscale","clip","step","update"])

    def test_diagnostic_write_failure_is_fail_closed(self):
        torch,opt,p,log = mock_stack()
        diagnostic_torch(torch)
        p.grad=Vector([1.])
        report=Mock(side_effect=OSError("disk unavailable"))
        with self.assertRaisesRegex(OSError,"disk unavailable"):
            pilot.effective_update(torch,opt,Scaler(log),[p],[([1,2],[-100,2])]*16,
                    lambda _: Number(1.),lambda: None,lambda: None,contextlib.nullcontext,1,report)
        self.assertNotIn("step",log)
        self.assertNotIn("clip",log)

    def test_gradient_diagnostic_requires_fresh_explicit_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,"RUN_ROOT",Path(tmp)):
            base=["--execute","--acknowledge",pilot.ACK,"--run-id","diagnostic","--weights-dir",tmp]
            for argv in (["--diagnose-gradients"], base+["--diagnose-gradients","--resume"],
                         base+["--diagnose-gradients","--pause-after","1"]):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    pilot.main(argv)
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_interrupted_diagnostic_cannot_resume_without_flag(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,"RUN_ROOT",Path(tmp).resolve()), \
             patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"}), \
             patch.object(pilot.multiprocessing,"get_context",side_effect=AssertionError("must not spawn")):
            root=Path(tmp)/"interrupted"
            root.mkdir()
            pilot.atomic_json(root/"run.json",{"status":"INTERRUPTED","started_at":0,"diagnose_gradients":True})
            with self.assertRaisesRegex(ValueError,"never resumable"):
                pilot.main(["--execute","--acknowledge",pilot.ACK,"--run-id","interrupted",
                            "--weights-dir",tmp,"--resume"])
            self.assertFalse((root/".lock").exists())

    def test_diagnostic_default_runs_no_statistics(self):
        torch,opt,p,log=mock_stack()
        with patch.object(pilot,"gradient_statistics",side_effect=AssertionError("must be opt-in")):
            result=pilot.effective_update(torch,opt,Scaler(log),[p],[([1,2],[-100,2])]*16,
                        lambda _: Number(1.),lambda: None,lambda: None,contextlib.nullcontext,1)
            self.assertEqual(result["optimizer_updates"],1)

    def test_local_base_disables_automatic_hub_kernel_downloads(self):
        model = Mock()
        base = SimpleNamespace(use_kernels=False)
        model.from_pretrained.return_value = base
        quant = object()
        self.assertIs(pilot.load_local_base(model, Path("verified"), quant, "float16"), base)
        model.from_pretrained.assert_called_once_with("verified", local_files_only=True, trust_remote_code=False,
            use_safetensors=True, quantization_config=quant, torch_dtype="float16", use_kernels=False,
            device_map={"": 0}, attn_implementation=pilot.PROFILE["attention"])
        model.from_pretrained.return_value = SimpleNamespace(use_kernels=True)
        with self.assertRaisesRegex(RuntimeError, "hub kernels must stay disabled"):
            pilot.load_local_base(model, Path("verified"), quant, "float16")

    def test_no_execution_default(self):
        with patch.object(pilot, "pinned_versions", side_effect=AssertionError("must not load deps")), \
             patch.object(pilot.multiprocessing, "get_context", side_effect=AssertionError("must not spawn")), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(pilot.main([]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["status"], "NOT_EXECUTED")
        self.assertTrue(result["NON_PROMOTABLE"])
        self.assertEqual(result["profile"]["context"], 512)

    def test_execute_without_acknowledgement_fails_before_path_write(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, "RUN_ROOT", Path(tmp)):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                pilot.main(["--execute", "--run-id", "test", "--weights-dir", tmp])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_private_input_and_precision_options_absent(self):
        for opt in ("--dataset", "--precision", "--parent-adapter", "--max-length"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pilot.main([opt, "anything"])

    def test_exact_public_config(self):
        self.assertEqual(pilot.validate_config(), pilot.CONFIG_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/"config.json"
            bad.write_bytes(pilot.CONFIG.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                pilot.validate_config(bad)

    def test_fixture_disjoint_and_exact_token_context(self):
        a,b = pilot.fixture()
        self.assertEqual((len(a),len(b)), (48,4))
        pilot.validate_disjoint(a,b)
        padded_train,padded_eval=[],[]
        for example in a+b:
            is_train=example in a
            ids, labels = pilot.encode_full_context(Tokenizer(), example,
                                   "context" if is_train else "observation", padded_train if is_train else padded_eval)
            self.assertEqual(len(ids), 512)
            self.assertEqual(len(labels), 512)
            self.assertEqual(labels.count(1), 1)
            self.assertGreater(pilot.supervised((ids, labels)), 1)
            self.assertGreater(labels.count(-100), 490)
        pilot.validate_disjoint(padded_train,padded_eval)
        public=pilot.check_public_overlap(a,padded_train)
        self.assertEqual(public["public_prompt_count"],230)
        self.assertEqual(public["exact"],0)
        self.assertLess(public["max_tfidf_cosine"],.90)
        self.assertEqual(public["private_overlap"],"UNVERIFIED")
        self.assertTrue(all(" context" in prompt and " observation" not in prompt for prompt,_ in padded_train))
        self.assertTrue(all(" observation" in prompt and " context" not in prompt for prompt,_ in padded_eval))

    def test_duplicate_and_near_overlap_rejected(self):
        a,b = pilot.fixture()
        for extra in (a[0], ("eleven Add 1000 and", "new answer")):
            with self.assertRaisesRegex(ValueError, "duplicate|near overlap"):
                pilot.validate_disjoint(a,b+[extra])

    def test_weighted_loss_and_single_optimizer_boundary(self):
        torch, opt, p, log = mock_stack()
        scaler = Scaler(log)
        window = [([1,2,3], [-100,2,-100])]*8 + [([1,2,3], [-100,2,3])]*8
        result = pilot.effective_update(torch,opt,scaler,[p],window,
                  lambda ex: Number(1. if pilot.supervised(ex)==1 else 4.), lambda: None, lambda: None, contextlib.nullcontext,1)
        self.assertAlmostEqual(result["loss"], 3.)
        self.assertEqual(result["optimizer_updates"],1)
        self.assertEqual(log[-4:], ["unscale","clip","step","update"])
        self.assertEqual(sum(isinstance(v,tuple) for v in log),16)
        self.assertAlmostEqual(sum(v[1] for v in log if isinstance(v,tuple)),3.)
        self.assertIsNone(opt.hook)

    def test_math_backend_context_survives_gradient_checkpoint_backward(self):
        torch,opt,p,log=mock_stack()
        active=[False]
        observed=[]
        @contextlib.contextmanager
        def backend():
            active[0]=True
            try:
                yield
            finally:
                active[0]=False
        scaler=Scaler(log)
        original_scale=scaler.scale
        def scale(loss):
            original=original_scale(loss)
            def backward():
                self.assertTrue(active[0], "checkpoint recomputation must see math-only SDPA")
                observed.append(True)
                original.backward()
            return SimpleNamespace(backward=backward)
        scaler.scale=scale
        def loss(_):
            self.assertTrue(active[0])
            return Number(1.)
        result=pilot.effective_update(torch,opt,scaler,[p],[([1,2],[-100,2])]*16,
                                      loss,lambda: None,lambda: None,backend,1)
        self.assertEqual(result["optimizer_updates"],1)
        self.assertEqual(len(observed),16)
        self.assertFalse(active[0])

    def test_zero_supervision_and_partial_window_rejected(self):
        ex=([1,2],[-100,2])
        for window in ([ex]*15, [([1,2],[-100,-100])]*16):
            with self.assertRaisesRegex(ValueError,"unsupervised"):
                pilot.window_weights(window)

    def test_nonfinite_loss_gradient_and_skipped_update(self):
        window=[([1,2],[-100,2])]*16
        for kind in ("loss","grad","missing_grad","skip","overflow","state","adamw_step"):
            torch,opt,p,log=mock_stack()
            scaler=Scaler(log,skip=kind=="skip", decrease=kind=="overflow")
            if kind=="grad":
                p.grad=Number(float("inf"))
            if kind=="missing_grad":
                p.grad=None
            if kind=="state":
                opt.state[p]["exp_avg"].dtype="float16"
            if kind=="adamw_step":
                opt.state[p]["step"].value=float("inf")
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                pilot.effective_update(torch,opt,scaler,[p],window,
                    lambda _: Number(float("nan") if kind=="loss" else 1.),lambda: None,lambda: None,contextlib.nullcontext,1)
            if kind in ("loss","grad","missing_grad","skip"):
                self.assertNotIn("step",log)
            self.assertIsNone(opt.hook)

    def test_single_t4_and_real_byte_headroom(self):
        gib=1024**3
        cuda=Mock()
        cuda.is_available.return_value=True
        cuda.device_count.return_value=1
        cuda.get_device_capability.return_value=(7,5)
        cuda.get_device_name.return_value="Tesla T4"
        cuda.get_arch_list.return_value=["sm_75"]
        cuda.mem_get_info.return_value=(2*gib,15*gib)
        cuda.max_memory_allocated.return_value=10*gib
        cuda.max_memory_reserved.return_value=12*gib
        cuda.memory_reserved.return_value=12*gib
        torch=SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12"))
        self.assertEqual(pilot.check_t4(torch)["other_or_context_bytes"], gib)
        for count,cap,name in ((2,(7,5),"Tesla T4"),(1,(8,0),"A100"),(1,(7,5),"Not Turing")):
            cuda.device_count.return_value=count
            cuda.get_device_capability.return_value=cap
            cuda.get_device_name.return_value=name
            with self.assertRaisesRegex(RuntimeError,"exactly one"):
                pilot.check_t4(torch)
        cuda.mem_get_info.return_value=(2*gib,15*gib)
        cuda.memory_reserved.return_value=10*gib
        with self.assertRaisesRegex(RuntimeError,"headroom"):
            pilot.memory(torch)

    def test_bad_checkpoint_metric_evidence_rejected(self):
        good={"optimizer_updates":1,"loss":1.,"scale_before":1.,"scale_after":1.,
              "elapsed_seconds":1.,"tokens_per_second":8192.,"input_tokens":8192,
              "memory":{"free_bytes":2*1024**3,"total_bytes":15*1024**3,"peak_allocated_bytes":10*1024**3,
                        "peak_reserved_bytes":12*1024**3,"other_or_context_bytes":1024**3}}
        self.assertTrue(pilot.valid_metric(good))
        for bad in ({"loss":-1.},{"tokens_per_second":-2.},{"tokens_per_second":1.},
                    {"memory":None},{"memory":{**good["memory"],"free_bytes":0}},
                    {"memory":{**good["memory"],"peak_allocated_bytes":13*1024**3}}):
            self.assertFalse(pilot.valid_metric({**good,**bad}))

    def test_adamw_cursor_mismatch_rejected_on_resume(self):
        torch,opt,p,_=mock_stack()
        opt.state[p]["step"].value=1
        pilot.check_optimizer_state(torch,opt,[p],1)
        with self.assertRaisesRegex(RuntimeError,"cursor mismatch"):
            pilot.check_optimizer_state(torch,opt,[p],2)

    def test_checkpoint_identity_shape_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint-1"
            (path/"adapter").mkdir(parents=True)
            (path/"adapter/adapter_config.json").write_text("{}")
            (path/"adapter/adapter_model.safetensors").write_bytes(b"synthetic")
            pilot.atomic_json(path/"adapter/EXPERIMENT_ONLY.json",pilot.MARKER)
            (path/"state.pt").write_bytes(b"synthetic")
            identity={"precision":"fp16","run_id":"test"}
            record={"identity":identity,"updates":1,"cursor":16,"baseline_eval":[1.]*4,
                    "metrics":[{"optimizer_updates":1,"loss":1.,"scale_before":1.,"scale_after":1.,
                                "elapsed_seconds":1.,"tokens_per_second":8192.,"input_tokens":8192,
                                "memory":{"free_bytes":2*1024**3,"total_bytes":15*1024**3,"peak_allocated_bytes":10*1024**3,
                                          "peak_reserved_bytes":12*1024**3,"other_or_context_bytes":1024**3}}],
                    "files":pilot.file_manifest(path)}
            pilot.atomic_json(path/"checkpoint.json",record)
            self.assertEqual(pilot.checkpoint_metadata(path,identity),record)
            with self.assertRaisesRegex(ValueError,"identity"):
                pilot.checkpoint_metadata(path,{"precision":"bf16","run_id":"test"})
            record["cursor"]=15
            pilot.atomic_json(path/"checkpoint.json",record)
            with self.assertRaisesRegex(ValueError,"cursor"):
                pilot.checkpoint_metadata(path,identity)
            record["cursor"]=16
            pilot.atomic_json(path/"checkpoint.json",record)
            (path/"state.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                pilot.checkpoint_metadata(path,identity)
            (path/"state.pt").unlink()
            with self.assertRaisesRegex(ValueError,"missing checkpoint"):
                pilot.checkpoint_metadata(path,identity)

    def test_watchdog_stops_worker_without_claiming_success(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,"RUN_ROOT",Path(tmp).resolve()), \
             patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"},clear=False), \
             patch.object(pilot.multiprocessing,"get_context") as context, contextlib.redirect_stdout(io.StringIO()):
            process=context.return_value.Process.return_value
            process.is_alive.side_effect=[True,False]
            self.assertEqual(pilot.main(["--execute","--acknowledge",pilot.ACK,"--run-id","watchdog",
                                         "--weights-dir",tmp]),1)
            process.kill.assert_called_once()
            state=json.loads((Path(tmp)/"watchdog/run.json").read_bytes())
            self.assertEqual(state["status"],"FAILED")
            self.assertFalse((Path(tmp)/"watchdog/result.json").exists())


    def test_fresh_preflight_required_and_exact_identity(self):
        from scripts import t4_fp16_preflight
        identity={"experiment_config_sha256":pilot.CONFIG_SHA256,
                  "bf16_config_sha256":pilot.BF16_SHA256,"snapshot_metadata_sha256":pilot.METADATA_SHA256,
                  "dependency_lock_sha256":pilot.LOCK_SHA256,"base_model":pilot.BASE_ID,
                  "base_revision":pilot.REVISION,"precision":"fp16"}
        good={"overall":"PASS","exit_code":0,"execution_authorized":False,
              "classification":"EXPERIMENT_ONLY","promotion":"NON_PROMOTABLE",
              "identity":identity,"checks":[{"id":"hardware","status":"PASS"}]}
        with patch.object(t4_fp16_preflight,"evaluate",return_value=good) as verify:
            self.assertIs(pilot.fresh_preflight(Path("/tmp/run"),Path("/tmp/weights")),good)
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[0].checkpoint_dir,"/tmp/run")
        for bad in ({**good,"overall":"BLOCKED"}, {**good,"execution_authorized":True},
                    {**good,"identity":{**identity,"precision":"bf16"}},
                    {**good,"checks":[{"status":"FAIL"}]}):
            with patch.object(t4_fp16_preflight,"evaluate",return_value=bad), self.assertRaisesRegex(RuntimeError,"did not pass"):
                pilot.fresh_preflight(Path("/tmp/run"),Path("/tmp/weights"))

    def test_checkpoint_write_is_atomic_and_preserves_scaler(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            model=Mock()
            def adapter(path, **kwargs):
                path.mkdir()
                (path/"adapter_config.json").write_text("{}")
                (path/"adapter_model.safetensors").write_bytes(b"synthetic")
            model.save_pretrained.side_effect=adapter
            optimizer=Mock()
            optimizer.state_dict.return_value={"param_groups":[]}
            scaler=Mock()
            scaler.state_dict.return_value={"scale":1024.}
            torch=Mock()
            torch.save.side_effect=lambda data,path: path.write_bytes(b"synthetic serializer")
            numpy=Mock()
            numpy.random.get_state.return_value=("MT",SimpleNamespace(tolist=lambda:[1,2]),1,0,0.)
            metric={"optimizer_updates":1,"loss":1.,"scale_before":1.,"scale_after":1.,
                    "elapsed_seconds":1.,"tokens_per_second":8192.,"input_tokens":8192,
                                "memory":{"free_bytes":2*1024**3,"total_bytes":15*1024**3,"peak_allocated_bytes":10*1024**3,
                                          "peak_reserved_bytes":12*1024**3,"other_or_context_bytes":1024**3}}
            pilot.save_checkpoint(run,model,optimizer,scaler,torch,numpy,{"test":"identity"},[metric],[1.]*4)
            saved=pilot.checkpoint_metadata(run/"checkpoint-1",{"test":"identity"})
            self.assertEqual(saved["updates"],1)
            self.assertEqual(torch.save.call_args.args[0]["scaler"],{"scale":1024.})
            self.assertEqual(list(run.iterdir()),[run/"checkpoint-1"])
            torch.save.side_effect=RuntimeError("write failed")
            with self.assertRaisesRegex(RuntimeError,"write failed"):
                pilot.save_checkpoint(run,model,optimizer,scaler,torch,numpy,{"test":"identity"},[metric,metric],[1.]*4)
            self.assertEqual(list(run.iterdir()),[run/"checkpoint-1"])

    def test_restore_preserves_scaler_and_refuses_changed_optimizer_groups(self):
        import random
        groups=[{"lr":pilot.PROFILE["lr"],"params":[0]}]
        scale={"scale":1024.,"growth_factor":2.,"backoff_factor":.5,"growth_interval":2000,"_growth_tracker":1}
        state={"optimizer":{"param_groups":groups},"scaler":scale,"python_rng":random.getstate(),
               "numpy_rng":("MT",[1,2],1,0,0.),"torch_rng":b"x","cuda_rng":[b"y"]}
        optimizer,scaler,torch,numpy=Mock(),Mock(),Mock(),Mock()
        optimizer.state_dict.return_value={"param_groups":groups}
        scaler.get_scale.return_value=1024.
        torch.load.return_value=state
        prior=random.getstate()
        try:
            pilot.restore_state(Path("checkpoint-1"),optimizer,scaler,torch,numpy)
        finally:
            random.setstate(prior)
        scaler.load_state_dict.assert_called_once_with(scale)
        torch.load.assert_called_once_with(Path("checkpoint-1/state.pt"),map_location="cpu",weights_only=True)
        optimizer.state_dict.return_value={"param_groups":[{"lr":.2,"params":[0]}]}
        with self.assertRaisesRegex(ValueError,"configuration mismatch"):
            pilot.restore_state(Path("checkpoint-1"),optimizer,scaler,torch,numpy)
        state["scaler"]={**scale,"scale":float("inf")}
        with self.assertRaisesRegex(ValueError,"invalid FP16 scaler"):
            pilot.restore_state(Path("checkpoint-1"),optimizer,scaler,torch,numpy)

    def test_lora_contract_rejects_mismatch(self):
        attrs={"r":16,"lora_alpha":32,"lora_dropout":.05,"target_modules":["q_proj","k_proj","v_proj","o_proj"],
               "bias":"none","task_type":"CAUSAL_LM","base_model_name_or_path":pilot.BASE_ID,
               "revision":pilot.REVISION}
        pilot.validate_lora(SimpleNamespace(**attrs))
        for bad in ({"r":8},{"target_modules":["q_proj"]},{"revision":"main"},{"bias":"all"},{"use_dora":True},{"rank_pattern":{"q_proj":8}}):
            with self.assertRaisesRegex(RuntimeError,"LoRA architecture"):
                pilot.validate_lora(SimpleNamespace(**{**attrs,**bad}))

    def test_resume_budget_counts_prior_wall_time(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot,"RUN_ROOT",Path(tmp).resolve()), \
             patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"},clear=False), \
             patch.object(pilot.multiprocessing,"get_context",side_effect=AssertionError("expired run must not spawn")):
            root=Path(tmp)/"expired"
            (root/"checkpoint-1").mkdir(parents=True)
            (root/"run.json").write_text(json.dumps({"status":"PAUSED","started_at":0}))
            with self.assertRaisesRegex(RuntimeError,"budget exhausted"):
                pilot.main(["--execute","--acknowledge",pilot.ACK,"--run-id","expired",
                            "--weights-dir",tmp,"--resume"])
            self.assertFalse((root/".lock").exists())

    def test_missing_scaler_state_refuses_resume(self):
        with patch.object(pilot, "file_hash", return_value=hashlib.sha256(b"").hexdigest()):
            torch=SimpleNamespace(load=lambda *args,**kwargs: {"optimizer":{}})
            with self.assertRaisesRegex(ValueError,"missing FP16 scaler"):
                pilot.restore_state(Path("checkpoint-1"),Mock(),Mock(),torch,Mock())


if __name__ == "__main__":
    unittest.main()

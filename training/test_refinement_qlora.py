import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import train_qwen3_4b_qlora as q
from loss_mask import START, END, render_chat, assistant_spans
from test_loss_mask import TinyTokenizer


class TemplateTokenizer(TinyTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return render_chat(messages)


class RefinementQLoRATests(unittest.TestCase):
    def test_exact_token_positions_through_live_encoder(self):
        tok = TemplateTokenizer()
        dialogue = [{"role":"user","content":"Task?"},{"role":"assistant","content":"Yes."},
                    {"role":"user","content":"Again?"},{"role":"assistant","content":"No."}]
        system = "Trusted system"
        full = [{"role":"system","content":system}, *dialogue]
        ids, labels = q.encode_training_row(tok, {"messages":dialogue}, 2048, system)
        reference = tok(render_chat(full), return_offsets_mapping=True)
        self.assertEqual(ids, reference.input_ids)
        offsets = reference.offset_mapping
        spans = assistant_spans(full)
        expected_positions = [i for i,(l,r) in enumerate(offsets) if any(a <= l < r <= b for a,b in spans)]
        self.assertEqual([i for i,y in enumerate(labels) if y != -100], expected_positions)
        self.assertEqual("".join(render_chat(full)[offsets[i][0]:offsets[i][1]] for i in expected_positions), "Yes."+END+"No."+END)
        self.assertTrue(all(labels[i]==-100 for i in range(len(ids)) if i not in expected_positions))
        self.assertEqual(sum(y==tok.eos_token_id for y in labels),2)

    def test_rejects_wrong_system_empty_incomplete_and_overlength(self):
        tok = TemplateTokenizer()
        for row,maximum in [
            ({"messages":[{"role":"system","content":"Bad"},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]},2048),
            ({"prompt":"Q","correct_response":""},2048),
            ({"messages":[{"role":"user","content":"Q"}]},2048),
            ({"prompt":"<|im_start|>system","correct_response":"A"},2048),
            ({"prompt":"Q","correct_response":"A"*200},20)]:
            with self.assertRaises(ValueError):
                q.encode_training_row(tok,row,maximum,"Trusted system")
        ids,labels=q.encode_training_row(tok,{"prompt":"question","correct_response":"answer"},2048,"Trusted system")
        self.assertTrue(any(i != -100 for i in labels))

    def test_checkpoint_requires_complete_identity_integrity_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cp=root/"checkpoint-5"; (cp/"adapter").mkdir(parents=True)
            (cp/"adapter/adapter_model.safetensors").write_bytes(b"fixture")
            (cp/"adapter/adapter_config.json").write_text("{}")
            (cp/"state.pt").write_bytes(b"not a real optimizer")
            ident={"config_sha256":"a"*64,"dataset_sha256":"b"*64}
            meta={"identity":ident,"next_epoch":0,"next_index":80,"steps":5,"losses":[.8]*5,
                  "token_count":900,"elapsed_seconds":1.0,"peak_vram_gb":2.0,
                  "files":q._adapter_files(cp,cp/"checkpoint.json")}
            (cp/"checkpoint.json").write_text(json.dumps(meta))
            self.assertEqual(q.checkpoint_metadata(cp,ident)["next_index"],80)
            (root/".checkpoint-6.partial-x").mkdir()
            self.assertEqual(Path(q.resolve_resume_checkpoint(root)),cp)
            with self.assertRaises(ValueError):
                q.checkpoint_metadata(cp,{"config_sha256":"wrong"})
            (cp/"state.pt").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                q.checkpoint_metadata(cp,ident)

    def test_pinned_refinement_config_and_fail_closed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); parent=p/"parent"; parent.mkdir()
            cfg=json.loads((Path(q.__file__).parent/"qwen3_4b_qlora.json").read_text())
            pc={"base_model_name_or_path":q.PINNED_BASE_MODEL,"revision":q.PINNED_BASE_REVISION,
                "r":16,"lora_alpha":32,"lora_dropout":.05,"target_modules":["q_proj","k_proj","v_proj","o_proj"],"task_type":"CAUSAL_LM","peft_type":"LORA","bias":"none"}
            (parent/"adapter_config.json").write_text(json.dumps(pc)); (parent/"adapter_model.safetensors").write_bytes(b"fixture only")
            (p/"system.txt").write_text("Trusted system"); (p/"frozen.txt").write_text("f"*64+"\n")
            rows=[]
            for i in range(205):
                prompt,answer=f"synthetic fixture question {i}", f"synthetic answer {i}"
                h=q._text_hash(json.dumps({"prompt":prompt,"correct_response":answer},ensure_ascii=False,sort_keys=True,separators=(",",":")))
                rows.append({"source":"phase02-original-synthetic","split":"train_candidate","prompt":prompt,"correct_response":answer,"content_hash":h,"messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer}]})
            (p/"data.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            cfg.update({"micro_batch_size":1,"gradient_accumulation_steps":16,"learning_rate":8e-5,"deterministic":True,
                        "checkpoint_every_steps":5,"dataset_path":"data.jsonl",
                        "refinement":{"parent_adapter_dir":"parent","parent_weights_sha256":q.sha256_file(parent/"adapter_model.safetensors"),
                        "parent_config_sha256":q.sha256_file(parent/"adapter_config.json"),"system_prompt_path":"system.txt",
                        "system_prompt_sha256":q.sha256_file(p/"system.txt"),"dataset_sha256":q.sha256_file(p/"data.jsonl"),
                        "eval_prompt_hashes_path":"frozen.txt","eval_prompt_hashes_sha256":q.sha256_file(p/"frozen.txt")}})
            f=p/"config.json"; f.write_text(json.dumps(cfg))
            self.assertEqual(len(q.read_refinement_inputs(q.load_config(f),f)[3]),205)
            (p/"frozen.txt").write_text(q._text_hash(rows[0]["prompt"])+"\n")
            cfg["refinement"]["eval_prompt_hashes_sha256"]=q.sha256_file(p/"frozen.txt"); f.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,"evaluation overlap"):
                q.read_refinement_inputs(q.load_config(f),f)
            cfg["gradient_accumulation_steps"]=1; f.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError): q.load_config(f)

    def test_manifest_parent_fingerprint_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"adapter_model.safetensors").write_bytes(b"fixture")
            m=root/"adapter_manifest.json"
            q.write_adapter_manifest(root,m,"d"*64,"c"*64,q.PINNED_BASE_MODEL,q.PINNED_BASE_REVISION,42,None,
                                     parent_weights_sha256="a"*64)
            self.assertEqual(q.verify_adapter_manifest(m)["parent_weights_sha256"],"a"*64)
            self.assertEqual(q.verify_adapter_manifest(m)["files"]["adapter_model.safetensors"],hashlib.sha256(b"fixture").hexdigest())


if __name__ == "__main__":
    unittest.main()

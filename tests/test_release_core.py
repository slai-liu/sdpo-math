import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Any, Optional
import unittest

import torch
import torch.nn.functional as F

from sdpo_math.batch import payload_from_groups
from sdpo_math.config import parse, read_training_rows
from sdpo_math.extension import routing_batch, token_details
from sdpo_math.feedback import messages, training_reference, verified_demonstrations
from sdpo_math.launch import command
from sdpo_math.rollout import sampling_seed
from sdpo_math.teacher_lifecycle import ema_update_teacher
from sdpo_math.upstream import require_upstream
from sdpo_math.worker import build_worker_config, local_batch
from verl.trainer.ppo.core_algos import compute_self_distillation_loss


class FixtureTokenizer:
    pad_token_id = 0
    padding_side = "right"

    @staticmethod
    def decode(seq, **unused):
        return "success" if 1 in seq else "incorrect"

    def apply_chat_template(self, dialogs, **kwargs):
        self.dialogs = dialogs
        seqs = [[ord(c) % 7 + 1 for c in d[-1]["content"]] for d in dialogs]
        width = max(map(len, seqs))
        return {"input_ids": torch.tensor([[0] * (width - len(s)) + s for s in seqs]),
                "attention_mask": torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])}


def sample(reward, length=4, finish="eos"):
    return {"reward": reward, "completion_tokens": length, "finish_reason": finish,
            "grader": {"missing_box": not bool(reward)}, "response_text": "valid" if reward else "invalid",
            "response_token_ids": [1 if reward else 2] * length, "rollout_log_probs": [-1.0] * length}


class ReleaseCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = require_upstream()

    def loss_inputs(self, alpha, topk=False):
        p = torch.tensor([[[0.53, 0.31, 0.16], [0.12, 0.44, 0.44]]], dtype=torch.float64).log().requires_grad_()
        q = torch.tensor([[[0.14, 0.62, 0.24], [0.47, 0.24, 0.29]]], dtype=torch.float64).log().requires_grad_()
        selected = p.topk(2, dim=-1).indices
        cfg = SimpleNamespace(full_logit_distillation=True, distillation_topk=2 if topk else None,
                              distillation_add_tail=True, alpha=alpha, is_clip=None)
        return p, q, dict(
            student_log_probs=p[..., 0], teacher_log_probs=q[..., 0],
            response_mask=torch.ones(1, 2), self_distillation_config=cfg,
            student_all_log_probs=p, teacher_all_log_probs=q,
            student_topk_log_probs=p.gather(-1, selected), teacher_topk_log_probs=q.gather(-1, selected))

    def test_kl_forward_reverse_jsd_against_manual_value(self):
        for alpha in (0.0, 0.5, 1.0):
            p, q, inputs = self.loss_inputs(alpha)
            loss, details = token_details(**inputs)
            mix = (1 - alpha) * p.exp() + alpha * q.exp()
            expected = ((1 - alpha) * p.exp() * (p - mix.log()) + alpha * q.exp() * (q - mix.log())).sum(-1)
            if alpha == 0:
                expected = (q.exp() * (q - p)).sum(-1)
            if alpha == 1:
                expected = (p.exp() * (p - q)).sum(-1)
            torch.testing.assert_close(details["weighted_token_loss"], expected)
            torch.testing.assert_close(loss, expected.mean())
            torch.testing.assert_close(details["teacher_entropy"], -(q.exp() * q).sum(-1))
            self.assertEqual(details["teacher_distribution_granularity"], "full_vocabulary")
            loss.backward()
            self.assertIsNone(q.grad)
            self.assertTrue(torch.count_nonzero(p.grad).item() > 0)

    def test_student_shared_topk_and_tail(self):
        p, q, inputs = self.loss_inputs(0.5, topk=True)
        loss, details = token_details(**inputs)
        head = q.detach().gather(-1, p.topk(2, dim=-1).indices).exp()
        expected = torch.cat((head, 1 - head.sum(dim=-1, keepdim=True)), -1)
        torch.testing.assert_close(details["teacher_log_distribution"].exp(), expected)
        torch.testing.assert_close(details["teacher_entropy"], -(expected * expected.log()).sum(-1))
        self.assertEqual(details["teacher_distribution_granularity"], "student_topk_and_tail_bucket")
        self.assertEqual(details["masked_response_loss_sum"].shape, (1,))
        loss.backward()
        self.assertIsNone(q.grad)

    def test_native_default_before_and_after_observation_patch(self):
        path = "verl/trainer/ppo/core_algos.py"
        text = subprocess.check_output(["git", "-C", str(self.upstream), "show", f"HEAD:{path}"], text=True)
        selected = [n for n in ast.parse(text).body if getattr(n, "name", "") in
                    {"agg_loss", "compute_self_distillation_loss"}]
        ns = {"torch": torch, "F": F, "Any": Any, "Optional": Optional,
              "verl_F": SimpleNamespace(masked_sum=lambda x, mask: (x * mask).sum())}
        exec(compile(ast.Module(body=selected, type_ignores=[]), path, "exec"), ns)
        for alpha in (0.0, 0.5, 1.0):
            for topk in (False, True):
                p, _, options = self.loss_inputs(alpha, topk=topk)
                before, m0 = ns["compute_self_distillation_loss"](**options)
                after, m1 = compute_self_distillation_loss(**options)
                self.assertEqual(m0, m1)
                torch.testing.assert_close(before, after, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(before, p, retain_graph=True)[0],
                                           torch.autograd.grad(after, p)[0], rtol=0, atol=0)

    def test_native_ema_no_teacher_grad(self):
        student = torch.nn.Linear(3, 2)
        teacher = torch.nn.Linear(3, 2).requires_grad_(False)
        before = [p.clone() for p in teacher.parameters()]
        actor = SimpleNamespace(actor_module=student, teacher_module=teacher,
                                config=SimpleNamespace(policy_loss={"loss_mode": "sdpo"},
                                    self_distillation={"teacher_regularization": "ema", "teacher_update_rate": .05}))
        ema_update_teacher(actor)
        self.assertEqual(actor.teacher_update_count, 1)
        for old, source, new in zip(before, student.parameters(), teacher.parameters(), strict=True):
            torch.testing.assert_close(new, old.mul(.95).add(source, alpha=.05))
            self.assertIsNone(new.grad)
        self.assertFalse(teacher.training)

    def make_args(self, root, variant="classic", normalization="legacy_microbatch"):
        data = root / "schedule_42.jsonl"
        data.write_text(json.dumps({"unique_id": "train/1", "problem": "What is 2+2?", "answer": "4",
                                    "source": {"split": "train"}}) + "\n")
        return parse(["--variant", variant, "--normalization", normalization, "--model",
                      "Qwen/Qwen2.5-1.5B-Instruct", "--data-dir", str(root), "--output", str(root / "out"),
                      "--gpus", "4", "--gpus-per-node", "2", "--node-rank", "1"], launcher=True)

    def test_portable_launch_and_native_worker_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(Path(tmp))
            cmd = command(args)
            self.assertIn("--nnodes=2", cmd)
            self.assertIn("--nproc-per-node=2", cmd)
            self.assertIn("--node-rank=1", cmd)
            self.assertEqual(read_training_rows(args.data, args.variant)[0]["answer"], "4")
            self.assertEqual(sampling_seed(42, "train/1"), sampling_seed(42, "train/1"))
            self.assertNotEqual(sampling_seed(42, "train/1"), sampling_seed(1729, "train/1"))
            cfg = build_worker_config(args, 4, self.upstream)
            actor = cfg.actor_rollout_ref.actor
            self.assertEqual(cfg.trainer.device, "cuda")
            self.assertEqual(actor.fsdp_config.dtype, "bfloat16")
            self.assertEqual(actor.optim.lr_warmup_steps, 5)
            self.assertEqual(actor.self_distillation.distillation_topk, 100)
            args.backend = "npu"
            cfg = build_worker_config(args, 4, self.upstream)
            self.assertEqual(cfg.actor_rollout_ref.actor.fsdp_config.dtype, "float16")

    def test_sibling_routing_and_reference_batch_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.make_args(Path(tmp))
            groups = []
            for i, answers in enumerate(([sample(1), sample(1, 2), sample(0)], [sample(0), sample(0), sample(0)])):
                groups.append({"unique_id": f"math/train/{i}", "group_id": f"g{i}", "messages": messages("2+2"),
                               "prompt_token_ids": [2, 3], "responses": answers,
                               "source": {"split": "train"},
                               "train_reference": r"The derivation adds two to two. \boxed{4}"})
            for variant, want in [("classic", [1,1,1,0,0,0]), ("errors_only", [0,0,1,0,0,0]),
                                  ("reference_full", [1]*6), ("reference_prefix", [1]*6)]:
                args.variant = variant
                tokenizer = FixtureTokenizer()
                worker = SimpleNamespace(tokenizer=tokenizer, config=build_worker_config(args, 4, self.upstream).actor_rollout_ref)
                payload = payload_from_groups(worker, groups, args)
                self.assertEqual(payload["tensors"]["self_distillation_mask"].tolist(), want)
                if variant.startswith("reference"):
                    body = tokenizer.dialogs[0][-1]["content"]
                    self.assertIn("derivation adds", body)
                    self.assertEqual(r"\boxed{4}" in body, variant == "reference_full")
                tensor = payload["tensors"]
                width = tensor["responses"].size(1)
                torch.testing.assert_close(tensor["teacher_input_ids"][:, -width:], tensor["responses"])
                view = routing_batch(local_batch(payload, 0, 2, 1.0))
                self.assertEqual(view.group_ids.tolist(), ["g0"] * 3)
                self.assertEqual(view.response_ids.tolist(), ["g0/0", "g0/1", "g0/2"])
                self.assertEqual(view.correct.tolist(), [True, True, False])

    def test_native_errors_only_keeps_original_sibling_source(self):
        samples = [sample(1, finish="length"), sample(0)]
        self.assertEqual(verified_demonstrations(samples, "errors_only", "native"), [None, 0])
        self.assertEqual(verified_demonstrations(samples, "errors_only", "median"), [None, None])
        with self.assertRaises(ValueError):
            training_reference({"source": {"split": "test"}, "unique_id": "eval", "train_reference": "x"},
                               "reference_full")

    @unittest.skipUnless(os.getenv("SDPO_MATH_GRADER_PYTHON"), "isolated Math-Verify interpreter not configured")
    def test_scoring_subprocess(self):
        from sdpo_math.grader import Grader
        with Grader() as grader:
            self.assertEqual(grader(r"\frac{1}{2}", r"\boxed{0.5}")["reward"], 1.0)
            self.assertEqual(grader("2", r"\boxed{3}")["reward"], 0.0)

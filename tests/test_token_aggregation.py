"""CPU checks for token aggregation against the pinned native SDPO loss."""

from types import SimpleNamespace
import unittest

import torch

from sdpo_math.token_aggregation import globally_normalized_loss
from verl.trainer.ppo.core_algos import compute_self_distillation_loss


class TokenAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native_loss = staticmethod(compute_self_distillation_loss)

    def setUp(self):
        self.initial = torch.tensor([0.25, -0.4, 0.65, 0.1, -0.2], dtype=torch.float64)
        self.config = SimpleNamespace(full_logit_distillation=True, distillation_topk=2,
                                      distillation_add_tail=True, alpha=0.5, is_clip=2.0)
        self.width = 40
        self.response_mask = torch.arange(self.width).unsqueeze(0) < torch.tensor([1, 40, 13, 7]).unsqueeze(1)
        self.active = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        self.offsets = torch.linspace(-1.0, 1.0, 4 * self.width * 5, dtype=torch.float64).reshape(4, self.width, 5)
        self.offsets[0, :, :] += torch.tensor([1.0, -1.0, 0.2, 0.4, -0.2])
        self.teacher = torch.softmax(self.offsets.flip(-1) * 0.7, dim=-1).log().detach()

    def arguments(self, parameter, indices, active=None):
        logits = parameter[None, None, :] + self.offsets[indices]
        student = logits.log_softmax(-1)
        topk, selected = student.topk(2, dim=-1)
        teacher = self.teacher[indices]
        chosen = student[..., 0]
        return {
            "student_log_probs": chosen,
            "teacher_log_probs": teacher[..., 0],
            "response_mask": self.response_mask[indices],
            "self_distillation_config": self.config,
            "old_log_probs": chosen.detach() - 0.1,
            "student_topk_log_probs": topk,
            "teacher_topk_log_probs": teacher.gather(-1, selected),
            "self_distillation_mask": (self.active if active is None else active)[indices],
            "loss_agg_mode": "token-mean",
            "rollout_is_weights": torch.linspace(0.7, 1.2, self.width, dtype=torch.float64)[None, :].expand(len(indices), -1),
        }

    def accumulated_gradient(self, normalized, active=None):
        active = self.active if active is None else active
        active_tokens = int((self.response_mask * active.unsqueeze(1)).sum().item())
        parameters = [self.initial.clone().requires_grad_() for _ in range(2)]
        for rank, parameter in enumerate(parameters):
            module = SimpleNamespace(compute_self_distillation_loss=self.native_loss)
            start = 2 * rank
            local = SimpleNamespace(batch={"response_mask": self.response_mask[start:start + 2]})
            if normalized:
                with globally_normalized_loss(module, local, world_size=2, active_tokens=active_tokens):
                    for index in range(start, start + 2):
                        loss, _ = module.compute_self_distillation_loss(**self.arguments(parameter, [index], active))
                        self.assertTrue(loss.requires_grad)
                        self.assertTrue(torch.isfinite(loss).item())
                        (loss / 2).backward()
                self.assertIs(module.compute_self_distillation_loss, self.native_loss)
            else:
                for index in range(start, start + 2):
                    loss, _ = module.compute_self_distillation_loss(**self.arguments(parameter, [index], active))
                    (loss / 2).backward()
        return torch.stack([parameter.grad for parameter in parameters]).mean(0)

    def test_unequal_one_and_forty_token_responses_match_global_native_gradient(self):
        parameter = self.initial.clone().requires_grad_()
        global_loss, _ = self.native_loss(**self.arguments(parameter, list(range(4))))
        global_loss.backward()
        corrected = self.accumulated_gradient(normalized=True)
        torch.testing.assert_close(corrected, parameter.grad, rtol=1e-12, atol=1e-12)
        uncorrected = self.accumulated_gradient(normalized=False)
        self.assertFalse(torch.allclose(uncorrected, parameter.grad, rtol=1e-4, atol=1e-6))

    def test_fully_masked_native_loss_remains_differentiable_with_zero_gradients(self):
        parameter = self.initial.clone().requires_grad_()
        active = torch.zeros_like(self.active)
        loss, _ = self.native_loss(**self.arguments(parameter, list(range(4)), active))
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        corrected = self.accumulated_gradient(normalized=True, active=active)
        torch.testing.assert_close(corrected, parameter.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(corrected, torch.zeros_like(corrected), rtol=0.0, atol=0.0)

    def test_original_native_function_is_restored_after_update_failure(self):
        module = SimpleNamespace(compute_self_distillation_loss=self.native_loss)
        with self.assertRaisesRegex(RuntimeError, "update failed"):
            with globally_normalized_loss(module, {"response_mask": self.response_mask}, 1, 41):
                raise RuntimeError("update failed")
        self.assertIs(module.compute_self_distillation_loss, self.native_loss)

    def test_mismatched_zero_global_count_rejects_active_microbatch(self):
        module = SimpleNamespace(compute_self_distillation_loss=self.native_loss)
        parameter = self.initial.clone().requires_grad_()
        with globally_normalized_loss(module, {"response_mask": self.response_mask}, 1, 0):
            with self.assertRaisesRegex(ValueError, "global active"):
                module.compute_self_distillation_loss(**self.arguments(parameter, [0]))

    def test_non_token_mean_and_multiple_sequence_microbatches_are_rejected(self):
        module = SimpleNamespace(compute_self_distillation_loss=self.native_loss)
        parameter = self.initial.clone().requires_grad_()
        with globally_normalized_loss(module, {"response_mask": self.response_mask}, 1, 41):
            arguments = self.arguments(parameter, [0])
            arguments["loss_agg_mode"] = "seq-mean-token-mean"
            with self.assertRaisesRegex(ValueError, "token-mean"):
                module.compute_self_distillation_loss(**arguments)
            with self.assertRaisesRegex(ValueError, "one response"):
                module.compute_self_distillation_loss(**self.arguments(parameter, [0, 1]))


if __name__ == "__main__":
    unittest.main()

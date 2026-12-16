import torch
import torch.nn as nn
from trl import DistillationTrainer
from trl.trainer.utils import selective_log_softmax


class PGOPDTrainer(DistillationTrainer):
    """Sampled-token policy gradient OPD (Thinking Machines formulation)."""

    def _get_teacher_model(self) -> nn.Module:
        # 1. Check common single-teacher attribute names
        for attr in ("teacher_model", "teacher", "ref_model"):
            candidate = getattr(self, attr, None)
            if isinstance(candidate, nn.Module):
                return candidate

        # 2. Check multi-teacher dict/list containers (introduced in newer TRL)
        for attr in ("teacher_models", "teachers"):
            container = getattr(self, attr, None)
            if isinstance(container, dict) and container:
                first = next(iter(container.values()))
                if isinstance(first, nn.Module):
                    return first
            elif isinstance(container, (list, tuple)) and container:
                if isinstance(container[0], nn.Module):
                    return container[0]

        # 3. Fallback: find any nn.Module on `self` that isn't the student model
        student_unwrapped = getattr(self.model, "module", self.model)
        for name, val in vars(self).items():
            if isinstance(val, nn.Module) and val is not self.model and val is not student_unwrapped:
                return val

        raise AttributeError(
            f"Could not locate teacher module on {type(self).__name__}. "
            f"Attributes: {list(vars(self).keys())}"
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        # Student forward pass (only keep completion logits)
        student_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep + 1,
        ).logits[:, :-1, :]
        student_logp = selective_log_softmax(student_logits, completion_ids)

        # Frozen teacher forward pass
        teacher = self._get_teacher_model()
        with torch.no_grad():
            teacher_logits = teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=logits_to_keep + 1,
            ).logits[:, :-1, :]
            teacher_logp = selective_log_softmax(teacher_logits, completion_ids)
            del teacher_logits

        # Reverse KL and stop-gradient advantage
        kl_penalty = student_logp - teacher_logp
        advantage = (-kl_penalty).detach()

        mask = completion_mask.to(student_logp.dtype)
        denom = mask.sum().clamp_min(1.0)
        loss = -(advantage * student_logp * mask).sum() / denom

        # Log reverse KL metric to TRL
        mean_kl = (kl_penalty.detach() * mask).sum() / denom
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["pg_opd/reverse_kl"].append(mean_kl.item())

        return (loss, None) if return_outputs else loss
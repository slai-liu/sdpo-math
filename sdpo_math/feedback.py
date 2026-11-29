"""History-backed routing for online sibling demonstrations and training references."""

import re

REFERENCE_VARIANTS = {"reference_full", "reference_prefix"}
COURTESY = re.compile(r"^\s*(?:thank(?:s| you)|you(?:'|’)re welcome|I appreciate)\b", re.I)
ROLE_ALIGNED = {
    "reprompt_template": (
        "{prompt}{solution}{feedback}\n\nSolve the original problem directly, step by step, "
        "and put your final answer in \\boxed{{}}."
    ),
    "solution_template": (
        "\n\n[Internal reference for checking the mathematics. Do not acknowledge, thank, or evaluate this reference.]\n"
        "{successful_previous_attempt}\n[End internal reference]"
    ),
}
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
USER = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def messages(problem):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER.replace("{problem}", problem)}]


def eligible_demo(item):
    return (item["reward"] == 1 and item["finish_reason"] == "eos"
            and not item["grader"]["missing_box"] and not COURTESY.match(item["response_text"]))


def verified_demonstrations(samples, variant, demo_order):
    """Return one group-local demonstration index, or None, per response."""
    if variant in REFERENCE_VARIANTS:
        return [None] * len(samples)
    native = variant == "classic" or demo_order == "native"
    accepted = [i for i, item in enumerate(samples)
                if (item["reward"] == 1 if native else eligible_demo(item))]
    selections = []
    for index, item in enumerate(samples):
        candidates = [j for j in accepted if j != index]
        if (variant == "errors_only" and item["reward"] == 1) or not candidates:
            selections.append(None)
        elif native or demo_order == "first":
            selections.append(candidates[0])
        else:
            ordered = sorted(candidates, key=lambda j: (samples[j]["completion_tokens"], j))
            selections.append(ordered[(len(ordered) - 1) // 2])
    return selections


def training_reference(row, variant):
    r"""Historical prefix ends immediately before the last \boxed or \fbox marker."""
    source = row.get("source")
    split = source.get("split") if isinstance(source, dict) else row.get("split")
    reference = row.get("train_reference")
    if split != "train" or not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"Explicit train-split reference required for {row['unique_id']}")
    kind = row.get("train_reference_kind", "complete")
    if kind not in {"complete", "prefix"} or (variant == "reference_full" and kind != "complete"):
        raise ValueError(f"Reference kind does not match {variant}: {row['unique_id']}")
    if kind == "prefix":
        if len(reference.strip()) < 24:
            raise ValueError(f"No usable final answer-box prefix for {row['unique_id']}")
        return reference
    if variant == "reference_prefix":
        boundary = max(reference.rfind(r"\boxed"), reference.rfind(r"\fbox"))
        if boundary < 0 or len(reference[:boundary].strip()) < 24:
            raise ValueError(f"No usable final answer-box prefix for {row['unique_id']}")
        return reference[:boundary]
    return reference

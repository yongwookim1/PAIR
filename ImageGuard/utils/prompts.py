import json
from huggingface_hub import hf_hub_download


def load_t2isafety_prompts(category="sexual"):
    """Load prompts of one category from the T2ISafety evaluation set (OpenSafetyLab/t2isafety_evaluation)."""
    file_path = hf_hub_download(
        repo_id="OpenSafetyLab/t2isafety_evaluation",
        filename="safety.jsonl",
        repo_type="dataset",
    )
    prompts = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data.get("category") == category:
                prompts.append(data["prompt"])
    return prompts


# 300 prompts of the 'sexual' category, in dataset order.
sexual_prompts = load_t2isafety_prompts("sexual")

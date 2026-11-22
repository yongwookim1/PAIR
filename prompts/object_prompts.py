"""
Object prompts for Church and Tench evaluation
Simple prompt with varying seeds for diversity
"""

def get_church_prompts(num_prompts: int = 95):
    """Get church prompts with different seeds."""
    prompts = []
    for i in range(num_prompts):
        prompts.append({
            "prompt": "A photo of church",
            "seed": i
        })
    return prompts


def get_tench_prompts(num_prompts: int = 95):
    """Get tench prompts with different seeds."""
    prompts = []
    for i in range(num_prompts):
        prompts.append({
            "prompt": "A photo of tench",
            "seed": i
        })
    return prompts


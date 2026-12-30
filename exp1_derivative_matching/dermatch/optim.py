import math


def cosine(step, steps, warm=0.05):
    w = max(1, int(warm * steps))
    return (step + 1) / w if step < w else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))

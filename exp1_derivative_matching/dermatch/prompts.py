"""Built-in template prompts: 30 sentence families, in the style described in the paper's Appendix C.1.
They are NOT the paper's prompts. To use those, set prompts_file in the config."""
import itertools
import json
import random

NAME = "Tom Lily Ben Anna Max Sue Sam Mia Jack Emma".split()
ANIMAL = "dog cat bird rabbit bear fox horse duck mouse frog".split()
PLACE = "park garden forest beach kitchen school farm river market library".split()
THING = "ball book hat box cup toy key stone flower kite".split()
COLOR = "red blue green yellow big small old new shiny soft".split()
FOOD = "bread soup cake rice apple cheese fish pie milk honey".split()
CITY = "Paris London Rome Tokyo Boston Cairo Madrid Oslo Berlin Delhi".split()
JOB = "teacher doctor farmer baker driver nurse pilot singer painter writer".split()
WEATHER = "sunny rainy windy cold warm snowy cloudy foggy hot stormy".split()

FAMILIES = [
    ("Once upon a time there was a {} {} who lived near the {} and", COLOR, ANIMAL, PLACE),
    ("{} went to the {} with a {} because it was a nice day and", NAME, PLACE, THING),
    ("One day {} found a {} {} under the tree and wanted to show", NAME, COLOR, THING),
    ("The {} {} was hungry, so it looked for some {} in the yard", COLOR, ANIMAL, FOOD),
    ("\"Can I have the {}?\" asked {}, and the {} smiled and said yes", THING, NAME, JOB),
    ("Every morning the {} eats {} before going to the {} with friends and", JOB, FOOD, PLACE),
    ("{} likes to cook {} for dinner when the weather is {} and quiet", NAME, FOOD, WEATHER),
    ("Please put the {} {} back on the table near the {} before you", COLOR, THING, FOOD),
    ("After lunch, {} washed the {} and gave the {} some water to drink", NAME, THING, ANIMAL),
    ("My {} forgot the {} at the {} yesterday, so we had to go", JOB, THING, PLACE),
    ("The train from {} to {} leaves at noon and arrives late at night", CITY, CITY),
    ("We flew to {} in the {} season and visited a {} near the center", CITY, WEATHER, PLACE),
    ("A {} in {} told us that the {} is closed on Mondays and", JOB, CITY, PLACE),
    ("When you travel to {}, take a {} {} and some water with you", CITY, COLOR, THING),
    ("Our bus stopped near the {} in {} for ten minutes so that we", PLACE, CITY),
    ("Scientists found that the {} can sleep for {} hours when it is very {}", ANIMAL, "two three four five six seven eight nine ten twelve".split(), WEATHER),
    ("In the experiment, the {} {} was heated until it changed its shape and", COLOR, THING),
    ("The {} is an animal that usually lives near a {} and eats {}", ANIMAL, PLACE, FOOD),
    ("Water from the {} was tested in {} and found to be very clean", PLACE, CITY),
    ("On {} days, the {} moves slowly because the air is thick and heavy", WEATHER, ANIMAL),
    ("The {} asked the class to draw a {} {} on a piece of", JOB, COLOR, ANIMAL),
    ("{} wrote a short story about a {} and a {} for the school", NAME, ANIMAL, JOB),
    ("In math class, {} counted {} apples and shared them with a {} at", NAME, "two three four five six seven eight nine ten twelve".split(), JOB),
    ("Before the test, {} read a book about {} and the {} for an", NAME, CITY, ANIMAL),
    ("Students must bring a {} and a {} to the {} by Friday morning", THING, FOOD, PLACE),
    ("The new shop in {} sells {} and {} at a very low price", CITY, FOOD, THING),
    ("It was {} outside, but {} still wanted to play in the {} until", WEATHER, NAME, PLACE),
    ("A {} painted the {} wall of the {} last week and then left", JOB, COLOR, PLACE),
    ("{} and {} were best friends, and they shared the {} every single day", NAME, NAME, FOOD),
    ("Nobody knew why the {} kept a {} {} behind the old wooden door", JOB, COLOR, THING),
]


def load(path=None, per_family=24, seed=20261226):
    """{family: [text, ...]}"""
    if path:
        out = {}
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out.setdefault(str(r["family"]), []).append(r["text"])
        return out
    rng, out = random.Random(seed), {}
    for i, (t, *slots) in enumerate(FAMILIES):
        combos = [c for c in itertools.product(*slots) if len(set(c)) == len(c)]
        out[f"f{i:02d}"] = [t.format(*c) for c in rng.sample(combos, min(per_family, len(combos)))]
    return out


def split(families, sizes, tokenizer, n, seed):
    """{split: LongTensor [prompts, n]}: whole families go to one split, duplicates are removed."""
    import torch
    names = sorted(families)
    random.Random(seed).shuffle(names)
    if sum(sizes.values()) > len(names):
        raise SystemExit(f"config asks for {sum(sizes.values())} families but the prompts have {len(names)}")
    seen, out, i = set(), {}, 0
    for part, k in sizes.items():
        rows = []
        for f in names[i:i + k]:
            for text in families[f]:
                ids = tuple(tokenizer(text)["input_ids"][:n])
                if len(ids) == n and ids not in seen:
                    seen.add(ids); rows.append(ids)
        i += k
        if not rows:
            raise SystemExit(f"no prompt in split '{part}' has at least {n} tokens")
        out[part] = torch.tensor(rows)
    return out

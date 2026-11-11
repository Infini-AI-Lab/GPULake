#!/usr/bin/env python3
"""Build the sentence sets of the serve-ming-tts task from LibriSpeech-PC (OpenSLR 145, CC BY 4.0).

LibriSpeech-PC has the punctuated, cased transcripts of LibriSpeech. Sentences are kept if the original
recording is 4-10 s long, the text has only ASCII letters and simple punctuation (no digits, so text
normalization does not matter) and ends with . ! or ?. Grader and agent sets come from different splits,
so they share no sentences, books or speakers:

  tests/heldout.json                         50  test-clean: quality gate, grader only
  tests/throughput.json                     200  test-clean: throughput workload, grader only
  environment/bench/data/dev.json            50  dev-clean: the agent's quality self-check
  environment/bench/data/bench.json         200  dev-clean: the agent's throughput workload

Each item is {id, text, voice}; voices alternate between US_Emma and UK_George.

    python3 make_ming_data.py --manifests DIR_WITH_test-clean.json_AND_dev-clean.json --task ../serve-ming-tts
"""
import argparse, json, os, random, re

VOICES = ("US_Emma", "UK_George")
OK = re.compile(r"^[A-Z][A-Za-z ,.;:!?'\-]+[.!?]$")


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        t = r["text"].strip()
        if 4.0 <= r["duration"] <= 10.0 and OK.match(t) and "  " not in t and len(t.split()) >= 6:
            out.append({"id": os.path.basename(r["audio_filepath"]).rsplit(".", 1)[0], "text": t,
                        "orig_duration": r["duration"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=20261111)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    test, dev = load(os.path.join(a.manifests, "test-clean.json")), load(os.path.join(a.manifests, "dev-clean.json"))
    print(f"eligible: test-clean {len(test)}, dev-clean {len(dev)}")
    rng.shuffle(test)
    rng.shuffle(dev)

    def voiced(items):
        return [dict(x, voice=VOICES[i % 2]) for i, x in enumerate(items)]

    out = {"tests/heldout.json": voiced(test[:50]), "tests/throughput.json": voiced(test[50:250]),
           "environment/bench/data/dev.json": voiced(dev[:50]), "environment/bench/data/bench.json": voiced(dev[50:250])}
    for rel, items in out.items():
        p = os.path.join(a.task, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(items, open(p, "w"), indent=1)
        d = [x["orig_duration"] for x in items]
        print(f"{rel}: {len(items)} sentences, original speech {sum(d) / len(d):.1f} s on average")


if __name__ == "__main__":
    main()

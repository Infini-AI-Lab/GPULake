#!/usr/bin/env python3
"""Writes the OpenCode configs of a film run: the filmmaker's (model, permissions for headless work, OpenRouter key from
a file, the gpulake MCP server) and the blind critic's (same provider setup, a `critic` agent, no MCP, no web).
   oc_config.py --model P/M --critic-model P/M --gpulake-url URL --out FILE --critic-out FILE"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--critic-model", required=True)
ap.add_argument("--gpulake-url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--critic-out", required=True)
a = ap.parse_args()

# models OpenCode's catalog may not describe fully: say they take images (the read tool then attaches pictures)
VISION = {
    "deepseek/deepseek-v4.1-flash": {"name": "DeepSeek V4.1 Flash", "context": 1048576, "output": 65536},
    "deepseek/deepseek-v4.1-flash-1214": {"name": "DeepSeek V4.1 Flash 1214", "context": 1048576, "output": 65536},
    "qwen/qwen3.8-27b": {"name": "Qwen3.8 27B", "context": 262144, "output": 32768},
    "qwen/qwen4-35b-a3b": {"name": "Qwen4 35B A3B", "context": 262144, "output": 32768},
    "z-ai/glm-5.3-flash": {"name": "GLM-5.3 Flash", "context": 262144, "output": 32768},
    "moonshotai/kimi-k3": {"name": "Kimi K3", "context": 262144, "output": 32768},
}


def provider_block(models):
    blk = {"openrouter": {"options": {"apiKey": "{file:/home/agent/.keys/openrouter.key}"}, "models": {}}}
    for m in models:
        prov, _, mid = m.partition("/")
        if prov == "openrouter" and mid in VISION:
            v = VISION[mid]
            blk["openrouter"]["models"][mid] = {
                "name": v["name"], "attachment": True, "reasoning": True, "tool_call": True,
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "limit": {"context": v["context"], "output": v["output"]}}
    return blk


# small_model: OpenCode titles every session with a "small" model. Unset, it picks the cheapest/newest model of the
# provider whose name says nano/flash/lite/mini/...: on OpenRouter that was google/gemini-3.8-flash and, at times, the
# image model google/gemini-nano-banana-2.1 (~1070 title calls over the film runs to 2026-12-19, each sending the whole
# first prompt). Pin it to the film's own model.
base = {"$schema": "https://opencode.ai/config.json", "autoupdate": False, "share": "disabled",
        "small_model": a.model, "provider": provider_block({a.model, a.critic_model})}

film = dict(base, model=a.model,
            # headless: everything allowed (the sandbox is the boundary), nothing asks, no question tool
            permission={"*": "allow", "external_directory": {"*": "allow"}, "doom_loop": "allow", "question": "deny"},
            mcp={"gpu": {"type": "remote", "url": a.gpulake_url.rstrip("/") + "/mcp",
                         "headers": {"Authorization": "Bearer {env:GPULAKE_TOKEN}"}, "timeout": 360000}},
            compaction={"auto": True})
critic = dict(base, model=a.critic_model,
              permission={"*": "allow", "external_directory": {"*": "allow"}, "doom_loop": "allow", "question": "deny",
                          "webfetch": "deny", "websearch": "deny", "task": "deny", "skill": "deny"},
              agent={"critic": {"mode": "primary", "model": a.critic_model,
                                "description": "Independent blind film critic",
                                "prompt": "You are an independent, blind film critic. You review only the material "
                                          "you are given. Open every image you are told to open with the read tool "
                                          "and judge only what you see. Answer with the JSON asked for."}})
json.dump(film, open(a.out, "w"), indent=1)
json.dump(critic, open(a.critic_out, "w"), indent=1)

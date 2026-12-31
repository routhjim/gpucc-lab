"""One chat request to an OpenAI-compatible endpoint, for scripts/hints and scripts/llmrw.

Settings come from the environment so that no key is ever written into a command line or a file here:
  GPUCC_LLM_KEY_FILE   file holding the API key (default ~/.config/gpucc/llm_key); sent as a Bearer token
  GPUCC_LLM_KEY        the key itself (overrides the file)
  GPUCC_LLM_MAX_TOKENS answer budget including the model's reasoning (default 16000)
  GPUCC_LLM_EFFORT     reasoning_effort to send (default: not sent)
  GPUCC_LLM_TEMPERATURE, GPUCC_LLM_TOP_P, GPUCC_LLM_MIN_P
                       sampling settings; when set they replace what the calling tool asks for
                       (some models are meant to be run at their maker's settings, not at 0)
  GPUCC_LLM_SYSTEM_FILE  a file whose text is sent as the system message
Requests go one at a time. An answer cut off by the token budget is asked once more with twice the
budget and otherwise raises: a truncated answer must not be mistaken for a bad one. A refused
connection raises at once (no retry loop: the server may be stopped on purpose).
"""
import json
import os
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def _key():
    k = os.environ.get("GPUCC_LLM_KEY", "").strip()
    if k:
        return k
    p = os.environ.get("GPUCC_LLM_KEY_FILE", os.path.expanduser("~/.config/gpucc/llm_key"))
    try:
        return open(p).read().strip()
    except OSError:
        return ""


def chat(endpoint, model, prompt, temperature=0.0, timeout=1800, log=None):
    """Returns (answer_text, info) where info has reasoning, seconds, usage, finish_reason."""
    budget = int(os.environ.get("GPUCC_LLM_MAX_TOKENS", "16000"))
    headers = {"Content-Type": "application/json"}
    k = _key()
    if k:
        headers["Authorization"] = "Bearer " + k
    for attempt in (1, 2):
        msgs = [{"role": "user", "content": prompt}]
        sysf = os.environ.get("GPUCC_LLM_SYSTEM_FILE", "").strip()
        if sysf:
            msgs.insert(0, {"role": "system", "content": open(sysf).read()})
        body = {"model": model, "temperature": temperature, "max_tokens": budget, "messages": msgs}
        for env, key in (("GPUCC_LLM_TEMPERATURE", "temperature"), ("GPUCC_LLM_TOP_P", "top_p"), ("GPUCC_LLM_MIN_P", "min_p")):
            v = os.environ.get(env, "").strip()
            if v:
                body[key] = float(v)
        eff = os.environ.get("GPUCC_LLM_EFFORT", "").strip()
        if eff:
            body["reasoning_effort"] = eff
        req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
        except urllib.error.HTTPError as e:
            raise LLMError("the model server answered HTTP %d%s" % (e.code, " (API key missing or wrong)" if e.code in (401, 403) else ""))
        except (urllib.error.URLError, OSError) as e:
            raise LLMError("cannot reach the model server at %s: %s" % (endpoint, getattr(e, "reason", e)))
        ch = j["choices"][0]
        msg = ch.get("message", {})
        info = {"reasoning": msg.get("reasoning_content") or "", "seconds": round(time.time() - t0, 1),
                "usage": j.get("usage", {}), "finish_reason": ch.get("finish_reason")}
        if log:
            log("%.1f s, finish %s, usage %s" % (info["seconds"], info["finish_reason"], json.dumps(info["usage"])))
        if ch.get("finish_reason") == "length":
            if attempt == 1:
                budget *= 2
                continue
            raise LLMError("answer cut off at %d tokens twice (raise GPUCC_LLM_MAX_TOKENS)" % budget)
        return (msg.get("content") or ""), info

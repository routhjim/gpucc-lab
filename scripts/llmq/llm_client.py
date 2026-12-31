"""One chat request to an OpenAI-compatible endpoint, for scripts/hints and scripts/llmrw.

Settings come from the environment so that no key is ever written into a command line or a file here:
  GPUCC_LLM_KEY_FILE   file holding the API key (default ~/.config/gpucc/llm_key); sent as a Bearer token
  GPUCC_LLM_KEY        the key itself (overrides the file)
  GPUCC_LLM_MAX_TOKENS answer budget including the model's reasoning (default 16000)
  GPUCC_LLM_EFFORT     reasoning_effort to send (default: not sent)
  GPUCC_LLM_TEMPERATURE, GPUCC_LLM_TOP_P, GPUCC_LLM_MIN_P
                       sampling settings; when set they replace what the calling tool asks for
                       (some models are meant to be run at their maker's settings, not at 0)
  GPUCC_LLM_SYSTEM_FILE  a file whose text is sent as the system message (overrides the calling tool's own)
  GPUCC_LLM_MAX_TOKENS_CAP  the budget is doubled after a cut-off only up to this (default 64000)
  GPUCC_LLM_THINK_LIMIT  the server's own limit on reasoning tokens (default 32768), for the truncation flag
The info returned with every answer records the settings sent and `thinking_truncated`: true when
the reasoning length is within 5% of three quarters of max_tokens or of the server's limit, i.e.
when the server probably closed the reasoning and the answer rests on an unfinished thought.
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


SERVER_THINK_LIMIT = int(os.environ.get("GPUCC_LLM_THINK_LIMIT", "32768"))     # the server's own cap on reasoning tokens


def thinking_stats(reasoning, answer, usage, budget):
    """(estimated reasoning tokens, truncated?). Servers that count reasoning inside completion_tokens
    without saying how much: split by text length. Some servers close the reasoning at three quarters
    of max_tokens (or at their own limit) and make the model answer from unfinished reasoning while
    still reporting finish_reason "stop": a reasoning length within 5% of either limit is flagged."""
    det = (usage or {}).get("completion_tokens_details") or {}
    ct = (usage or {}).get("completion_tokens") or 0
    rt = det.get("reasoning_tokens")
    if rt is None:
        n = len(reasoning) + len(answer)
        rt = int(round(ct * len(reasoning) / n)) if n else 0
    trunc = any(lim and abs(rt - lim) <= 0.05 * lim for lim in (0.75 * budget, SERVER_THINK_LIMIT))
    return rt, bool(reasoning) and trunc


def chat(endpoint, model, prompt, temperature=0.0, timeout=1800, log=None, system_file=None):
    """Returns (answer_text, info) where info has reasoning, seconds, usage, finish_reason."""
    budget = int(os.environ.get("GPUCC_LLM_MAX_TOKENS", "16000"))
    headers = {"Content-Type": "application/json"}
    k = _key()
    if k:
        headers["Authorization"] = "Bearer " + k
    for attempt in (1, 2):
        msgs = [{"role": "user", "content": prompt}]
        sysf = os.environ.get("GPUCC_LLM_SYSTEM_FILE", "").strip() or (system_file or "")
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
                "usage": j.get("usage", {}), "finish_reason": ch.get("finish_reason"),
                "settings": {k: body.get(k) for k in ("temperature", "top_p", "min_p", "reasoning_effort", "max_tokens")}}
        info["settings"]["system"] = os.path.basename(sysf) if sysf else None
        info["reasoning_tokens_est"], info["thinking_truncated"] = thinking_stats(info["reasoning"], msg.get("content") or "", info["usage"], budget)
        if log:
            log("%.1f s, finish %s, usage %s" % (info["seconds"], info["finish_reason"], json.dumps(info["usage"])))
        if ch.get("finish_reason") == "length":
            if attempt == 1 and budget * 2 <= int(os.environ.get("GPUCC_LLM_MAX_TOKENS_CAP", "64000")):
                budget *= 2
                continue
            raise LLMError("answer cut off at %d tokens (raise GPUCC_LLM_MAX_TOKENS)" % budget)
        return (msg.get("content") or ""), info

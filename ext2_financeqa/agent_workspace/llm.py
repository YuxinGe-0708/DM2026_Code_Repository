"""Short-lived, tool-isolated Codex App Server client. No access to a shell or MCP."""
import json
import shutil
import subprocess
import threading


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def codex_binary():
    binary = shutil.which("codex.exe") or shutil.which("codex")
    if not binary:
        raise RuntimeError("Install Codex CLI and run codex login first")
    return binary


def generate(*, model, effort, system, developer, prompt, schema, trace,
             tools=None, dispatch=None, timeout=150):
    """Return final text only. Update trace in place, including on failure."""
    proc = subprocess.Popen([codex_binary(), "app-server"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            encoding="utf-8", errors="replace")
    watchdog = threading.Timer(timeout, proc.kill)
    watchdog.start()
    trace.update(usage={}, model_requests=0)

    def send(**obj):
        print(dumps(obj), file=proc.stdin, flush=True)

    def receive():
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Model process closed its stream or exceeded timeout")
        return json.loads(line)

    def request(seq, method, params):
        send(id=seq, method=method, params=params)
        while True:
            msg = receive()
            if msg.get("id") == seq:
                if "error" in msg:
                    raise RuntimeError(msg["error"]["message"])
                return msg["result"]

    try:
        request(1, "initialize", {
            "clientInfo": {"name": "financeqa", "version": "1.0"},
            "capabilities": {"experimentalApi": True}})
        send(method="initialized")
        start = request(2, "thread/start", dict(
            model=model, baseInstructions=system, developerInstructions=developer,
            isolatedDynamicTools=True, ephemeral=True, environments=[], dynamicTools=tools or []))
        if not start.get("isolatedDynamicTools") or start["model"] != model:
            raise RuntimeError("The server must honor tool isolation and the requested model")
        tid = start["thread"]["id"]
        trace.update(model=start["model"], thread_id=tid, isolated=True)
        params = dict(threadId=tid, effort=effort, input=[dict(type="text", text=prompt)])
        if schema:
            params["outputSchema"] = schema
        request(3, "turn/start", params)
        final = ""
        while True:
            msg = receive()
            method, data = msg.get("method"), msg.get("params", {})
            if method == "item/tool/call" and dispatch:
                if data["threadId"] != tid:
                    raise RuntimeError("Unexpected thread")
                payload, ok = dispatch(data["tool"], data["arguments"], data["callId"])
                send(id=msg["id"], result=dict(
                    contentItems=[dict(type="inputText", text=dumps(payload))], success=ok))
            elif "id" in msg:
                raise RuntimeError(f"Unexpected request {method}")
            elif method == "thread/tokenUsage/updated":
                # 'total' already includes previous steps of this thread.
                trace["usage"] = data["tokenUsage"]["total"]
                trace["model_requests"] += 1
            elif method == "item/completed" and data["item"]["type"] == "agentMessage":
                if data["item"].get("phase") in ("final_answer", None):
                    final = data["item"]["text"]
            elif method == "turn/completed":
                turn = data["turn"]
                trace["turn_ms"] = turn.get("durationMs")
                if turn["status"] != "completed" or not final:
                    raise RuntimeError(str(turn.get("error") or "Missing model response"))
                return final
    finally:
        watchdog.cancel()
        proc.stdin.close()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

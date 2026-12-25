"""Independent local judging. Invokes the supplied evaluator without editing it.

Only the official prompts leave the evaluator. The loopback adapter adds a JSON
response schema and records server usage, without rewriting any messages, answers
or decisions. An arbitrary remote judge is never contacted by this script.
"""
import argparse
import datetime as dt
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.request import build_opener, ProxyHandler, Request

BASE = Path(__file__).resolve().parent
EVAL = BASE / "evaluation_only"
MODEL = "Qwen3-4B-Q4_K_M"
SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
TAGS = ["CORRECT_INFO", "INCORRECT_INFO", "INSUFFICIENT_INFO"]
SCHEMA = {"type": "object", "properties": {
    "context_quality": {"type": "string", "enum": TAGS},
    "evidence_text": {"type": "string"}, "reasoning": {"type": "string"}},
    "required": ["context_quality", "evidence_text", "reasoning"],
    "additionalProperties": False}
HTTP = build_opener(ProxyHandler({}))


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        t = time.perf_counter()
        stat = {"started": now()}
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload["model"] != MODEL or payload["temperature"] != 0:
                raise ValueError("Unexpected judge configuration")
            stat["messages_sha256"] = hashlib.sha256(
                json.dumps(payload["messages"], sort_keys=True).encode()).hexdigest()
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "support", "strict": True, "schema": SCHEMA}}
            req = Request(self.server.backend + self.path, json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
            with HTTP.open(req, timeout=55) as reply:
                raw = reply.read()
            result = json.loads(raw)
            stat.update(usage=result["usage"], timings=result.get("timings", {}))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as exc:
            stat["error"] = str(exc)
            self.send_error(502)
        finally:
            stat["seconds"] = round(time.perf_counter() - t, 4)
            self.server.stats.append(stat)


def evaluate(name, prefix, bridge, info):
    if not re.fullmatch(r"[\w-]+", prefix + name):
        raise ValueError("Only directory names are allowed")
    batch = BASE / "agent_workspace" / "outputs" / name
    preds = batch / "predictions.json"
    summ = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    cfg = json.loads((batch / "config.json").read_text(encoding="utf-8"))
    if file_hash(preds) != summ["predictions_sha256"]:
        raise ValueError(f"Prediction digest mismatch for {name}")
    out = BASE / "evaluation_outputs" / (prefix + name)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ["score.json", "judge.json"]):
        raise FileExistsError("Keep earlier results. Supply a different --prefix.")
    cmd = [sys.executable, str(EVAL / "evaluate.py"), "--split", cfg["split"],
           "--predictions", str(preds)]
    env = os.environ.copy()
    env.pop("LLM_API_KEY", None)
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    check = out / "check.json"
    if not check.exists():
        subprocess.run([*cmd, "--check-only", "--output", str(check)], check=True, env=env)
    checked = json.loads(check.read_text(encoding="utf-8"))
    if checked["empty_answers"] or checked["missing_predictions"]:
        raise ValueError("Incomplete predictions")
    url = f"http://127.0.0.1:{bridge.server_port}/v1/chat/completions"
    start, tic, bridge.stats = now(), time.perf_counter(), []
    subprocess.run([*cmd, "--judge-url", url, "--model", MODEL,
                    "--output", str(out / "score.json")], check=True, env=env)
    elapsed = round(time.perf_counter() - tic, 3)
    report = json.loads((out / "score.json").read_text(encoding="utf-8"))
    stats = bridge.stats
    for r, stat in zip(report["results"], stats):
        stat["question_id"] = r["question_id"]
    meta = dict(**info, started=start, finished=now(), seconds=elapsed, requests=stats,
                usage={key: sum(x.get("usage", {}).get(key, 0) for x in stats)
                       for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
                predictions_sha256=file_hash(preds), score_sha256=file_hash(out / "score.json"))
    save(out / "judge.json", meta)
    if len(stats) != len(report["results"]) or not report["evaluation_complete"]:
        raise RuntimeError(f"See {out} for incomplete judgments")
    print(name, "OK", elapsed, "s", meta["usage"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="llama-server executable")
    parser.add_argument("--weights", required=True, type=Path, help=MODEL + ".gguf")
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--prefix", default="", help="use a fresh prefix for reruns")
    parser.add_argument("batches", nargs="+")
    args = parser.parse_args()
    if file_hash(args.weights) != SHA256:
        parser.error("Incorrect judge model")
    server = args.server.resolve()
    opts = ["--host", "127.0.0.1", "--port", str(args.port), "--alias", MODEL,
            "--ctx-size", "4096", "--parallel", "1", "--n-gpu-layers", "99",
            "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
            "--reasoning", "off", "--seed", "42", "--no-webui", "--offline"]
    if file_hash(server) != "56ade4dd5d1df2bba035b3b613e4c1914154a1ac27c78e6e1025416c22d6fe5d":
        parser.error("Expected the provided llama.cpp b13649 Windows CUDA server")
    info = dict(model=MODEL, model_sha256=SHA256, server_sha256=file_hash(server),
                server_release="b13649", server_options=opts, temperature=0, schema=SCHEMA,
                evaluator_files={f: file_hash(EVAL / f) for f in
                                 ["evaluate.py", "evaluator_system.txt", "evaluator_user.txt"]})
    logdir = BASE / "tmp"
    logdir.mkdir(exist_ok=True)
    backend = f"http://127.0.0.1:{args.port}"
    with HTTPServer(("127.0.0.1", 0), Handler) as bridge, \
            (logdir / "llama.log").open("wb") as log:
        bridge.backend = backend
        proc = subprocess.Popen([str(server), "-m", str(args.weights.resolve()), *opts],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server failed to start. See tmp/llama.log")
                try:
                    with HTTP.open(backend + "/health", timeout=1) as resp:
                        if json.load(resp).get("status") == "ok":
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("llama-server startup timed out")
            threading.Thread(target=bridge.serve_forever, daemon=True).start()
            try:
                for name in args.batches:
                    evaluate(name, args.prefix, bridge, info)
            finally:
                bridge.shutdown()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()

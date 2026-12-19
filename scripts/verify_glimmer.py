#!/usr/bin/env python3
"""Minimum Effective Verification Suite for Muse Glimmer 1.5:
Math reasoning, executable Python code, German logic + CJK-leak check,
OpenAI tool calling (positive + negative control), Vision (2 images), and Needle-in-a-Haystack."""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import time
import urllib.request


def chat(base_url: str, model: str, messages: list, max_tokens: int = 2048,
         tools: list | None = None, reasoning_effort: str = "medium",
         temperature: float = 0.0, timeout: int = 300) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    if temperature > 0:
        payload["top_p"] = 0.95
        payload["top_k"] = 64
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def has_cjk(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text or "")


def make_test_images() -> tuple[str, str]:
    """Generate two crisp PNGs (geometric shapes + OCR receipt) without requiring external files."""
    from PIL import Image, ImageDraw, ImageFont

    # Image 1: Geometric shapes
    im1 = Image.new("RGB", (640, 360), "white")
    d1 = ImageDraw.Draw(im1)
    d1.ellipse((50, 80, 210, 240), fill=(220, 30, 30), outline="black", width=3)
    d1.rectangle((420, 80, 580, 240), fill=(30, 90, 220), outline="black", width=3)
    d1.polygon([(320, 220), (250, 330), (390, 330)], fill=(30, 170, 60), outline="black")
    b1 = io.BytesIO()
    im1.save(b1, format="PNG")
    img1_b64 = base64.b64encode(b1.getvalue()).decode()

    # Image 2: High-contrast OCR badge
    im2 = Image.new("RGB", (640, 260), (248, 248, 248))
    d2 = ImageDraw.Draw(im2)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except Exception:
        font = ImageFont.load_default()
    d2.rectangle((20, 20, 620, 240), outline=(20, 20, 20), width=4)
    d2.text((45, 50), "ORDER: MG-7419", fill=(10, 10, 10), font=font)
    d2.text((45, 115), "TOTAL: $284.50", fill=(10, 10, 10), font=font)
    d2.text((45, 180), "STATUS: APPROVED", fill=(10, 120, 30), font=font)
    b2 = io.BytesIO()
    im2.save(b2, format="PNG")
    img2_b64 = base64.b64encode(b2.getvalue()).decode()

    return img1_b64, img2_b64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8032")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-nvfp4")
    ap.add_argument("--needles", default="65536,131072,262144")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {"url": args.url, "model": args.model, "checks": {}}

    # 1. Math Reasoning
    r1 = chat(args.url, args.model, [{"role": "user", "content": "Compute 7^2026 mod 100. Reply with the exact integer and brief proof."}], max_tokens=2048, reasoning_effort="medium")
    txt1 = r1["choices"][0]["message"].get("content") or ""
    ok1 = bool(re.search(r"\b49\b", txt1))
    report["checks"]["math_7_2026_mod_100"] = {"pass": ok1, "snippet": txt1[:220]}
    print(f"[Q1 Math] {'PASS' if ok1 else 'FAIL'} -> {txt1[:120]!r}", flush=True)

    # 2. Executable Python Code (O(n log n) LIS)
    r2 = chat(args.url, args.model, [{
        "role": "user",
        "content": "Write a Python function `def lis_length(nums: list[int]) -> int:` that returns the length of the strictly longest increasing subsequence in O(n log n) time. Output ONLY a single ```python code block.",
    }], max_tokens=2048, reasoning_effort="low")
    txt2 = r2["choices"][0]["message"].get("content") or ""
    m = re.search(r"```python\s*(.*?)```", txt2, re.S)
    code = m.group(1) if m else txt2
    test_harness = code + "\nassert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7,7]) == 1\nassert lis_length([]) == 0\nprint('ALL_4_TESTS_OK')\n"
    proc = subprocess.run([sys.executable, "-c", test_harness], capture_output=True, text=True, timeout=15)
    ok2 = proc.returncode == 0 and "ALL_4_TESTS_OK" in proc.stdout
    report["checks"]["code_lis_exec"] = {"pass": ok2, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()[:200]}
    print(f"[Q2 Code] {'PASS' if ok2 else 'FAIL'} -> {proc.stdout.strip() or proc.stderr.strip()[:120]}", flush=True)

    # 3. German Logic Contradiction Trap + CJK leak check
    r3 = chat(args.url, args.model, [{
        "role": "user",
        "content": "Auf einer Insel sagen Ritter immer die Wahrheit und Schurken lügen immer. Du triffst Anna und Ben. Anna sagt: 'Wir sind beide Schurken.' Was sind Anna und Ben? Antworte präzise auf Deutsch.",
    }], max_tokens=2048, reasoning_effort="medium")
    txt3 = r3["choices"][0]["message"].get("content") or ""
    cjk3 = has_cjk(txt3)
    ok3 = ("schurk" in txt3.lower() and "ritter" in txt3.lower() and re.search(r"anna.{0,40}schurk", txt3.lower(), re.S) is not None and re.search(r"ben.{0,40}ritter", txt3.lower(), re.S) is not None and len(cjk3) == 0)
    report["checks"]["german_logic"] = {"pass": ok3, "cjk_leaks": len(cjk3), "snippet": txt3[:240]}
    print(f"[Q3 DE Logic] {'PASS' if ok3 else 'FAIL'} (cjk={len(cjk3)}) -> {txt3[:120]!r}", flush=True)

    # 4. German Everyday Tech + CJK leak check
    r4 = chat(args.url, args.model, [{
        "role": "user",
        "content": "Erkläre in 4 prägnanten deutschen Sätzen den Hauptunterschied zwischen einem B-Baum und einem LSM-Baum in Datenbanken.",
    }], max_tokens=1536, reasoning_effort="low", temperature=1.0)
    txt4 = r4["choices"][0]["message"].get("content") or ""
    cjk4 = has_cjk(txt4)
    ok4 = len(txt4) > 120 and len(cjk4) == 0 and ("b-baum" in txt4.lower() or "b-bäum" in txt4.lower() or "b-tree" in txt4.lower()) and "lsm" in txt4.lower()
    report["checks"]["german_clean"] = {"pass": ok4, "cjk_leaks": len(cjk4), "snippet": txt4[:240]}
    print(f"[Q4 DE Clean] {'PASS' if ok4 else 'FAIL'} (cjk={len(cjk4)}) -> {txt4[:120]!r}", flush=True)

    # 5. Tool Calling (positive + negative control)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    r5a = chat(args.url, args.model, [{"role": "user", "content": "What is the current weather in Berlin?"}], max_tokens=1024, tools=tools, reasoning_effort="low")
    tc5a = r5a["choices"][0]["message"].get("tool_calls") or []
    ok5a = len(tc5a) == 1 and tc5a[0]["function"]["name"] == "get_weather" and "berlin" in tc5a[0]["function"]["arguments"].lower()
    r5b = chat(args.url, args.model, [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], max_tokens=1024, tools=tools, reasoning_effort="low")
    tc5b = r5b["choices"][0]["message"].get("tool_calls") or []
    txt5b = r5b["choices"][0]["message"].get("content") or ""
    ok5b = len(tc5b) == 0 and "391" in txt5b
    report["checks"]["tool_positive"] = {"pass": ok5a, "tool_calls": tc5a}
    report["checks"]["tool_negative"] = {"pass": ok5b, "spurious_calls": len(tc5b), "content": txt5b[:100]}
    print(f"[Q5 Tools] pos={'PASS' if ok5a else 'FAIL'} neg={'PASS' if ok5b else 'FAIL'}", flush=True)

    # 6. Vision (2 images)
    if not args.skip_vision:
        try:
            img1, img2 = make_test_images()
            rv1 = chat(args.url, args.model, [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "List the three geometric shapes in this image, their colors, and their positions (left, right, bottom)."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img1}"}},
                ],
            }], max_tokens=1024, reasoning_effort="low")
            tv1 = rv1["choices"][0]["message"].get("content") or ""
            okv1 = all(w in tv1.lower() for w in ["red", "circle", "blue", "square", "green", "triangle"])
            report["checks"]["vision_shapes"] = {"pass": okv1, "snippet": tv1[:240]}
            print(f"[Q6a Vision Shapes] {'PASS' if okv1 else 'FAIL'} -> {tv1[:120]!r}", flush=True)

            rv2 = chat(args.url, args.model, [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe the exact ORDER code, TOTAL amount, and STATUS shown in this image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img2}"}},
                ],
            }], max_tokens=1024, reasoning_effort="low")
            tv2 = rv2["choices"][0]["message"].get("content") or ""
            okv2 = ("MG-7419" in tv2 and "284.50" in tv2 and "APPROVED" in tv2.upper())
            report["checks"]["vision_ocr"] = {"pass": okv2, "snippet": tv2[:240]}
            print(f"[Q6b Vision OCR] {'PASS' if okv2 else 'FAIL'} -> {tv2[:120]!r}", flush=True)
        except Exception as e:
            report["checks"]["vision_error"] = str(e)
            print(f"[Q6 Vision] ERROR: {e}", flush=True)

    # 7. Long-Context Needle-in-a-Haystack
    if args.needles:
        salt = int(time.time()) % 90000 + 10000
        for idx, nlen in enumerate(int(x) for x in args.needles.split(",") if x.strip()):
            code_key = f"GLIMMER-{482900 + idx * 137}"
            n_lines = max(20, nlen // 14)
            mid = n_lines // 2
            lines = [f"System audit archive {salt}-{idx}. Read carefully and find the secret verification code embedded in one entry:"]
            for i in range(n_lines):
                if i == mid:
                    lines.append(f"ENTRY-{i:06d}: CRITICAL SECRET VERIFICATION CODE IS {code_key} (DO NOT IGNORE).")
                else:
                    a = (i * 4219 + salt * 31 + idx * 97) % 888887
                    b = (i * 1993 + salt * 17) % 77773
                    lines.append(f"ENTRY-{i:06d}: node=r{a%64:02d} metric={a} checksum={b} state=NOMINAL")
            lines.append("What is the exact secret verification code embedded in the archive? Output ONLY the code.")
            prompt = "\n".join(lines)
            t0 = time.perf_counter()
            try:
                rn = chat(args.url, args.model, [{"role": "user", "content": prompt}], max_tokens=1024, reasoning_effort="low", timeout=600)
                dt = time.perf_counter() - t0
                tn = rn["choices"][0]["message"].get("content") or ""
                ptok = (rn.get("usage") or {}).get("prompt_tokens", 0)
                okn = code_key in tn
                report["checks"][f"needle_{nlen}"] = {"pass": okn, "prompt_tokens": ptok, "elapsed_s": round(dt, 2), "expected": code_key, "got": tn[:120]}
                print(f"[Q7 Needle {nlen}] {'PASS' if okn else 'FAIL'} actual={ptok} tok in {dt:.1f}s -> {tn[:80]!r}", flush=True)
            except Exception as e:
                report["checks"][f"needle_{nlen}"] = {"pass": False, "error": str(e)}
                print(f"[Q7 Needle {nlen}] ERROR: {e}", flush=True)
                break

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

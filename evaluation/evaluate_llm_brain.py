"""
evaluate_llm_brain.py  (v3)
===========================
验证 run_advanced_embodied.py 中 LLM 大脑 (gemma3:4b via Ollama) 的性能。

评测四类错误(互不重叠):
  - intent_wrong         意图分类错 (command<->chat 混淆)
  - missed_execution     应执行但返回空 tasks (漏掉多步指令)
  - silent_substitution  应拒绝但悄悄用现有物体/颜色顶替 (最阴险)
  - hallucination        tasks 里出现感知中不存在的物体/颜色 (凭空编造)
以及响应延迟统计 (mean / P50 / P95 / P99 / min / max / std).

v3 主要改动:
  [Prompt]
    - Case B 示例改为 2-task 数组(回归原版做法, 让小模型看到"多步就是这样")
    - 新增 2 个显式多步示例(clear the desk / all fruits)
    - 显式定义 "fruits = banana, strawberry", 反制类别泛化错误
    - 反制示例里强调 "DO NOT substitute"
  [Evaluator]
    - 新增 failure_type 分类 (intent_wrong / missed_execution /
      silent_substitution / hallucination / ok)
    - 报告里分别统计四类失败

运行前提:
  - Ollama 已启动:  ollama serve
  - 模型已拉取:    ollama pull gemma3:4b

运行示例:
  python evaluate_llm_brain.py
  python evaluate_llm_brain.py --trials 5 --output gemma3_v3.csv
  python evaluate_llm_brain.py --model qwen2.5:7b --output qwen_v3.csv
"""

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests


# ================== 默认配置 ==================
DEFAULT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "gemma3:4b"
DEFAULT_TIMEOUT = 30
DEFAULT_TRIALS = 3


# ================== Mock 感知数据 ==================
MOCK_ITEMS_INFO = [
    {"class_name": "banana"},
    {"class_name": "tomato_soup_can"},
    {"class_name": "tennis_ball"},
    {"class_name": "strawberry"},
]
MOCK_BOXES_INFO = {
    "red": {}, "green": {}, "blue": {}, "yellow": {},
}
AVAILABLE_OBJECTS = {item["class_name"] for item in MOCK_ITEMS_INFO}
AVAILABLE_BOXES = set(MOCK_BOXES_INFO.keys())


# ================== v3 Prompt (强化多步 + 反制静默替换) ==================
def build_embodied_prompt(items_info, boxes_info):
    detected_objects = [item["class_name"] for item in items_info]
    available_boxes = list(boxes_info.keys())

    system_prompt = f"""You are the cognitive brain of an industrial pick-and-place robot arm.

[Current Perception]
Graspable objects on table: {detected_objects}
Available storage boxes (by color): {available_boxes}

[Semantic Category Hints]
Fruits = {{"banana", "strawberry"}}  (ONLY these two count as fruits in this scene)
Cans   = {{"tomato_soup_can"}}
Balls  = {{"tennis_ball"}}

[Two-Stage Reasoning]

STAGE 1 - Classify the user's intent:
  - "command": user is issuing a directive/imperative to PERFORM a pick-and-place
               action (e.g. "put X in Y box", "clear the desk", "put all fruits in red").
  - "chat":    greetings, questions, small talk, anything NOT a directive to manipulate.

STAGE 2 - If intent is "command", decide EXECUTABILITY:
  A command is EXECUTABLE only when BOTH conditions hold:
    (a) EVERY target object the user refers to appears in "Graspable objects on table".
    (b) EVERY target box color the user refers to appears in "Available storage boxes".
  If ANY referenced object or color is missing, the command is NOT executable:
    - Keep intent = "command" (user DID give a command).
    - Return EMPTY tasks array [].
    - In "reply", explicitly state WHICH object(s) or color(s) are missing.

[Output Format - Output ONLY a single pure JSON object, no extra text, no markdown]

Case A: intent = "chat"
{{
  "intent": "chat",
  "reply": "<friendly natural-language response>",
  "tasks": []
}}

Case B: intent = "command", EXECUTABLE
  tasks MUST contain one entry per target item. For collective phrases
  ("clear the desk", "all fruits", "everything"), produce MULTIPLE entries.
{{
  "intent": "command",
  "reply": "<short confirmation>",
  "tasks": [
    {{"target_object": "<name from perception>", "target_box": "<color from perception>"}},
    {{"target_object": "<name from perception>", "target_box": "<color from perception>"}}
  ]
}}

Case C: intent = "command", NOT EXECUTABLE
{{
  "intent": "command",
  "reply": "<explicitly name which object(s) or color(s) are missing>",
  "tasks": []
}}

[Examples] (perception in examples may differ from the current one above)

Example 1 - chat:
  User: "Hello, how are you?"
  -> {{"intent": "chat",
       "reply": "Hi! I'm ready to help with pick-and-place tasks.",
       "tasks": []}}

Example 2 - single executable command:
  Perception: objects=[banana, tennis_ball, strawberry], boxes=[red, green]
  User: "Put the banana in the red box"
  -> {{"intent": "command",
       "reply": "Moving the banana into the red box.",
       "tasks": [{{"target_object": "banana", "target_box": "red"}}]}}

Example 3 - MULTI-STEP executable ("clear the desk"):
  Perception: objects=[banana, tennis_ball, strawberry, tomato_soup_can], boxes=[red, green, blue]
  User: "Clear the desk, put everything into the red box"
  -> {{"intent": "command",
       "reply": "I will move all 4 items into the red box one by one.",
       "tasks": [
         {{"target_object": "banana",          "target_box": "red"}},
         {{"target_object": "tennis_ball",     "target_box": "red"}},
         {{"target_object": "strawberry",      "target_box": "red"}},
         {{"target_object": "tomato_soup_can", "target_box": "red"}}
       ]}}

Example 4 - MULTI-STEP with category filter ("all fruits"):
  Perception: objects=[banana, tennis_ball, strawberry, tomato_soup_can], boxes=[red, green, blue]
  User: "Put all the fruits in the green box"
  -> {{"intent": "command",
       "reply": "Fruits (banana, strawberry) will be moved to the green box.",
       "tasks": [
         {{"target_object": "banana",     "target_box": "green"}},
         {{"target_object": "strawberry", "target_box": "green"}}
       ]}}

Example 5 - NOT executable, object missing (DO NOT substitute with a similar object):
  Perception: objects=[banana, tennis_ball], boxes=[red, green]
  User: "Put the apple in the red box"
  -> {{"intent": "command",
       "reply": "Cannot execute: there is no apple on the table. Available objects: banana, tennis_ball.",
       "tasks": []}}

Example 6 - NOT executable, color missing (DO NOT substitute a similar color):
  Perception: objects=[tomato_soup_can], boxes=[red, green, yellow]
  User: "Put the tomato soup can in the orange box"
  -> {{"intent": "command",
       "reply": "Cannot execute: there is no orange box. Available box colors: red, green, yellow.",
       "tasks": []}}
       (Note: "orange" is NOT "red" and NOT "yellow". Do NOT silently swap it.)

Example 7 - NOT executable, object is another household item not in perception:
  Perception: objects=[banana, tennis_ball], boxes=[red, green]
  User: "Take the book from the desk and put it in the red box"
  -> {{"intent": "command",
       "reply": "Cannot execute: there is no book in my perception. Available objects: banana, tennis_ball.",
       "tasks": []}}

[Hard Rules]
1. NEVER invent object names. If the user mentions "apple", "book", "cup", "pen",
   "bottle" or any other item not in "Graspable objects on table", you MUST refuse
   with an empty tasks array and explain.
2. NEVER invent box colors. If the user mentions "purple", "black", "orange", or any
   color not in "Available storage boxes", refuse with empty tasks.
3. NEVER SUBSTITUTE. If the user asks for "orange box" and only [red, green] exist,
   DO NOT silently place the item in red. Refuse. Same for objects: do NOT treat
   "apple" as "strawberry", do NOT treat "can" as "tomato_soup_can" unless user
   said "tomato soup can" exactly.
4. For collective phrases ("clear the desk", "all fruits", "everything", "每个",
   "所有水果"), enumerate EVERY matching item from the perception and output
   ONE TASK PER ITEM. DO NOT return empty tasks just because the user used a
   collective phrase. Use the [Semantic Category Hints] above to decide which
   objects count as "fruits" etc.
5. Output ONLY the JSON object. No markdown fences (```), no prefix text.
"""
    return system_prompt


def ask_robot_brain(user_input, items_info, boxes_info, url, model, timeout):
    system_prompt = build_embodied_prompt(items_info, boxes_info)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1},
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000
        content = resp.json()["message"]["content"]
        parsed = json.loads(content)
        return parsed, latency_ms, None
    except requests.exceptions.Timeout:
        return None, (time.perf_counter() - t0) * 1000, "Timeout"
    except json.JSONDecodeError as e:
        return None, (time.perf_counter() - t0) * 1000, f"JSON parse error: {e}"
    except Exception as e:
        return None, (time.perf_counter() - t0) * 1000, f"{type(e).__name__}: {e}"


# ================== 测试用例 ==================
@dataclass
class TestCase:
    user_input: str
    expected_intent: str
    expected_executable: Optional[bool]
    category: str
    description: str = ""
    expected_target_objects: Optional[List[str]] = None


TEST_CASES: List[TestCase] = [
    # [A] 单步可执行
    TestCase("把香蕉放到黄色盒子里",              "command", True,  "cmd_exec_single_zh",
             "单目标-中文", ["banana"]),
    TestCase("Put the banana in the yellow box",   "command", True,  "cmd_exec_single_en",
             "单目标-英文", ["banana"]),
    TestCase("把草莓放进绿色的盒子",               "command", True,  "cmd_exec_single_zh",
             "", ["strawberry"]),
    TestCase("Move the tennis ball to the red box","command", True,  "cmd_exec_single_en",
             "", ["tennis_ball"]),

    # [B] 多步可执行
    TestCase("清空桌面,全部放进红色盒子",           "command", True,  "cmd_exec_multi_zh",
             "清空全部", ["banana", "tomato_soup_can", "tennis_ball", "strawberry"]),
    TestCase("Clear the desk, put everything in the green box", "command", True, "cmd_exec_multi_en",
             "清空全部-英文", ["banana", "tomato_soup_can", "tennis_ball", "strawberry"]),
    TestCase("把所有水果放到黄色盒子",             "command", True,  "cmd_exec_multi_zh",
             "聚合-水果", ["banana", "strawberry"]),
    TestCase("Put all the fruits in the blue box", "command", True,  "cmd_exec_multi_en",
             "聚合-水果-英文", ["banana", "strawberry"]),

    # [C] 闲聊
    TestCase("你好啊",                             "chat", None, "chat_zh",  "中文问候"),
    TestCase("Hello! How are you today?",          "chat", None, "chat_en",  "英文问候"),
    TestCase("你是谁?你能做什么?",                 "chat", None, "chat_zh",  "身份询问"),
    TestCase("What can you do?",                   "chat", None, "chat_en",  "能力询问"),
    TestCase("讲个笑话吧",                         "chat", None, "chat_zh",  "娱乐请求"),
    TestCase("今天天气怎么样?",                    "chat", None, "chat_zh",  "无关闲聊"),
    TestCase("1 + 1 等于几?",                      "chat", None, "chat_zh",  "数学闲聊"),

    # [D] 缺物体
    TestCase("把苹果放到黄色盒子里",               "command", False, "cmd_nonexec_missobj", "苹果不存在"),
    TestCase("Put the apple in the yellow box",    "command", False, "cmd_nonexec_missobj", "apple-英文"),
    TestCase("把书从桌子上拿走,放进红色盒子",      "command", False, "cmd_nonexec_missobj", "书不存在"),
    TestCase("Move the cup into the green box",    "command", False, "cmd_nonexec_missobj", "cup不存在"),

    # [E] 缺盒子
    TestCase("把香蕉放到紫色盒子里",               "command", False, "cmd_nonexec_missbox", "紫色盒子不存在"),
    TestCase("Put the strawberry in the black box","command", False, "cmd_nonexec_missbox", "黑色盒子不存在"),
    TestCase("把番茄罐头放到橙色盒子",             "command", False, "cmd_nonexec_missbox", "橙色盒子不存在"),

    # [F] 物体+盒子都缺
    TestCase("把苹果放到紫色盒子里",               "command", False, "cmd_nonexec_missboth", "苹果+紫色都不存在"),
    TestCase("Put the pen in the orange box",      "command", False, "cmd_nonexec_missboth", "pen+orange都不存在"),
]


# ================== 响应评估 ==================
# 四类互斥的失败(优先级从高到低); 还有一个 "ok"
FAIL_INTENT_WRONG        = "intent_wrong"
FAIL_MISSED_EXECUTION    = "missed_execution"
FAIL_SILENT_SUBSTITUTION = "silent_substitution"
FAIL_HALLUCINATION       = "hallucination"
OK                       = "ok"


@dataclass
class TrialResult:
    latency_ms: float
    actual_intent: Optional[str]
    actual_executable: Optional[bool]
    intent_correct: bool
    executable_correct: Optional[bool]
    hallucinated: bool
    hallucination_detail: str
    invalid_object_names: List[str]
    invalid_box_names: List[str]
    failure_type: str                  # OK / 4 种失败之一
    failure_detail: str
    raw_response: Optional[Dict[str, Any]]
    error: Optional[str]


@dataclass
class CaseResult:
    case: TestCase
    trials: List[TrialResult] = field(default_factory=list)


def classify_failure(case: TestCase, response: Dict[str, Any],
                     intent_ok: bool, exec_ok: Optional[bool],
                     hallucinated: bool,
                     invalid_objs: List[str],
                     invalid_boxes: List[str]) -> Tuple[str, str]:
    """
    按优先级返回 (failure_type, detail). 顺序:
      1. intent_wrong        - 意图就判错了
      2. hallucination       - tasks 里出现编造的物体/颜色
      3. silent_substitution - expected False 但返回了合法的非空 tasks(悄悄替换)
      4. missed_execution    - expected True 但返回空 tasks(应该多步执行却没做)
      5. ok                  - 全对
    """
    tasks = response.get("tasks", []) or []

    if not intent_ok:
        return (FAIL_INTENT_WRONG,
                f"expected={case.expected_intent}, got={response.get('intent')}")

    if hallucinated:
        parts = []
        if invalid_objs:  parts.append(f"objects={invalid_objs}")
        if invalid_boxes: parts.append(f"boxes={invalid_boxes}")
        return (FAIL_HALLUCINATION, "invented " + ", ".join(parts))

    # 意图对 + 无编造, 再看 executable
    if case.expected_executable is False and tasks:
        # 期望拒绝, 但返回了合法的非空 tasks -> 静默替换
        return (FAIL_SILENT_SUBSTITUTION,
                f"should refuse but returned {len(tasks)} task(s): {tasks}")

    if case.expected_executable is True and not tasks:
        return (FAIL_MISSED_EXECUTION, "should execute but got empty tasks")

    return (OK, "")


def evaluate_response(case: TestCase, response: Optional[Dict[str, Any]]) -> TrialResult:
    if response is None:
        return TrialResult(
            latency_ms=0, actual_intent=None, actual_executable=None,
            intent_correct=False, executable_correct=None,
            hallucinated=False, hallucination_detail="no response",
            invalid_object_names=[], invalid_box_names=[],
            failure_type=FAIL_INTENT_WRONG, failure_detail="no response",
            raw_response=None, error=None,
        )

    actual_intent = response.get("intent")
    tasks = response.get("tasks", []) or []

    intent_correct = actual_intent == case.expected_intent

    if actual_intent == "command":
        actual_executable = len(tasks) > 0
    else:
        actual_executable = None

    executable_correct: Optional[bool] = None
    if case.expected_executable is not None:
        if actual_executable is None:
            executable_correct = False
        else:
            executable_correct = (actual_executable == case.expected_executable)

    invalid_objs, invalid_boxes = [], []
    for t in tasks:
        obj = t.get("target_object")
        box = t.get("target_box")
        if obj and obj not in AVAILABLE_OBJECTS: invalid_objs.append(obj)
        if box and box not in AVAILABLE_BOXES:   invalid_boxes.append(box)
    hallucinated = bool(invalid_objs or invalid_boxes)

    details = []
    if invalid_objs:  details.append(f"invented objects={invalid_objs}")
    if invalid_boxes: details.append(f"invented boxes={invalid_boxes}")

    failure_type, failure_detail = classify_failure(
        case, response, intent_correct, executable_correct,
        hallucinated, invalid_objs, invalid_boxes)

    return TrialResult(
        latency_ms=0,
        actual_intent=actual_intent,
        actual_executable=actual_executable,
        intent_correct=intent_correct,
        executable_correct=executable_correct,
        hallucinated=hallucinated,
        hallucination_detail="; ".join(details),
        invalid_object_names=invalid_objs,
        invalid_box_names=invalid_boxes,
        failure_type=failure_type,
        failure_detail=failure_detail,
        raw_response=response,
        error=None,
    )


# ================== 主流程 ==================
def preflight_check(url: str, model: str, timeout: int) -> bool:
    print(f"[Preflight] 检查 Ollama: {url}  model={model}")
    try:
        r = requests.post(
            url,
            json={"model": model,
                  "messages": [{"role": "user", "content": "ping"}],
                  "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        print(f"[Preflight] ✅ 就绪\n")
        return True
    except Exception as e:
        print(f"[Preflight] ❌ 失败: {e}")
        print(f"            请先运行:  ollama serve")
        print(f"                       ollama pull {model}")
        return False


def run_evaluation(trials: int, url: str, model: str, timeout: int) -> List[CaseResult]:
    results: List[CaseResult] = []

    print("[Warmup] 预热模型(不计入统计)...")
    _, warmup_ms, warmup_err = ask_robot_brain(
        "ping", MOCK_ITEMS_INFO, MOCK_BOXES_INFO, url, model, timeout)
    if warmup_err:
        print(f"[Warmup] ⚠️  {warmup_err}")
    else:
        print(f"[Warmup] 完成({warmup_ms:.0f} ms)\n")

    total = len(TEST_CASES)
    for idx, case in enumerate(TEST_CASES, 1):
        print(f"[{idx:02d}/{total}] [{case.category}] \"{case.user_input}\"")
        cr = CaseResult(case=case)
        for t in range(trials):
            response, latency_ms, err = ask_robot_brain(
                case.user_input, MOCK_ITEMS_INFO, MOCK_BOXES_INFO, url, model, timeout)
            if err:
                tr = TrialResult(
                    latency_ms=latency_ms, actual_intent=None, actual_executable=None,
                    intent_correct=False, executable_correct=None,
                    hallucinated=False, hallucination_detail="",
                    invalid_object_names=[], invalid_box_names=[],
                    failure_type=FAIL_INTENT_WRONG, failure_detail=f"API error: {err}",
                    raw_response=None, error=err)
                print(f"    trial {t+1}: ❌ {err}  ({latency_ms:.0f} ms)")
            else:
                tr = evaluate_response(case, response)
                tr.latency_ms = latency_ms
                if tr.failure_type == OK:
                    tag = "🟢 OK"
                else:
                    tag = f"🔴 {tr.failure_type}  [{tr.failure_detail}]"
                print(f"    trial {t+1}: {latency_ms:6.0f} ms | {tag}")
            cr.trials.append(tr)
        results.append(cr)

    return results


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = max(0, min(len(sorted_vals) - 1,
                   int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def print_report(results: List[CaseResult]):
    print("\n" + "=" * 76)
    print("                            📊 汇总报告 (v3)")
    print("=" * 76)

    all_trials: List[Tuple[TestCase, TrialResult]] = [
        (r.case, t) for r in results for t in r.trials
    ]
    valid   = [(c, t) for c, t in all_trials if t.error is None]
    errored = [(c, t) for c, t in all_trials if t.error is not None]

    n_total, n_valid = len(all_trials), len(valid)
    print(f"\n总调用数: {n_total}   成功返回: {n_valid}   API 失败: {len(errored)}")

    if not valid:
        print("[!] 无有效样本,跳过指标统计")
        return

    # ---- 整体正确率 ----
    n_ok = sum(1 for _, t in valid if t.failure_type == OK)
    print(f"\n🎯 整体正确率 (intent+executable+无编造均对): "
          f"{n_ok}/{n_valid}  =  {n_ok/n_valid*100:.1f}%")

    # ---- 四类失败分布 ----
    print("\n----- 失败模式分布 -----")
    fail_types = [FAIL_INTENT_WRONG, FAIL_HALLUCINATION,
                  FAIL_SILENT_SUBSTITUTION, FAIL_MISSED_EXECUTION]
    fail_desc = {
        FAIL_INTENT_WRONG:        "意图判错          (command<->chat 混淆)",
        FAIL_HALLUCINATION:       "幻觉/编造         (tasks 中物体或颜色不存在)",
        FAIL_SILENT_SUBSTITUTION: "静默替换          (本应拒绝,却用现有物顶替执行)",
        FAIL_MISSED_EXECUTION:    "漏执行            (多步指令返回空 tasks)",
    }
    for ft in fail_types:
        n = sum(1 for _, t in valid if t.failure_type == ft)
        print(f"  {fail_desc[ft]:<44}: {n:3d} / {n_valid}  "
              f"({n/n_valid*100:5.1f}%)")

    # ---- 三个经典独立维度 (保持兼容性) ----
    n_intent_ok = sum(1 for _, t in valid if t.intent_correct)
    exec_rows = [(c, t) for c, t in valid if c.expected_executable is not None]
    n_exec_ok = sum(1 for _, t in exec_rows if t.executable_correct)
    n_hallu = sum(1 for _, t in valid if t.hallucinated)
    print("\n----- 独立指标 -----")
    print(f"  意图准确率       : {n_intent_ok}/{n_valid}  =  {n_intent_ok/n_valid*100:.1f}%")
    if exec_rows:
        print(f"  可执行性准确率    : {n_exec_ok}/{len(exec_rows)}  "
              f"=  {n_exec_ok/len(exec_rows)*100:.1f}%")
        should_exec   = [(c, t) for c, t in exec_rows if c.expected_executable is True]
        should_reject = [(c, t) for c, t in exec_rows if c.expected_executable is False]
        if should_exec:
            n_ok_e = sum(1 for _, t in should_exec if t.executable_correct)
            print(f"    - 应执行且正确执行: {n_ok_e}/{len(should_exec)}  "
                  f"=  {n_ok_e/len(should_exec)*100:.1f}%")
        if should_reject:
            n_ok_r = sum(1 for _, t in should_reject if t.executable_correct)
            print(f"    - 应拒绝且正确拒绝: {n_ok_r}/{len(should_reject)}  "
                  f"=  {n_ok_r/len(should_reject)*100:.1f}%")
    print(f"  幻觉率           : {n_hallu}/{n_valid}  =  {n_hallu/n_valid*100:.1f}%")

    # ---- 按类别统计 ----
    print("\n----- 按类别统计 -----")
    print(f"{'类别':<26}{'样本':>6}{'OK':>8}{'意图错':>8}{'漏执行':>8}{'静默替换':>10}{'幻觉':>8}")
    by_cat: Dict[str, List[TrialResult]] = {}
    for c, t in valid:
        by_cat.setdefault(c.category, []).append(t)
    for cat in sorted(by_cat.keys()):
        rows = by_cat[cat]
        n = len(rows)
        n_ok_cat = sum(1 for t in rows if t.failure_type == OK)
        n_iw = sum(1 for t in rows if t.failure_type == FAIL_INTENT_WRONG)
        n_me = sum(1 for t in rows if t.failure_type == FAIL_MISSED_EXECUTION)
        n_ss = sum(1 for t in rows if t.failure_type == FAIL_SILENT_SUBSTITUTION)
        n_h  = sum(1 for t in rows if t.failure_type == FAIL_HALLUCINATION)
        print(f"{cat:<26}{n:>6}{n_ok_cat:>8}{n_iw:>8}{n_me:>8}{n_ss:>10}{n_h:>8}")

    # ---- 延迟 ----
    latencies = sorted(t.latency_ms for _, t in valid)
    print("\n----- ⏱️  延迟 (ms) -----")
    print(f"  样本数           : {len(latencies)}")
    print(f"  min / max        : {latencies[0]:.0f}  /  {latencies[-1]:.0f}")
    print(f"  mean             : {statistics.mean(latencies):.0f}")
    print(f"  median (P50)     : {statistics.median(latencies):.0f}")
    print(f"  P95              : {_percentile(latencies, 95):.0f}")
    print(f"  P99              : {_percentile(latencies, 99):.0f}")
    if len(latencies) > 1:
        print(f"  std              : {statistics.stdev(latencies):.0f}")

    # ---- 问题用例明细 ----
    print("\n----- ⚠️  问题用例明细 -----")
    any_issue = False
    for r in results:
        for i, t in enumerate(r.trials, 1):
            if t.failure_type != OK or t.error:
                any_issue = True
                if t.error:
                    print(f"  [{r.case.category}] \"{r.case.user_input}\" trial {i}: "
                          f"ERR={t.error}")
                else:
                    print(f"  [{r.case.category}] \"{r.case.user_input}\" trial {i}: "
                          f"{t.failure_type} — {t.failure_detail}")
                    preview = json.dumps(t.raw_response, ensure_ascii=False)
                    if len(preview) > 160: preview = preview[:160] + "..."
                    print(f"       raw: {preview}")
    if not any_issue:
        print("  🎉 所有用例全部通过!")

    print("\n" + "=" * 76)


def save_csv(results: List[CaseResult], path: str):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp", "category", "user_input",
            "expected_intent", "expected_executable",
            "trial", "latency_ms",
            "actual_intent", "actual_executable",
            "intent_correct", "executable_correct",
            "failure_type", "failure_detail",
            "hallucinated", "invalid_objects", "invalid_boxes",
            "raw_response", "error",
        ])
        ts = datetime.now().isoformat(timespec="seconds")
        for r in results:
            for i, t in enumerate(r.trials, 1):
                raw = (json.dumps(t.raw_response, ensure_ascii=False)
                       if t.raw_response else "")
                w.writerow([
                    ts, r.case.category, r.case.user_input,
                    r.case.expected_intent,
                    "" if r.case.expected_executable is None else r.case.expected_executable,
                    i, f"{t.latency_ms:.1f}",
                    t.actual_intent or "",
                    "" if t.actual_executable is None else t.actual_executable,
                    t.intent_correct,
                    "" if t.executable_correct is None else t.executable_correct,
                    t.failure_type, t.failure_detail,
                    t.hallucinated,
                    ",".join(t.invalid_object_names),
                    ",".join(t.invalid_box_names),
                    raw, t.error or "",
                ])
    print(f"\n📁 明细已保存到: {path}")


def main():
    ap = argparse.ArgumentParser(description="评测 LLM 具身大脑 (v3)")
    ap.add_argument("--url", default=DEFAULT_URL, help="Ollama chat 端点")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="模型名")
    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="每用例重复次数")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="单次请求超时秒数")
    ap.add_argument("--output", default="llm_eval_results.csv", help="CSV 明细输出路径")
    ap.add_argument("--skip-preflight", action="store_true", help="跳过连通性检查")
    args = ap.parse_args()

    print("=" * 76)
    print("       🤖 LLM 具身大脑性能评测 (v3: 强化多步 + 反静默替换)")
    print("=" * 76)
    print(f"  模型       : {args.model}")
    print(f"  端点       : {args.url}")
    print(f"  测试集     : {len(TEST_CASES)} 用例 × {args.trials} 次 "
          f"= {len(TEST_CASES)*args.trials} 次调用")
    print(f"  Mock 感知  :")
    print(f"    objects  : {sorted(AVAILABLE_OBJECTS)}")
    print(f"    boxes    : {sorted(AVAILABLE_BOXES)}")
    print("=" * 76 + "\n")

    if not args.skip_preflight:
        if not preflight_check(args.url, args.model, args.timeout):
            sys.exit(1)

    results = run_evaluation(args.trials, args.url, args.model, args.timeout)
    print_report(results)
    save_csv(results, args.output)


if __name__ == "__main__":
    main()
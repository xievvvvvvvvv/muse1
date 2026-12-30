"""学习版 harness 核心：agent 工具循环 + 轻核查（v4 verify_only 候选）。

2026-12-29 Kaggle v4 消融（Qwen2.5-7B，8 题 x2 重复）：
verify_only（minimal 提示词、无声明协议、清单=题目提取-输入白名单、
内容校验+可执行补做反馈）齐全 31/32、有效 29/32、补做 3 轮，
优于 minimal 28/32、28/32 与 v3 声明版 26/32、25/32、补做 14 轮。
结论：拖累强模型的是声明协议，不是核查本身。本候选据此去掉
DELIVERABLE 声明要求与开工提醒，只保留轻核查；上下文压缩保留
（v4 的 verify_only 未测压缩，保留是为长任务不爆上下文，属未测项，
披露时须注明）。运行中出现过 CUDA OOM 提示，个别行影响不明。

保留的机制：
- A 轻核查：模型自报完成时，harness 按题目提取清单（扣输入白名单）
  逐个 test -s + 按扩展名内容校验；缺失/无效点名反馈可执行补做，
  上限 2 轮；到上限如实报告；临近超时跳过核查保总结。
  清单提取为空时退化为 minimal 行为（不核查），不会更差；
  代价是题目没写明绝对路径的交付物查不到（漏报=minimal），
  提取误报靠输入白名单缓解但不能根除。
- C 上下文压缩：超阈值保留系统提示/题目/最近若干条，中间轮次
  规则提取结构化摘要（步骤、带单位数值、文件、理由、未决问题），
  零模型调用、数值逐字摘录。核查清单在 harness 变量里，
  压缩不影响核查。

与模型/容器解耦：可用假 session / 假模型 mock 测试；接入真实
评测时换 model_call 与 session 即可。

session 接口（与 taskbridge.Session 对齐的子集）：
  session.instruction: str
  session.workdir: str
  session.time_left() -> float|None
  await session.exec(cmd) -> {"exit_code": int, "output": str}
  await session.read_file(path) -> bytes
  await session.write_file(path, content) -> int
  await session.log(msg)

model_call 接口：
  await model_call(messages) -> {"content": str|None,
                                 "tool_calls": [{"id": str,
                                                 "function": {"name": str,
                                                              "arguments": str}}]}
"""

import json
import re
import shlex

# 补做轮次上限：模型补不出来时不能无限循环烧时间/token。
# 阶段1笔记定的 2 轮：第一轮修明显遗漏，第二轮修补做时新引入的问题，
# 再多通常是模型能力问题而非遗漏，继续耗下去性价比低。
MAX_REPAIR_ROUNDS = 2

# 剩余时间低于此值时不再核查/补做，直接交卷：
# 时间耗尽后评测方只给很短窗口发总结，保住已有交付物和总结更重要。
WRAP_UP_SEC = 240

# 改进C 压缩触发阈值（字符数，约 4 字符 ≈ 1 token，40 万字符 ≈ 10 万 token）。
# 用字符数估算而不是真 tokenizer：harness 要模型无关、零依赖；
# 阈值留足余量时估算误差不重要。最近 KEEP_RECENT 条消息永不压缩，
# 保证模型刚做完的步骤和最新工具结果原样可见。
CONTEXT_LIMIT_CHARS = 400_000
KEEP_RECENT_MESSAGES = 12

# v4 verify_only 系统提示词：与 Kaggle v4 实测的 SYSTEM_MINIMAL
# 逐字一致，不加声明协议、不加单位/自查清单——证据只支持这个
# 轻提示词+轻核查的组合，任何加料都是未测变体。
SYSTEM = (
    "You are an expert engineer in a Linux container. Complete the task "
    "using the tools. When done, reply without a tool call with a summary."
)

# 从题目原文提取交付物路径：只认带扩展名的绝对路径（如 /app/files/report.md）。
# 保守提取的原因：误报（把输入文件当交付物）会逼模型去"补"一个不该改的文件；
# 漏报则退化为 minimal 的原行为，不会更差。
# v3：路径段字符集补上 '+'（及 @ % ~）：旧正则不认 '+'，路径含 '+'
# 时提取截断成后缀（如 /tmp/v1+a+b/beam/calc.py 只提取到 /beam/calc.py），
# 核查清单全错、补做反馈也对不上（2026-12-18 mock 干跑实测抓到）。
_PATH_RE = re.compile(
    r"/[\w.+@%~-]+(?:/[\w.+@%~-]+)*\.[A-Za-z0-9]{1,10}\b"
)


def extract_deliverables(instruction):
    """从任务说明提取疑似交付物路径，去重保序。"""
    seen, out = set(), []
    for p in _PATH_RE.findall(instruction or ""):
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ---- 改进B+：输入文件白名单 ----
# 交叉核查（声明 ∪ 提取）的前提是能把输入文件从提取清单里摘出去，
# 否则 v1 的输入误报会回来。判据：路径所在句子带输入信号词
# （input/given/provided/read/load/输入/给定/读取…）且不带产出动词
# （write/save/produce/写入/保存…）。保守原则：信号不明确就不进
# 白名单——宁可多核查一个文件（它存在就能过），不可把真交付物
# 误放进白名单导致漏查。模型显式声明的路径不走白名单（见
# merge_checklist）：声明是模型判断，可能是原地修改输入文件的任务。
_INPUT_SIGNAL_RE = re.compile(
    r"\b(input|given|provided|existing|source|read|load|loaded|"
    r"attached|supplied)\b|输入|给定|提供|读取|已有|原始",
    re.IGNORECASE,
)
_OUTPUT_SIGNAL_RE = re.compile(
    r"\b(write|save|produce|create|output|deliver|generate|export)\b|"
    r"写入|保存|产出|生成|输出|交付",
    re.IGNORECASE,
)


def extract_input_paths(instruction):
    """提取题目明确给出的输入文件路径（白名单），去重保序。"""
    seen, out = set(), []
    # 按句切分：信号词和路径要在同一句里才算数，避免跨句误判。
    for sentence in re.split(r"(?<=[.!?。！？])\s+|\n", instruction or ""):
        if not _INPUT_SIGNAL_RE.search(sentence):
            continue
        if _OUTPUT_SIGNAL_RE.search(sentence):
            continue
        for p in _PATH_RE.findall(sentence):
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


# ---- 目录型交付物 ----
# 官方 dev_set.yaml（29 题）里 14 题 deliverables 只有目录
# （如 /app/files/）、12 题是 submission.zip、仅 3 题是单个文件。
# v4 玩具题全是明确文件路径，提取清单在那里成立；真实题目若只
# 给输出目录，文件提取会漏查。故补目录提取：只认带产出信号词
# 句中、以 / 结尾的绝对路径，核查目录存在且至少含一个文件。
# 输入目录（无产出信号）不进清单，避免误报。未在真实模型上测过，
# 属候选改进，披露时须注明。
_DIR_RE = re.compile(r"/[\w.+@%~-]+(?:/[\w.+@%~-]+)*/")

def extract_output_dirs(instruction):
    """提取题目明确给出的输出目录（产出句中以 / 结尾的绝对路径）。"""
    seen, out = set(), []
    for sentence in re.split(r"(?<=[.!?。！？])\s+|\n", instruction or ""):
        if not _OUTPUT_SIGNAL_RE.search(sentence):
            continue
        for d in _DIR_RE.findall(sentence):
            if d not in seen:
                seen.add(d)
                out.append(d)
    return out


def merge_checklist(declared, extracted, input_paths):
    """合并核查清单：提取项扣输入白名单（v4 候选 declared 恒为 []）。

    declared 参数保留只为兼容旧调用/测试；候选版不解析声明，
    清单完全由题目提取决定，模型无法靠改清单蒙混过关，
    代价是题目未写明路径的交付物不在清单里。
    """
    inputs = set(input_paths)
    seen, out = set(), []
    for p in list(declared) + [p for p in extracted if p not in inputs]:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ---- 改进A+：轻量内容校验 ----
# 存在非空只防"没写"，防不了"写了个坏的"：语法错误的 .py、
# 截断的 .json、只有表头的 .csv、一句话的 .md 在自动检查里
# 同样是 0 分。按扩展名做最便宜的内容校验，全部在 harness 侧
# 对读回的内容做（不执行交付物代码，compile() 只解析不运行）。
# 校验只抓"明显坏掉"，不评判内容质量——质量是 rubric 的事，
# harness 误判好文件的代价（逼模型改对的东西）比漏抓大。
MIN_TEXT_CHARS = 20          # .md/.txt 去空白后最小字符数
MAX_VALIDATE_BYTES = 2_000_000  # 超过此大小只查存在非空，不读回校验


def validate_content(path, data):
    """校验文件内容，返回 None（通过）或失败原因字符串。"""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext == "py":
        try:
            compile(data.decode("utf-8", "strict"), path, "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            return f"Python syntax error: {exc}"
        return None
    if ext == "json":
        try:
            json.loads(data.decode("utf-8", "strict"))
        except (ValueError, UnicodeDecodeError) as exc:
            return f"invalid JSON: {exc}"
        return None
    if ext == "csv":
        lines = [ln for ln in data.decode("utf-8", "replace").splitlines()
                 if ln.strip()]
        if not lines or "," not in lines[0]:
            return "CSV has no header row with columns"
        if len(lines) < 2:
            return "CSV has a header but no data rows"
        return None
    if ext in ("md", "txt"):
        text = data.decode("utf-8", "replace")
        if len(re.sub(r"\s+", "", text)) < MIN_TEXT_CHARS:
            return (f"text too short "
                    f"(<{MIN_TEXT_CHARS} non-whitespace chars)")
        return None
    if ext == "zip":
        return None if data[:2] == b"PK" else "not a valid zip (bad magic)"
    if ext == "png":
        return None if data[:4] == b"\x89PNG" else "not a valid PNG (bad magic)"
    if ext in ("jpg", "jpeg"):
        return None if data[:2] == b"\xff\xd8" else "not a valid JPEG (bad magic)"
    return None  # 未知扩展名：只查存在非空，不猜格式


async def check_deliverables_detailed(session, paths):
    """逐个核查，返回 {路径: 问题原因}（空 dict = 全部通过）。

    先 `test -s` 查存在非空（不拉内容）；通过后再读回做内容校验。
    读回失败本身也算问题（文件在但读不了，评测方同样读不了）。
    """
    problems = {}
    for p in paths:
        if p.endswith("/"):
            # 目录型交付物：存在且至少含一个文件才算通过。
            result = await session.exec(
                f"test -d {shlex.quote(p)} && "
                f"[ -n \"$(find {shlex.quote(p)} -type f -print -quit "
                f"2>/dev/null)\" ]"
            )
            if result["exit_code"] != 0:
                problems[p] = "missing or empty directory"
            continue
        # 注意：bash 内置 test 不支持 `--` 分隔符，`test -s -- path`
        # 恒报 binary operator expected（退出码2），会误判全部缺失。
        # 路径已 shlex.quote 转义，空格/特殊字符安全，无需 `--`。
        result = await session.exec(f"test -s {shlex.quote(p)}")
        if result["exit_code"] != 0:
            problems[p] = "missing or empty"
            continue
        try:
            data = await session.read_file(p)
        except Exception as exc:
            problems[p] = f"exists but unreadable: {exc}"
            continue
        if len(data) > MAX_VALIDATE_BYTES:
            continue  # 大文件不做内容校验，避免把内容全拉回 harness
        reason = validate_content(p, data)
        if reason:
            problems[p] = reason
    return problems


async def check_deliverables(session, paths):
    """兼容旧接口：返回有问题的路径列表（缺失/为空/内容校验失败）。"""
    return list(await check_deliverables_detailed(session, paths))


def _coerce_args(raw):
    """把 tool_call 的 arguments 归一化为 dict，畸形时返回 {}。

    2026-12-18 retaining-wall v2 的 AttributeError（'str' object has
    no attribute 'get'）即源于此：模型把 arguments 发成 JSON 字符串
    套字符串（loads 后仍是 str）或直接发 dict，旧代码对 str 调
    .get 直接崩掉整个 run（文件其实已写好，stats 全丢）。harness
    面对的是不可信的模型输出，任何一层都不能假设类型。
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _call_function(call):
    """从一条 tool_call 取 function dict，畸形时返回 {}。"""
    if not isinstance(call, dict):
        return {}
    fn = call.get("function")
    return fn if isinstance(fn, dict) else {}


async def run_tool(session, fn):
    """执行一次工具调用；出错返回错误字符串给模型自我修正，不崩溃。"""
    if not isinstance(fn, dict):
        return "error: malformed tool call; send it again as {name, arguments}"
    name = fn.get("name")
    raw_args = fn.get("arguments")
    args = _coerce_args(raw_args)
    if not args and isinstance(raw_args, str) and raw_args.strip() \
            and raw_args.strip() != "{}":
        return ("error: arguments are not a JSON object; "
                "send the call again with arguments as a JSON object")
    try:
        if name == "bash":
            r = await session.exec(args["command"])
            return f"exit code {r['exit_code']}\n{r['output']}"
        if name == "read_file":
            return (await session.read_file(args["path"])).decode(
                "utf-8", "replace"
            )
        if name == "write_file":
            n = await session.write_file(args["path"], args["content"])
            return f"wrote {n} bytes to {args['path']}"
        return f"error: there is no tool named {name}"
    except Exception as exc:  # 工具层任何失败都回给模型，而不是杀掉任务
        return f"error: {type(exc).__name__}: {exc}"


# ---- 改进C：上下文智能压缩 ----
# 关键数值：数字+单位。单位表覆盖工程题常见量（力/力矩/应力/长度/质量/
# 流量/温度/百分比）；只提取带单位的数值，裸数字多半是行号/计数，噪声大。
# v2 扩充：面/体量（m²/m³）、面荷载与线荷载（kN/m²、kN/m）、英制
# （kip/psi/ksi/ft/in）、电学（kV/Hz/Ω）、速度（m/s、km/h）等。
# 交替顺序长单位在前，否则 kN 会先吃掉 kN/m² 的前半截。
_VALUE_RE = re.compile(
    r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*"
    r"(?:kN·m|kN\.m|N·m|kN/m²|kN/m2|kN/m|N/mm²|N/mm2|"
    r"kg/m³|kg/m3|m³/s|m3/s|m³|m3|m²|m2|mm²|mm2|cm²|cm2|"
    r"MPa|GPa|kPa|Pa|ksi|psi|kip|kN|MN|mm|cm|km|ft|in|"
    r"kg|tonnes?|kW|MW|GW|L/s|km/h|m/s|kHz|Hz|kV|°C|"
    r"%|m|N|W|V|A|s|h|t|K|Ω)\b"
)
# 未决问题信号：错误、待办、缺失。命中行整行保留（截断），供模型续做。
_ISSUE_RE = re.compile(
    r"error|failed|missing|todo|unresolved|warning|错误|失败|缺失|未决|待办",
    re.IGNORECASE,
)
# 选型理由信号（v2）：规则摘要 v1 丢语义，最痛的是"为什么选这个方案"
# 被压没，模型续做时可能推翻已定方案。带理由关键词的整句保留（截断），
# 摘录原文不改写。关键词宁窄勿宽：because/therefore/选择/采用这类
# 明确表态才摘，泛泛的 "so" 之类不摘，免得摘要被闲聊灌满。
_RATIONALE_RE = re.compile(
    r"\b(because|therefore|hence|chosen|choose|selected|adopted|"
    r"rationale|reason|decided|instead of|rather than)\b|"
    r"选择|采用|选用|理由|因为|因此|决定|而不是|优于",
    re.IGNORECASE,
)
# 摘要各段默认条数上限（可配）：摘要本身不能反过来撑爆上下文。
DEFAULT_SUMMARY_CAPS = {
    "steps": 30, "values": 40, "files": 30, "issues": 20, "rationale": 15,
}


def estimate_size(messages):
    """估算上下文字符数（含 tool_calls 参数，大文件写入也占上下文）。"""
    total = 0
    for m in messages:
        if not isinstance(m, dict):
            total += len(str(m))
            continue
        content = m.get("content")
        total += len(content) if isinstance(content, str) else 0
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], default=str))
    return total


def summarize_messages(messages, caps=None):
    """把中间轮次规则提取为结构化摘要。

    为什么规则提取而非让模型总结：零额外调用、结果确定可测，
    且关键数值/路径是原文摘录不会被模型改写错。代价是语义理解弱，
    所以只摘可机械识别的事实，其余丢弃——保留区（题目/
    最近轮次）才是模型续做的真正依据，摘要是防遗忘的备忘。
    v2 新增选型理由句摘录，补上 v1 最痛的语义丢失（方案为什么
    这么选）；caps 可配各段条数上限，未给的段用默认值。
    """
    caps = {**DEFAULT_SUMMARY_CAPS, **(caps or {})}
    steps, values, files, issues, rationale = [], [], [], [], []

    def add(bucket, item, cap):
        if item and item not in bucket and len(bucket) < cap:
            bucket.append(item)

    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        content = content if isinstance(content, str) else ""
        tool_calls = m.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else []:
            fn = _call_function(call)
            if not fn:
                continue
            args = _coerce_args(fn.get("arguments"))
            target = args.get("path") or str(args.get("command") or "")[:60]
            add(steps, f"{fn.get('name')} {target}".strip(), caps["steps"])
            if fn.get("name") == "write_file" and args.get("path"):
                add(files, str(args["path"]), caps["files"])
        for p in extract_deliverables(content):
            add(files, p, caps["files"])
        for v in _VALUE_RE.findall(content):
            add(values, v, caps["values"])
        for line in content.splitlines():
            if _ISSUE_RE.search(line):
                add(issues, line.strip()[:160], caps["issues"])
        # 理由句按句切分摘录：整行太长时只留命中句，截断防灌水。
        for sentence in re.split(r"(?<=[.!?;])\s+|(?<=[。！？；])\s*", content):
            s = sentence.strip()
            if s and _RATIONALE_RE.search(s):
                add(rationale, s[:200], caps["rationale"])

    def section(title, items):
        body = "\n".join(f"- {i}" for i in items) or "- (none recorded)"
        return f"{title}:\n{body}"

    return (
        "[context summary] Earlier turns were compacted to save context. "
        "The task and the most recent "
        "turns are preserved verbatim above/below.\n"
        + section("Completed steps", steps) + "\n"
        + section("Key values (with units)", values) + "\n"
        + section("Files produced or referenced", files) + "\n"
        + section("Design rationale", rationale) + "\n"
        + section("Open issues", issues)
    )


def compact_messages(messages, limit=CONTEXT_LIMIT_CHARS,
                     keep_recent=KEEP_RECENT_MESSAGES, summary_caps=None):
    """超阈值时压缩中间轮次，返回 (新messages, 是否压缩)。

    保留区：system、题目原文、最近 keep_recent 条。最近区起点若
    落在 tool 结果上则后移，避免孤儿 tool 消息（多数模型 API 会
    直接报错）。v4 候选无声明消息需要特殊保留。
    """
    if estimate_size(messages) <= limit or len(messages) <= keep_recent + 2:
        return messages, False
    head = list(messages[:2])  # system + 题目
    rest = messages[2:]
    start = max(0, len(rest) - keep_recent)
    while start < len(rest) and isinstance(rest[start], dict) \
            and rest[start].get("role") == "tool":
        start += 1
    recent = rest[start:]
    middle = rest[:start]
    if not middle:
        return messages, False
    summary = {"role": "user",
               "content": summarize_messages(middle, summary_caps)}
    return head + [summary] + recent, True


# ---- v3：可执行的补做反馈 ----
# 旧反馈只列路径+一句"Create or fix them... then reply with your
# final summary"。2026-12-18 7B 实测补做 10 个 run 无一恢复：
# 模型收到反馈后仍回纯文字（把"then reply summary"当成了本轮
# 动作），或声明后从未发过工具调用。反馈必须把下一步写成模型
# 无法误读的动作序列：本轮必须发工具调用、逐文件用什么工具写、
# 写完用什么命令验证、禁止纯文字回复。已齐全的文件不点名，
# 只说不要重写未列出的文件，避免模型把好的也改坏。
_FILE_HINTS = {
    "py": "a runnable Python script that computes the result and prints it",
    "md": "a memo stating the key results with units and a sanity check",
    "txt": "a text file stating the key results with units",
    "csv": "a CSV with a header row and one data row per case",
    "json": "valid JSON with units in the keys",
}


def build_repair_feedback(problems, round_no=1, no_progress=False):
    """生成补做反馈：点名问题文件 + 逐步可执行指令。"""
    lines = []
    for p, why in problems.items():
        if p.endswith("/"):
            lines.append(
                f"- {p} ({why}): use the write_file tool to write the "
                f"deliverable file(s) the task asks for under {p}."
            )
            continue
        ext = p.rsplit(".", 1)[-1].lower() if "." in p else ""
        hint = _FILE_HINTS.get(ext, "the file the task asks for")
        lines.append(
            f"- {p} ({why}): use the write_file tool with "
            f"path=\"{p}\" and content = {hint}."
        )
    verify = " && ".join(
        f"test -d {shlex.quote(p)}" if p.endswith("/")
        else f"test -s {shlex.quote(p)}" for p in problems)
    escalation = (
        "Your previous reply created none of these files. "
        if no_progress else ""
    )
    return (
        f"[deliverable check, repair round {round_no}] "
        + escalation
        + "These required files are missing or invalid:\n"
        + "\n".join(lines)
        + "\nDo this now, in this reply:\n"
        "1. Call the write_file tool once per file listed above "
        "(tool calls, not text). Do not rewrite files that are not listed.\n"
        f"2. Then run bash: {verify} && echo OK\n"
        "3. Only after that prints OK, reply with your final summary. "
        "Do not reply with text alone in this turn."
    )


async def solve(session, model_call, max_repair_rounds=MAX_REPAIR_ROUNDS,
                context_limit_chars=CONTEXT_LIMIT_CHARS,
                keep_recent_messages=KEEP_RECENT_MESSAGES,
                summary_caps=None):
    """工具调用循环；模型自报完成时先核查交付物，再决定是否交卷。

    返回最终总结字符串。补做耗尽仍有问题时，总结末尾附问题报告。
    """
    # v4 轻核查清单：题目提取 − 输入白名单，无声明协议。
    extracted = extract_deliverables(session.instruction)
    input_paths = extract_input_paths(session.instruction)
    deliverables = merge_checklist([], extracted, input_paths) \
        + [d for d in extract_output_dirs(session.instruction)
           if d not in extracted]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": session.instruction},
    ]
    repair_rounds = 0
    last_problems = None
    while True:
        # 改进C：每轮调用前检查上下文，超阈值先压缩再发。
        # 核查清单存在 harness 变量里不依赖上下文，压缩不影响核查。
        messages, compacted = compact_messages(
            messages, context_limit_chars, keep_recent_messages, summary_caps
        )
        if compacted:
            await session.log(
                f"context compacted to ~{estimate_size(messages)} chars"
            )
        reply = await model_call(messages)
        # 模型输出不可信：reply/content/tool_calls 类型都可能畸形，
        # 归一化后再用，畸形回复按纯文字处理而不是崩掉整个 run。
        if not isinstance(reply, dict):
            reply = {"content": str(reply or ""), "tool_calls": []}
        content = reply.get("content")
        content = content if isinstance(content, str) else ""
        tool_calls = reply.get("tool_calls")
        tool_calls = tool_calls if isinstance(tool_calls, list) else []

        if tool_calls:
            messages.append(
                {"role": "assistant", "content": content, "tool_calls": tool_calls}
            )
            for i, call in enumerate(tool_calls):
                result = await run_tool(session, _call_function(call))
                call_id = call.get("id") if isinstance(call, dict) else None
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id or f"call_{i}",
                        "content": result,
                    }
                )
            continue

        # ---- 模型自报完成：minimal 在这里直接 return，改进A 先核查 ----
        left = session.time_left()
        if not deliverables or (left is not None and left < WRAP_UP_SEC):
            # 无可核查清单，或时间快到：退化为 minimal 行为，保住总结交卷。
            return content

        problems = await check_deliverables_detailed(session, deliverables)
        if not problems:
            return content

        if repair_rounds >= max_repair_rounds:
            # 到上限仍有问题：如实报告而不是假装完成。rubric 评委看到
            # 诚实的问题说明，至少已完成部分还能拿分。
            return (
                content
                + "\n\n[deliverable check] After "
                + f"{repair_rounds} repair round(s), these deliverables "
                + "still have problems: "
                + "; ".join(f"{p} ({why})" for p, why in problems.items())
            )

        repair_rounds += 1
        await session.log(
            f"deliverable check round {repair_rounds}: problems {problems}"
        )
        # 上一轮反馈后问题原样未变 = 反馈没促成动作，本轮升级措辞
        # 并明说"上一轮一个都没写出来"，而不是重复同一段话。
        no_progress = problems == last_problems
        last_problems = problems
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {
                "role": "user",
                "content": build_repair_feedback(
                    problems, repair_rounds, no_progress
                ),
            }
        )

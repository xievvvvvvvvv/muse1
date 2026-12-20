"""改进A+B+C（v2）的 mock 测试：假 session（内存文件系统）+ 假模型（脚本化回复）。

不联网、不调真实模型 API。运行：python3 test_harness.py
"""

import asyncio
import json
import os
import shlex
import subprocess
import tempfile

from harness import (
    SYSTEM,
    build_repair_feedback,
    check_deliverables,
    check_deliverables_detailed,
    compact_messages,
    estimate_size,
    extract_deliverables,
    extract_input_paths,
    merge_checklist,
    parse_declaration,
    solve,
    summarize_messages,
    validate_content,
)

INSTRUCTION = (
    "Write the memo to /app/files/memo.md and the calculation "
    "to /app/files/calc.py. Input data is in /app/data.csv."
)


class FakeSession:
    """内存版任务容器：files 是 {路径: 内容}。"""

    def __init__(self, files=None, instruction=INSTRUCTION, time_left=None):
        self.files = dict(files or {})
        self.instruction = instruction
        self.workdir = "/app"
        self._time_left = time_left
        self.logs = []

    def time_left(self):
        return self._time_left

    async def log(self, msg):
        self.logs.append(msg)

    async def exec(self, command):
        # 只模拟 harness 核查用的 test -s，其余命令假装成功
        parts = shlex.split(command)
        if parts[:2] == ["test", "-s"]:
            path = parts[-1]
            ok = bool(self.files.get(path))
            return {"exit_code": 0 if ok else 1, "output": ""}
        return {"exit_code": 0, "output": ""}

    async def read_file(self, path):
        return self.files[path].encode()

    async def write_file(self, path, content):
        self.files[path] = content
        return len(content.encode())


def write_call(cid, path, content):
    return {
        "id": cid,
        "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": path, "content": content}),
        },
    }


class FakeModel:
    """按脚本逐轮回复，并记录收到的 messages 供断言。"""

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    async def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        assert self.script, "model called more times than scripted"
        return self.script.pop(0)


def done(text="All deliverables written."):
    return {"content": text, "tool_calls": []}


async def test_extract():
    paths = extract_deliverables(INSTRUCTION)
    # 注意：输入文件 /app/data.csv 也会被提取——这是已知局限，
    # 笔记里记录了为什么保守提取仍可能误报、以及改进方向。
    assert paths == ["/app/files/memo.md", "/app/files/calc.py", "/app/data.csv"], paths
    print("PASS extract_deliverables:", paths)


async def test_all_present_ends_normally():
    session = FakeSession(
        {
            "/app/files/memo.md": "# memo\n\nBeam check summary with results.",
            "/app/files/calc.py": "print(1)",
            "/app/data.csv": "a,b\n1,2",
        }
    )
    model = FakeModel([done()])
    result = await solve(session, model)
    assert result == "All deliverables written.", result
    assert len(model.seen) == 1  # 没有触发补做
    print("PASS 齐全时正常结束，无补做轮次")


async def test_missing_triggers_repair_then_completes():
    # 模型先漏写 calc.py 就自报完成，收到缺失反馈后补写，再交卷
    session = FakeSession({"/app/data.csv": "a,b\n1,2"})
    model = FakeModel(
        [
            {
                "content": "",
                "tool_calls": [write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results.")],
            },
            done("Memo done."),  # 假结束：calc.py 还没写
            {
                "content": "",
                "tool_calls": [write_call("2", "/app/files/calc.py", "print(1)")],
            },
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    # 反馈消息必须明确点名缺失文件
    feedback = model.seen[2][-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback
    assert "/app/files/memo.md" not in feedback, feedback
    assert session.files["/app/files/calc.py"] == "print(1)"
    print("PASS 缺失触发补做，反馈点名缺失项，补齐后结束")


async def test_missing_after_max_rounds_reports_and_ends():
    # 模型始终不补，2 轮补做耗尽后结束并报告缺失，不死循环
    session = FakeSession({"/app/data.csv": "a,b\n1,2"})
    model = FakeModel([done("done"), done("done"), done("done")])
    result = await solve(session, model, max_repair_rounds=2)
    assert "[deliverable check]" in result, result
    assert "/app/files/memo.md" in result and "/app/files/calc.py" in result
    assert len(model.seen) == 3  # 首次自报 + 2 轮补做，之后不再调用
    print("PASS 补做到上限后结束并报告缺失:", result.splitlines()[-1])


async def test_empty_file_counts_as_missing():
    session = FakeSession(
        {"/app/files/memo.md": "", "/app/files/calc.py": "x", "/app/data.csv": "a"}
    )
    model = FakeModel([done(), done(), done()])
    result = await solve(session, model, max_repair_rounds=2)
    assert "/app/files/memo.md" in result, result
    print("PASS 空文件算缺失（test -s 而非只查存在）")


async def test_wrap_up_skips_check():
    # 时间快到时不核查，直接交卷保住总结
    session = FakeSession({}, time_left=60)
    model = FakeModel([done("summary")])
    result = await solve(session, model)
    assert result == "summary", result
    print("PASS wrap-up 阶段跳过核查直接交卷")


DECLARATION = (
    "PLAN: read input, compute, write memo and calc\n"
    "PLAN: check units and magnitudes\n"
    "DELIVERABLE: /app/files/memo.md\n"
    "DELIVERABLE: /app/files/calc.py"
)


async def test_parse_declaration():
    plan, declared = parse_declaration(
        DECLARATION + "\nDELIVERABLE: `/app/files/memo.md`\n"
        "DELIVERABLE: /app/files/extra.txt.\nSome prose /app/not-a-decl.md"
    )
    assert plan == [
        "read input, compute, write memo and calc",
        "check units and magnitudes",
    ], plan
    # 去重、剥反引号与尾标点；正文里随手写的路径不算声明
    assert declared == [
        "/app/files/memo.md",
        "/app/files/calc.py",
        "/app/files/extra.txt",
    ], declared
    assert parse_declaration("no declaration here") == ([], [])
    # 系统提示词确实要求了声明格式与单位检查（v3 减负：无 PLAN 要求）
    assert "DELIVERABLE: /absolute/path" in SYSTEM
    assert "units" in SYSTEM and "PLAN:" not in SYSTEM
    print("PASS 计划/声明解析正确，提示词含声明格式与单位检查")


async def test_declared_check_ignores_input_file():
    # 改进B核心：按声明核查，输入文件 /app/data.csv 不存在也不误报。
    # （改进A正则提取会把 data.csv 算进去，这里若误报就会触发补做。）
    session = FakeSession({})  # 注意：没有 /app/data.csv
    model = FakeModel(
        [
            {
                "content": DECLARATION,
                "tool_calls": [write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results.")],
            },
            {
                "content": "",
                "tool_calls": [write_call("2", "/app/files/calc.py", "print(1)")],
            },
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    assert len(model.seen) == 3  # 无补做轮次
    assert any("declared deliverables" in log for log in session.logs)
    print("PASS 按声明核查，输入文件不误报")


async def test_declared_missing_triggers_repair():
    # 声明了两项只写一项就交卷：反馈点名声明中缺失项，不提输入文件
    session = FakeSession({})
    model = FakeModel(
        [
            {
                "content": DECLARATION,
                "tool_calls": [write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results.")],
            },
            done("Memo done."),
            {
                "content": "",
                "tool_calls": [write_call("2", "/app/files/calc.py", "print(1)")],
            },
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    feedback = model.seen[2][-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback
    assert "/app/data.csv" not in feedback, feedback
    print("PASS 声明缺失项触发补做，反馈不误报输入文件")


async def test_no_declaration_falls_back_to_extraction():
    # 模型不声明：退化为正则提取，但 v2 输入白名单把 data.csv 摘掉，
    # 不再误报输入文件；提取到的真交付物缺失仍触发补做。
    session = FakeSession(
        {"/app/files/memo.md": "# memo\n\nBeam check summary with results."}
    )  # calc.py 与 data.csv 都缺失
    model = FakeModel(
        [
            done("done"),
            {
                "content": "",
                "tool_calls": [write_call("1", "/app/files/calc.py", "print(1)")],
            },
            done("really done"),
        ]
    )
    result = await solve(session, model)
    assert result == "really done", result
    feedback = model.seen[1][-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback  # 提取清单补漏
    assert "/app/data.csv" not in feedback, feedback    # 白名单不误报
    print("PASS 无声明时退化为提取核查，输入白名单不误报")


async def test_plan_only_first_reply_continues():
    # 模型第一轮只给计划+声明、不调工具：不当交卷，缺失反馈逼它开工
    session = FakeSession({})
    model = FakeModel(
        [
            {"content": DECLARATION, "tool_calls": []},
            {
                "content": "",
                "tool_calls": [
                    write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results."),
                    write_call("2", "/app/files/calc.py", "print(1)"),
                ],
            },
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    assert len(model.seen) == 3
    print("PASS 只给计划不算交卷，核查反馈促其开工")


def long_messages():
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INSTRUCTION},
        {
            "role": "assistant",
            "content": DECLARATION,
            "tool_calls": [write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results.")],
        },
        {"role": "tool", "tool_call_id": "1", "content": "wrote 6 bytes"},
    ]
    # 中间轮次：大段填充 + 关键数值 + 未决问题
    for i in range(6):
        msgs.append({
            "role": "assistant",
            "content": (
                f"step {i}: bending moment 128.5 kN·m, "
                f"deflection 12.3 mm, stress 210 MPa. " + "filler " * 200
            ),
            "tool_calls": [write_call(str(i + 2), f"/app/work/step{i}.py", "x")],
        })
        msgs.append({
            "role": "tool", "tool_call_id": str(i + 2),
            "content": "exit code 0\n" + "output " * 200,
        })
    msgs.append({"role": "user", "content": "error: load case B unresolved"})
    msgs.append({"role": "assistant", "content": "RECENT-MARKER working on it"})
    return msgs


async def test_compact_keeps_head_and_recent():
    msgs = long_messages()
    new, did = compact_messages(msgs, limit=2000, keep_recent=2)
    assert did
    joined = "\n".join(m.get("content") or "" for m in new)
    assert new[0]["content"] == SYSTEM           # 系统提示保留
    assert INSTRUCTION in joined                  # 题目保留
    assert "DELIVERABLE: /app/files/calc.py" in joined  # 声明清单保留
    assert "PLAN: read input" in joined           # 计划保留
    assert "RECENT-MARKER" in joined              # 最近轮次保留
    assert "filler filler" not in joined          # 中间填充被压掉
    assert estimate_size(new) < estimate_size(msgs)
    # 保留的声明消息不能带孤儿 tool_calls
    decl = [m for m in new if "DELIVERABLE:" in (m.get("content") or "")]
    assert decl and not decl[0].get("tool_calls")
    print("PASS 超阈值压缩：系统/题目/计划/声明/最近轮次保留，中间填充压掉")


async def test_compact_summary_keeps_values():
    new, did = compact_messages(long_messages(), limit=2000, keep_recent=2)
    summary = next(m["content"] for m in new
                   if (m.get("content") or "").startswith("[context summary]"))
    for needle in ("128.5 kN·m", "12.3 mm", "210 MPa",
                   "/app/work/step0.py", "Completed steps",
                   "Key values", "Files produced", "Open issues"):
        assert needle in summary, (needle, summary)
    print("PASS 摘要保留关键数值与单位、文件产出、结构化四段")


async def test_no_compact_under_limit():
    msgs = long_messages()
    new, did = compact_messages(msgs, limit=10_000_000, keep_recent=2)
    assert not did and new is msgs
    print("PASS 未超阈值不压缩")


async def test_compaction_then_declared_check_still_works():
    # 集成：多轮大输出触发压缩后交卷缺 calc.py，核查仍按声明
    # 点名 calc.py 且不误报输入文件 data.csv，补齐后正常结束。
    session = FakeSession({})
    script = [{
        "content": DECLARATION,
        "tool_calls": [write_call("1", "/app/files/memo.md", "# memo\n\nBeam check summary with results.")],
    }]
    for i in range(5):
        script.append({
            "content": f"moment 128.5 kN·m " + "filler " * 300,
            "tool_calls": [write_call(str(i + 2), f"/app/work/s{i}.py", "x")],
        })
    script += [
        done("Memo done."),  # calc.py 还没写
        {"content": "",
         "tool_calls": [write_call("9", "/app/files/calc.py", "print(1)")]},
        done("Memo and calc done."),
    ]
    model = FakeModel(script)
    result = await solve(session, model, context_limit_chars=3000,
                         keep_recent_messages=4)
    assert result == "Memo and calc done.", result
    assert any("context compacted" in log for log in session.logs), session.logs
    # 压缩确实发生过，且压缩后的上下文里声明还在
    later = model.seen[-2]
    joined = "\n".join(m.get("content") or "" for m in later)
    assert "[context summary]" in joined and "128.5 kN·m" in joined
    assert "DELIVERABLE: /app/files/calc.py" in joined
    # 核查反馈按声明点名，不误报输入文件
    feedback = later[-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback
    assert "/app/data.csv" not in feedback, feedback
    print("PASS 压缩后核查仍按声明工作，反馈不误报输入文件")


class RealBashSession:
    """真 bash session：exec 直接 subprocess 跑 bash -c，不模拟。

    这是为修 `test -s -- path` bug 补的：FakeSession 用
    shlex.split 解析后取最后一个 token 当路径，把 `--` 当普通
    参数吞掉了，所以假 session 下命令永远"正确"，真实 bash
    却恒退出码 2。核查命令必须过真 bash 这一关。
    """

    async def exec(self, command):
        proc = subprocess.run(
            ["bash", "-c", command], capture_output=True, text=True
        )
        return {"exit_code": proc.returncode, "output": proc.stdout + proc.stderr}

    async def read_file(self, path):
        # v2 内容校验要读回文件：真读磁盘，不模拟
        with open(path, "rb") as f:
            return f.read()


async def test_check_deliverables_real_bash():
    with tempfile.TemporaryDirectory() as d:
        present = os.path.join(d, "memo.md")
        empty = os.path.join(d, "empty.py")
        spaced = os.path.join(d, "my calc.py")  # 空格路径，验 shlex.quote
        missing = os.path.join(d, "nope.md")
        with open(present, "w") as f:
            f.write("# memo\n\nBeam check summary with results.")
        with open(spaced, "w") as f:
            f.write("print(1)")
        open(empty, "w").close()
        session = RealBashSession()
        # 存在且非空（含空格路径）不报缺失
        assert await check_deliverables(session, [present, spaced]) == []
        # 缺失与空文件报缺失，且只报这两项
        got = await check_deliverables(session, [present, missing, empty])
        assert got == [missing, empty], got
    print("PASS 真bash核查：存在/空格路径通过，缺失/空文件报缺失")


# ---- v2 新增：A+ 内容校验 / B+ 交叉核查 / C+ 摘要增强 ----

async def test_validate_content_by_extension():
    assert validate_content("/x/calc.py", b"print(1)") is None
    assert "syntax" in validate_content("/x/calc.py", b"def broken(:")
    assert validate_content("/x/r.json", b'{"a": 1}') is None
    assert "JSON" in validate_content("/x/r.json", b'{"a": ')
    assert validate_content("/x/d.csv", b"a,b\n1,2") is None
    assert "no data rows" in validate_content("/x/d.csv", b"a,b")
    assert "header" in validate_content("/x/d.csv", b"justtext\nmore")
    assert validate_content("/x/m.md", b"# Title\n\nEnough text here ok.") is None
    assert "too short" in validate_content("/x/m.md", b"# hi")
    assert validate_content("/x/a.zip", b"PK\x03\x04rest") is None
    assert "zip" in validate_content("/x/a.zip", b"notzip")
    assert validate_content("/x/unknown.xyz", b"anything") is None
    print("PASS A+ 内容校验：py/json/csv/md/zip 按扩展名抓坏文件")


async def test_invalid_content_triggers_named_repair():
    # calc.py 存在非空但语法错误：v1 会放行，v2 点名+原因触发补做
    session = FakeSession({})
    model = FakeModel(
        [
            {"content": DECLARATION, "tool_calls": [
                write_call("1", "/app/files/memo.md",
                           "# memo\n\nBeam check summary with results."),
                write_call("2", "/app/files/calc.py", "def broken(:"),
            ]},
            done("All written."),
            {"content": "",
             "tool_calls": [write_call("3", "/app/files/calc.py", "print(1)")]},
            done("Fixed and done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Fixed and done.", result
    feedback = model.seen[2][-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback
    assert "syntax" in feedback, feedback  # 反馈带原因，不只点名
    assert "/app/files/memo.md" not in feedback, feedback
    print("PASS A+ 内容坏触发补做，反馈点名并说明原因")


async def test_input_whitelist_and_merge():
    assert extract_input_paths(INSTRUCTION) == ["/app/data.csv"]
    # 产出句里的路径不进白名单；信号不明也不进（保守）
    assert extract_input_paths(
        "Write results to /app/out.md. See /app/notes.txt for context."
    ) == []
    # 声明 ∪ 提取 − 白名单；声明项命中白名单也保留（原地改写任务）
    merged = merge_checklist(
        ["/app/files/memo.md"],
        ["/app/files/memo.md", "/app/files/calc.py", "/app/data.csv"],
        ["/app/data.csv"],
    )
    assert merged == ["/app/files/memo.md", "/app/files/calc.py"], merged
    assert merge_checklist(["/app/data.csv"], ["/app/data.csv"],
                           ["/app/data.csv"]) == ["/app/data.csv"]
    print("PASS B+ 输入白名单提取与清单合并（声明优先于白名单）")


async def test_undeclared_deliverable_caught_by_cross_check():
    # 模型只声明 memo、漏声明 calc：v1 查不到 calc，v2 提取补漏抓住
    session = FakeSession({})
    model = FakeModel(
        [
            {"content": "PLAN: write memo\nDELIVERABLE: /app/files/memo.md",
             "tool_calls": [write_call(
                 "1", "/app/files/memo.md",
                 "# memo\n\nBeam check summary with results.")]},
            done("Memo done."),
            {"content": "",
             "tool_calls": [write_call("2", "/app/files/calc.py", "print(1)")]},
            done("Both done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Both done.", result
    feedback = model.seen[2][-1]["content"]
    assert "/app/files/calc.py" in feedback, feedback
    assert "/app/data.csv" not in feedback, feedback
    print("PASS B+ 漏声明交付物被交叉核查抓住，输入不误报")


async def test_summary_rationale_and_new_units():
    msgs = [{
        "role": "assistant",
        "content": (
            "Load is 150 kN/m² over 2.5 m³, capacity 300 kip at 45 psi. "
            "We selected spread footings because the soil is weak. "
            "采用扩大基础，因为承载力不足。Random filler sentence here."
        ),
    }]
    summary = summarize_messages(msgs)
    for needle in ("150 kN/m²", "2.5 m³", "300 kip", "45 psi",
                   "Design rationale",
                   "selected spread footings because",
                   "采用扩大基础"):
        assert needle in summary, (needle, summary)
    assert "Random filler" not in summary, summary
    print("PASS C+ 摘要保留选型理由句与扩充工程单位")


async def test_summary_caps_configurable():
    msgs = [{
        "role": "assistant",
        "content": " ".join(
            f"value {i} kN. Chosen option {i} because reason {i}."
            for i in range(10)
        ),
    }]
    summary = summarize_messages(msgs, caps={"values": 3, "rationale": 2})
    values_section = summary.split("Key values (with units):")[1] \
        .split("Files produced")[0]
    rationale_section = summary.split("Design rationale:")[1] \
        .split("Open issues")[0]
    assert values_section.count("\n- ") == 3, summary
    assert rationale_section.count("\n- ") == 2, summary
    print("PASS C+ 摘要各段上限可配")


# ---- v3 新增：7B 负结果驱动的轻量改进 ----

async def test_path_regex_plus_sign():
    # 旧正则不认 '+'：/tmp/v1+a+b/beam/calc.py 只提取到后缀，
    # 核查清单全错。v3 提取完整路径，白名单同样认。
    instr = ("Write the script to /tmp/v1+a+b/beam/calc.py and the memo "
             "to /app/my+dir/report.md. The given input file "
             "/data/in+put.csv lists loads.")
    assert extract_deliverables(instr) == [
        "/tmp/v1+a+b/beam/calc.py", "/app/my+dir/report.md",
        "/data/in+put.csv",
    ]
    assert extract_input_paths(instr) == ["/data/in+put.csv"]
    print("PASS v3 路径正则认 '+'，提取与白名单不截断")


async def test_start_nudge_does_not_consume_repair():
    # heat/load 模式：声明后回纯文字两次，第三次才发工具调用。
    # 开工提醒不耗补做轮次，之后正常写完交卷，无补做反馈出现。
    session = FakeSession({})
    model = FakeModel(
        [
            {"content": DECLARATION, "tool_calls": []},
            {"content": "I will start now.", "tool_calls": []},
            {"content": "", "tool_calls": [
                write_call("1", "/app/files/memo.md",
                           "# memo\n\nBeam check summary with results."),
                write_call("2", "/app/files/calc.py", "print(1)"),
            ]},
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    nudges = [m["content"] for m in model.seen[-1]
              if m.get("role") == "user" and "[not started]" in m["content"]]
    assert len(nudges) == 2, nudges
    assert not any("repair round" in log for log in session.logs)
    print("PASS v3 只声明没开工走开工提醒，不耗补做轮次")


async def test_repair_feedback_is_executable():
    fb = build_repair_feedback(
        {"/app/files/calc.py": "missing or empty"}, round_no=1)
    # 必须明说本轮发工具调用、逐文件动作、验证命令、禁止纯文字
    assert "write_file" in fb and 'path="/app/files/calc.py"' in fb
    assert "test -s /app/files/calc.py" in fb and "echo OK" in fb
    assert "Do not reply with text alone" in fb
    # 无进展升级措辞
    fb2 = build_repair_feedback(
        {"/app/files/calc.py": "missing or empty"}, round_no=2,
        no_progress=True)
    assert "created none of these files" in fb2
    print("PASS v3 补做反馈可执行：工具动作+验证命令+无进展升级")


async def test_malformed_tool_calls_do_not_crash():
    # retaining-wall v2 AttributeError 模式：arguments 是 JSON
    # 字符串套字符串、function 不是 dict、reply 不是 dict，
    # 都不能崩 run；畸形调用回错误字符串给模型重发。
    session = FakeSession({})
    model = FakeModel(
        [
            {"content": DECLARATION, "tool_calls": [
                {"id": "1", "function": {
                    "name": "write_file",
                    "arguments": json.dumps(json.dumps(
                        {"path": "/app/files/memo.md", "content": "x"})),
                }},
                {"id": "2", "function": "write_file"},
                "not-a-call",
            ]},
            {"content": "", "tool_calls": [
                write_call("3", "/app/files/memo.md",
                           "# memo\n\nBeam check summary with results."),
                write_call("4", "/app/files/calc.py", "print(1)"),
            ]},
            done("Memo and calc done."),
        ]
    )
    result = await solve(session, model)
    assert result == "Memo and calc done.", result
    # 畸形调用的工具结果是错误字符串，不是异常
    tool_msgs = [m["content"] for m in model.seen[1]
                 if m.get("role") == "tool"]
    assert any("error" in t for t in tool_msgs), tool_msgs
    # 摘要对畸形消息同样不崩
    summary = summarize_messages([
        {"role": "assistant", "content": None, "tool_calls": [
            {"function": {"name": "write_file",
                          "arguments": json.dumps("oops")}},
            {"function": "bash"}, "junk",
        ]},
        "not-a-message",
    ])
    assert "Completed steps" in summary
    print("PASS v3 畸形 tool_call 不崩 run，回错误字符串促重发")


async def test_slim_system_prompt():
    # v3 减负：提示词明显短于 v2（约 1000 字符），且不要求 PLAN
    assert len(SYSTEM) < 650, len(SYSTEM)
    assert "PLAN:" not in SYSTEM
    assert "not started" in SYSTEM  # 声明后停的后果写明
    print(f"PASS v3 系统提示词减负（{len(SYSTEM)} 字符，无 PLAN 要求）")


async def main():
    await test_extract()
    await test_all_present_ends_normally()
    await test_missing_triggers_repair_then_completes()
    await test_missing_after_max_rounds_reports_and_ends()
    await test_empty_file_counts_as_missing()
    await test_wrap_up_skips_check()
    await test_parse_declaration()
    await test_declared_check_ignores_input_file()
    await test_declared_missing_triggers_repair()
    await test_no_declaration_falls_back_to_extraction()
    await test_plan_only_first_reply_continues()
    await test_compact_keeps_head_and_recent()
    await test_compact_summary_keeps_values()
    await test_no_compact_under_limit()
    await test_compaction_then_declared_check_still_works()
    await test_check_deliverables_real_bash()
    await test_validate_content_by_extension()
    await test_invalid_content_triggers_named_repair()
    await test_input_whitelist_and_merge()
    await test_undeclared_deliverable_caught_by_cross_check()
    await test_summary_rationale_and_new_units()
    await test_summary_caps_configurable()
    await test_path_regex_plus_sign()
    await test_start_nudge_does_not_consume_repair()
    await test_repair_feedback_is_executable()
    await test_malformed_tool_calls_do_not_crash()
    await test_slim_system_prompt()
    print("\n全部 27 个用例通过（改进A 6 + 改进B 5 + 改进C 4 + 真bash 1 + v2 A+/B+/C+ 6 + v3 轻量 5）")


if __name__ == "__main__":
    asyncio.run(main())

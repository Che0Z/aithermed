#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import json
import re
import os
from typing import List, Dict, Any
from openai import OpenAI

# ===================== 配置区 =====================
API_KEY = ""  #
MODEL = "gpt-4o-mini"
DB_FILE = "medicines.json"

# 结构化“隐藏记忆”持久化
MEMORY_FILE = "memory.json"        # 保存为 JSON 数组（每个元素是结构化 dict）
MAX_MEMORY_KEEP = 5                # 每次注入到上下文的“最近总结”条数
MAX_MEMORY_TOTAL = 500             # memory.json 的最大条数（环形截断）

SYSTEM_PROMPT = (
    "你是一个信息抽取与澄清提问助手。"
    "任务1：从用户输入中抽取与‘找药’相关的结构化字段，严格输出 JSON："
    "{"
    "\"intent\": \"ask_dosage | identify_medicine | general_query\","
    "\"symptom\": \"头疼|牙疼|发烧|感冒|null\","
    "\"appearance_terms\": [\"颜色或形状等关键词\", ...],"
    "\"strength_mg\": 数字或null,"
    "\"other\": \"可选的补充说明，若无则空字符串\""
    "}"
    "注意：仅输出 JSON，一行，无多余文本。"
    "任务2：当我给你一个候选药品列表时（包含名称、规格、外观），"
    "请输出一句‘澄清问题’，用中文，尽量利用可区分要素（例如颜色/形状/规格/剂型/刻印），"
    "语气简洁，且只输出问题一句。"
)
# =================================================


# ----------------- 工具函数：数据库与匹配 -----------------
def load_db() -> List[Dict[str, Any]]:
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def safe_json_loads(s: str) -> Dict[str, Any]:
    """尽量从模型输出中提取第一个 JSON 对象。"""
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    raise ValueError("解析模型 JSON 失败: " + s)

def match_by_appearance(appearance_terms: List[str], item: Dict[str, Any]) -> bool:
    if not appearance_terms:
        return True
    hay = " ".join([
        str(item.get("appearance", "")),
        str(item.get("color", "")),
        str(item.get("shape", "")),
        str(item.get("form", "")),
        str(item.get("imprint", "")) or ""
    ]).lower()
    return all(term.lower() in hay for term in (appearance_terms or []))

def search_candidates(query: Dict[str, Any], db: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    symptom = query.get("symptom")
    terms = query.get("appearance_terms") or []
    strength = query.get("strength_mg")

    candidates = db[:]

    # 症状过滤
    if symptom and symptom in {"头疼","牙疼","发烧","感冒"}:
        candidates = [x for x in candidates if symptom in (x.get("symptoms") or [])]

    # 外观关键词过滤（全部包含）
    candidates = [x for x in candidates if match_by_appearance(terms, x)]

    # 规格过滤（允许近似相等）
    if isinstance(strength, (int, float)):
        def close(a, b): return abs((a or 0) - (b or 0)) <= 20  # ±20mg 容差
        candidates = [x for x in candidates if x.get("strength_mg") is None or close(x.get("strength_mg"), strength)]

    return candidates

def brief(item: Dict[str, Any]) -> str:
    s = item.get("strength_mg")
    s_str = f"{s}mg" if s else "无固定规格"
    return f"{item.get('name')}｜{s_str}｜{item.get('form')}｜{item.get('color')} {item.get('shape')}｜{item.get('appearance')}"


# ----------------- 结构化隐藏记忆：读/写/注入 -----------------
def load_memory_struct() -> List[Dict[str, Any]]:
    if not os.path.exists(MEMORY_FILE):
        return []
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def save_memory_struct(entries: List[Dict[str, Any]]) -> None:
    # 控制总量
    if len(entries) > MAX_MEMORY_TOTAL:
        entries = entries[-MAX_MEMORY_TOTAL:]
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

def make_memory_entry(user_text: str,
                      extracted: Dict[str, Any],
                      candidates: List[Dict[str, Any]],
                      resolved_med: Dict[str, Any] | None,
                      followup: str | None) -> Dict[str, Any]:
    """将本轮关键信息收敛为结构化 dict，确保不会漏掉症状/外观/规格/确认结果。"""
    entry: Dict[str, Any] = {
        "user_text": user_text,
        "intent": extracted.get("intent"),
        "symptom": extracted.get("symptom"),
        "appearance_terms": extracted.get("appearance_terms") or [],
        "strength_mg": extracted.get("strength_mg"),
        "candidates_count": len(candidates),
        "resolved": bool(resolved_med),
        "resolved_name": resolved_med.get("name") if resolved_med else None,
        "resolved_strength_mg": resolved_med.get("strength_mg") if resolved_med else None,
        "resolved_form": resolved_med.get("form") if resolved_med else None,
        "resolved_appearance": resolved_med.get("appearance") if resolved_med else None,
        "followup": followup or ""
    }

    # 为了后续快速对比，再存一点候选名（最多6条）
    entry["candidate_names"] = list({c.get("name", "") for c in candidates[:6]})
    return entry

def memory_to_hidden_context(entries: List[Dict[str, Any]]) -> str:
    """把最近若干条结构化记忆压缩成可读的提示文本，给模型但不展示给用户。"""
    lines = []
    for e in entries[-MAX_MEMORY_KEEP:]:
        base = []
        if e.get("symptom"):
            base.append(f"症状:{e['symptom']}")
        if e.get("appearance_terms"):
            base.append(f"外观:{'、'.join(map(str, e['appearance_terms']))}")
        if e.get("strength_mg"):
            base.append(f"规格≈{e['strength_mg']}mg")
        if e.get("resolved"):
            base.append(f"已确认:{e['resolved_name']}")
        else:
            # 多候选时提示：模型要继续澄清
            cc = e.get("candidates_count", 0)
            if cc > 1:
                base.append(f"{cc}候选，需澄清")
        if base:
            lines.append("；".join(base))
    return "\n".join(lines)


# ----------------- 与模型交互（含隐藏记忆注入） -----------------
def extract_query(client: OpenAI, user_text: str, hidden_memory: str) -> Dict[str, Any]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if hidden_memory:
        messages.append({"role": "system", "content": f"以下是之前对话的结构化总结（仅供你参考，对用户不可见）：\n{hidden_memory}"})
    messages.append({"role": "user", "content": f"请抽取：{user_text}"})

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.0,
        messages=messages
    )
    content = (resp.choices[0].message.content or "").strip()
    data = safe_json_loads(content)
    # 兜底字段
    data.setdefault("intent", "general_query")
    data.setdefault("symptom", None)
    data.setdefault("appearance_terms", [])
    data.setdefault("strength_mg", None)
    data.setdefault("other", "")
    return data

def ask_followup(client: OpenAI, user_text: str, candidates: List[Dict[str, Any]], hidden_memory: str) -> str:
    lines = [brief(c) for c in candidates[:6]]  # 最多给6条，避免提示太长
    context = "候选：\n" + ("\n".join(f"- {ln}" for ln in lines) if lines else "（目前没有候选）")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if hidden_memory:
        messages.append({"role": "system", "content": f"以下是之前对话的结构化总结（仅供你参考，对用户不可见）：\n{hidden_memory}"})
    messages.append({"role": "user", "content": f"{context}\n请针对用户：{user_text}\n生成一句中文澄清问题，用于区分这些候选。只输出问题本句。"})

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=messages
    )
    return (resp.choices[0].message.content or "").strip()


# ----------------- 主流程 -----------------
def main():
    client = OpenAI(api_key=API_KEY)
    db = load_db()
    memories: List[Dict[str, Any]] = load_memory_struct()  # 历史结构化记忆

    print(f"[模型] {MODEL}")
    print("[提示] 可描述用途/症状、外观（颜色/形状/刻印/剂型）、或规格（如500mg/一天几次）。输入 /exit 退出。")
    print("-" * 50)

    while True:
        try:
            user = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user:
            continue
        if user.lower() in {"/exit","exit","quit","/q"}:
            print("再见！")
            break

        try:
            # 取最近若干条结构化记忆注入上下文
            hidden = memory_to_hidden_context(memories)

            # 第一步：抽取结构化查询
            q = extract_query(client, user, hidden)
            print(f"[解析] intent={q['intent']} symptom={q['symptom']} appearance={q['appearance_terms']} strength={q['strength_mg']}")

            # 第二步：本地检索
            cands = search_candidates(q, db)

            resolved = None
            follow_text = ""

            if not cands:
                # 0 命中 → 让模型生成追问
                follow_text = ask_followup(client, user, [], hidden)
                print(f"助理：{follow_text}\n")

            elif len(cands) == 1:
                # 1 命中 → 直接给答案（若问剂量就重点答剂量）
                resolved = cands[0]
                print("[匹配到 1 种药品]")
                print(f"- 名称：{resolved['name']}")
                print(f"- 规格：{resolved['strength_mg']}mg" if resolved.get("strength_mg") else "- 规格：无固定规格/复方")
                print(f"- 剂型：{resolved['form']}")
                print(f"- 外观：{resolved['appearance']}")
                print(f"- 适用症状：{', '.join(resolved['symptoms'])}")
                print(f"- 推荐用量：{resolved['dosage']}\n")

            else:
                # 多命中 → 让模型生成澄清问题
                print(f"[匹配到 {len(cands)} 种药品，需澄清]")
                for i, m in enumerate(cands[:6], 1):
                    print(f"{i}. {brief(m)}")
                follow_text = ask_followup(client, user, cands, hidden)
                print(f"助理：{follow_text}\n")

            # —— 本轮结束：写入结构化记忆（不会漏掉关键信息） ——
            entry = make_memory_entry(
                user_text=user,
                extracted=q,
                candidates=cands,
                resolved_med=resolved,
                followup=follow_text
            )
            memories.append(entry)
            save_memory_struct(memories)

        except Exception as e:
            print(f"\n[错误] {e}\n", file=sys.stderr)

if __name__ == "__main__":
    main()

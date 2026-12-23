"""Streamlit review workbench for the /v3 API.

Run: ``uv run --group ui streamlit run src/fraud_detection/workbench.py``

The workbench only talks HTTP to the API (``FRAUD_API_URL``, default http://127.0.0.1:8000),
so it works the same against a local Uvicorn process or the Docker Compose stack.
"""

import json
import os
import time
from typing import Any
from uuid import uuid4

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.environ.get("FRAUD_API_KEY", "")
POLL_SECONDS = 120

STATUS_LABELS = {
    "INVESTIGATING": "🔎 调查中",
    "RESUMING": "🔄 恢复中",
    "PENDING_OTP": "📱 待 OTP 验证",
    "PENDING_REVIEW": "🧑‍⚖️ 待人工复核",
    "COMPLETED": "✅ 已完成",
    "FAILED": "⚠️ 失败",
}
TIER_LABELS = {
    "ALLOW": "放行",
    "STEP_UP_OTP": "OTP 验证",
    "DECLINE": "拒绝",
    "HUMAN_REVIEW": "人工复核",
}
LANE_LABELS = {"FAST_ALLOW": "快速放行", "FAST_BLOCK": "快速拦截", "INVESTIGATE": "灰区调查"}
DIRECTION_LABELS = {"RISK": "风险", "MITIGATING": "反向证据", "MISSING": "数据缺失"}
DOMAIN_LABELS = {
    "behavior": "消费行为与金额",
    "geo": "地理位置",
    "device": "设备与关联账户",
    "merchant": "商户",
}
VARIANT_LABELS = {
    "rules_only": "纯规则",
    "single_agent": "单 Agent",
    "single_agent_critic": "单 Agent + Critic",
    "multi_agent": "多 Agent",
    "multi_agent_critic": "多 Agent + Critic",
}
# Validated single-series color (dataviz reference palette, slot 1) per theme.
SERIES_COLOR = {"light": "#2a78d6", "dark": "#3987e5"}


class ApiError(RuntimeError):
    pass


def api(method: str, path: str, **kwargs: Any) -> Any:
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        response = httpx.request(
            method, f"{API_URL}{path}", headers=headers, timeout=30.0, **kwargs
        )
    except httpx.HTTPError as exc:
        raise ApiError(f"无法连接 API {API_URL}：{exc}") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise ApiError(f"{response.status_code}：{detail}")
    return response.json()


def show_error(exc: Exception) -> None:
    st.error(str(exc))


# ---------------------------------------------------------------------------------------
# Decision detail
# ---------------------------------------------------------------------------------------


def factors_table(factors: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "因子": f["factor_id"],
                "类别": f["category"],
                "分值": f["score_delta"],
                "说明": f["description"],
            }
            for f in factors
        ]
    )


def render_investigation(report: dict[str, Any]) -> None:
    st.caption(
        f"规划：{report['plan']['rationale']}　|　{report['rounds']} 轮，"
        f"覆盖率 {report['coverage']:.0%}，LLM 调用 {report['llm_calls']} 次，"
        f"工具 {report['tool_calls']} 次，tokens {report['token_usage']['total_tokens']}，"
        f"{report['duration_ms'] / 1000:.1f}s，模型 {report['model']}"
    )
    if report["degraded"]:
        st.warning(f"调查降级：{', '.join(report['degraded_reasons'])}")
    latest: dict[str, dict[str, Any]] = {}
    for expert in report["reports"]:
        if expert["domain"] not in latest or expert["round"] >= latest[expert["domain"]]["round"]:
            latest[expert["domain"]] = expert
    for domain, expert in latest.items():
        if not expert["findings"] and expert["status"] == "OK" and not expert["evidence"]:
            continue
        title = (
            f"{DOMAIN_LABELS.get(domain, domain)} · {expert['status']} · "
            f"{len(expert['findings'])} 条发现"
        )
        with st.expander(title, expanded=bool(expert["findings"])):
            if expert.get("summary"):
                st.write(expert["summary"])
            for finding in expert["findings"]:
                direction = DIRECTION_LABELS.get(finding["direction"], finding["direction"])
                refs = " ".join(f"`{ref}`" for ref in finding["evidence_refs"])
                st.markdown(
                    f"- **{direction} · {finding['severity']}**　{finding['claim']}　{refs}"
                )
            dropped = len(expert.get("rejected_findings", [])) + expert.get("malformed_findings", 0)
            if dropped:
                st.caption(f"引用无效或格式错误而被丢弃的发现：{dropped} 条")
            if expert.get("error"):
                st.caption(f"错误：{expert['error']}")
            if expert["evidence"]:
                ref = st.selectbox(
                    "查看证据原文",
                    [record["ref"] for record in expert["evidence"]],
                    key=f"evidence-{report['transaction_id']}-{domain}",
                )
                record = next(r for r in expert["evidence"] if r["ref"] == ref)
                st.caption(f"来源工具：{record['tool']}")
                st.json(record["output"], expanded=False)


def render_fusion(fusion: dict[str, Any]) -> None:
    st.write(
        f"**{fusion['route_score']}**（路由分） "
        f"{fusion['evidence_adjustment']:+d}（证据调整） = **{fusion['final_score']}**"
        f"　·　版本 {fusion['version']}　·　证据覆盖率 {fusion['confidence']:.0%}"
    )
    if fusion["contributions"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "领域": DOMAIN_LABELS.get(c["domain"], c["domain"]),
                        "风险分": c["risk_points"],
                        "反向分": c["mitigating_points"],
                        "该领域路由分": c.get("route_points", 0),
                        "净调整": c["net"],
                        "计分发现": c["counted_findings"],
                        "复述路由": c["restated_findings"],
                    }
                    for c in fusion["contributions"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    st.caption(
        "每个领域只取最强的一条风险证据和反向证据；反向证据只能抵消本领域的风险；总调整幅度 ±30。"
    )


def render_critic(critic: dict[str, Any]) -> None:
    verdict = "通过" if critic["passed"] else "质疑（升级人工复核）"
    st.write(
        f"结论：**{verdict}**　·　复核关键发现 {critic['checked_findings']} 条　·　"
        f"LLM 复核：{'是' if critic['llm_reviewed'] else '否'}"
    )
    if critic.get("score_without_contested") is not None:
        st.caption(f"去掉被质疑的发现后，融合分为 {critic['score_without_contested']}")
    if critic.get("error"):
        st.warning(f"复核失败，按质疑处理：{critic['error']}")
    if critic["issues"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "领域": DOMAIN_LABELS.get(i["domain"], i["domain"]),
                        "发现序号": i["finding_index"],
                        "类型": i["kind"],
                        "说明": i["detail"],
                    }
                    for i in critic["issues"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("没有发现问题。")


def render_actions(result: dict[str, Any]) -> None:
    transaction_id = result["transaction_id"]
    if result["status"] == "PENDING_OTP":
        st.info("持卡人需要完成 OTP 验证。演示中由你模拟验证结果。")
        left, right = st.columns(2)
        for column, passed, label in ((left, True, "OTP 通过"), (right, False, "OTP 失败")):
            if column.button(label, key=f"otp-{transaction_id}-{passed}", use_container_width=True):
                try:
                    api("POST", f"/v3/investigations/{transaction_id}/otp", json={"passed": passed})
                    st.rerun()
                except ApiError as exc:
                    show_error(exc)
    elif result["status"] == "PENDING_REVIEW":
        with st.form(f"review-{transaction_id}"):
            st.write("人工复核")
            reviewer = st.text_input("复核人 ID", value="analyst-01")
            reason = st.text_area("理由", placeholder="例如：已电话联系持卡人确认非本人交易")
            left, right, _ = st.columns([1, 1, 4])
            approve = left.form_submit_button("批准（放行）", use_container_width=True)
            reject = right.form_submit_button("拒绝", use_container_width=True)
        if approve or reject:
            if not reason.strip():
                st.warning("请填写理由")
                return
            body = {
                "action": "APPROVE" if approve else "REJECT",
                "reviewer_id": reviewer,
                "reason": reason,
            }
            try:
                api("POST", f"/v3/investigations/{transaction_id}/review", json=body)
                st.rerun()
            except ApiError as exc:
                show_error(exc)


def render_decision(result: dict[str, Any]) -> None:
    route = result["route"]
    fusion = result.get("fusion")
    st.subheader(f"交易 {result['transaction_id']}")
    tier = result.get("recommended_tier")
    outcome = {"APPROVED": "放行", "DECLINED": "拒绝"}.get(result.get("outcome") or "", "—")
    facts = [
        ("状态", STATUS_LABELS.get(result["status"], result["status"])),
        ("路由", f"{LANE_LABELS.get(result['lane'], result['lane'])} · {route['score']} 分"),
        ("融合分", str(fusion["final_score"]) if fusion else "—"),
        ("建议", TIER_LABELS.get(tier, "—") if tier else "—"),
        (
            "结论",
            f"{outcome}（{result['decision_source']}）" if result.get("outcome") else "待定",
        ),
    ]
    for column, (label, value) in zip(st.columns(len(facts)), facts, strict=True):
        column.caption(label)
        column.markdown(f"**{value}**")
    for reason in result.get("tier_reasons", []):
        st.write(f"• {reason}")
    if result.get("review"):
        review = result["review"]
        st.caption(f"复核人 {review['reviewer_id']}：{review['action']}，理由：{review['reason']}")
    if result.get("otp_passed") is not None:
        st.caption(f"OTP 验证：{'通过' if result['otp_passed'] else '未通过'}")
    if result.get("error"):
        st.error(result["error"])
    render_actions(result)

    tabs = st.tabs(["路由因子", "调查发现", "融合分解", "Critic 复核", "原始 JSON"])
    with tabs[0]:
        st.caption(route["reason"])
        if route["factors"]:
            st.dataframe(factors_table(route["factors"]), hide_index=True, use_container_width=True)
        if route["hard_rules"]:
            st.warning(f"命中硬规则：{', '.join(route['hard_rules'])}")
    with tabs[1]:
        if result.get("investigation"):
            render_investigation(result["investigation"])
        else:
            st.caption("该交易在路由层直接决定，没有进入调查。")
    with tabs[2]:
        if fusion:
            render_fusion(fusion)
        else:
            st.caption("没有融合结果。")
    with tabs[3]:
        if result.get("critic"):
            render_critic(result["critic"])
        else:
            st.caption("没有复核结果。")
    with tabs[4]:
        st.json(result, expanded=False)


def poll_decision(transaction_id: str) -> dict[str, Any] | None:
    deadline = time.monotonic() + POLL_SECONDS
    with st.status("后台调查中…", expanded=False) as status:
        while time.monotonic() < deadline:
            try:
                result: dict[str, Any] = api("GET", f"/v3/investigations/{transaction_id}")
            except ApiError:
                time.sleep(1)
                continue
            if result["status"] not in {"INVESTIGATING", "RESUMING"}:
                status.update(label=STATUS_LABELS.get(result["status"], "完成"), state="complete")
                return result
            time.sleep(2)
        status.update(label="调查仍在进行，可稍后在「最近决策」中查看", state="error")
    return None


# ---------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------


def page_submit() -> None:
    st.header("提交交易")
    st.caption("交易先经过网关与毫秒级路由；灰区交易在后台进入调查，页面会自动轮询结果。")
    try:
        scenarios = api("GET", "/v3/scenarios")
    except ApiError as exc:
        show_error(exc)
        return
    names = [s["name"] for s in scenarios]
    name = st.selectbox(
        "演示场景",
        names,
        format_func=lambda n: (
            f"{n} — {next(s['description'] for s in scenarios if s['name'] == n)}"
        ),
    )
    transaction = next(s["transaction"] for s in scenarios if s["name"] == name)
    fresh = st.checkbox(
        "使用新的交易 ID",
        value=True,
        help="同一交易 ID 只会决策一次（幂等）；勾选后可重复演示同一场景。",
    )
    text = st.text_area(
        "交易 JSON（可编辑）", json.dumps(transaction, ensure_ascii=False, indent=2), height=260
    )
    if st.button("提交", type="primary"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            st.error(f"JSON 格式错误：{exc}")
            return
        if fresh:
            payload["transaction_id"] = f"{payload['transaction_id']}-{uuid4().hex[:6]}"
        try:
            response = api("POST", "/v3/transactions", json=payload)
        except ApiError as exc:
            show_error(exc)
            return
        st.session_state["selected"] = payload["transaction_id"]
        route = response["route"]
        st.success(
            f"网关结果：{response['decision']}　·　{LANE_LABELS.get(route['lane'], route['lane'])}"
            f"　·　评分 {route['score']}　·　路由耗时 {route['latency_ms']}ms"
            + ("（幂等重放）" if response["idempotent_replay"] else "")
        )
    selected = st.session_state.get("selected")
    if selected:
        result = poll_decision(selected)
        if result:
            render_decision(result)


def page_queue() -> None:
    st.header("待处理队列")
    try:
        items = api("GET", "/v3/reviews", params={"limit": 50})
    except ApiError as exc:
        show_error(exc)
        return
    if not items:
        st.info("没有等待 OTP 或人工复核的交易。")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "交易": i["transaction_id"],
                    "状态": STATUS_LABELS.get(i["status"], i["status"]),
                    "融合分": i["final_score"],
                    "理由": "；".join(i["tier_reasons"]),
                }
                for i in items
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    choice = st.selectbox("打开", [i["transaction_id"] for i in items])
    try:
        render_decision(api("GET", f"/v3/investigations/{choice}"))
    except ApiError as exc:
        show_error(exc)


def page_recent() -> None:
    st.header("最近决策")
    try:
        items = api("GET", "/v3/decisions", params={"limit": 50})
    except ApiError as exc:
        show_error(exc)
        return
    if not items:
        st.info("还没有决策记录。")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "交易": r["transaction_id"],
                    "状态": STATUS_LABELS.get(r["status"], r["status"]),
                    "路由": LANE_LABELS.get(r["lane"], r["lane"]),
                    "融合分": r["fusion"]["final_score"] if r.get("fusion") else None,
                    "建议": TIER_LABELS.get(r.get("recommended_tier") or "", "—"),
                    "结论": r.get("outcome") or "—",
                    "来源": r.get("decision_source") or "—",
                    "更新时间": r["updated_at"][:19].replace("T", " "),
                }
                for r in items
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    default = st.session_state.get("selected")
    ids = [r["transaction_id"] for r in items]
    choice = st.selectbox("打开", ids, index=ids.index(default) if default in ids else 0)
    render_decision(next(r for r in items if r["transaction_id"] == choice))


def cost_chart(variants: list[dict[str, Any]]) -> Any:
    theme = getattr(getattr(st.context, "theme", None), "type", None) or "light"
    data = pd.DataFrame(
        [
            {
                "方案": VARIANT_LABELS.get(v["variant"], v["variant"]),
                "每笔期望成本": v["expected_cost_per_txn"],
                "标签": f"${v['expected_cost_per_txn']:.2f}",
                "拦截率": f"{v['fraud_blocked_rate']:.1%}",
                "误拒率": f"{v['false_decline_rate']:.1%}",
            }
            for v in variants
        ]
    )
    order = list(data["方案"])
    base = alt.Chart(data).encode(
        y=alt.Y("方案:N", sort=order, title=None),
        x=alt.X(
            "每笔期望成本:Q",
            title="每笔灰区交易的期望成本（美元）",
            axis=alt.Axis(format="$.2f", tickCount=6),
        ),
        tooltip=["方案", alt.Tooltip("每笔期望成本:Q", format="$.2f"), "拦截率", "误拒率"],
    )
    bars = base.mark_bar(
        size=18, cornerRadiusEnd=4, color=SERIES_COLOR.get(theme, SERIES_COLOR["light"])
    )
    labels = base.mark_text(align="left", dx=6).encode(text="标签:N")
    return (bars + labels).properties(height=44 * len(order))


def page_eval() -> None:
    st.header("评估结果")
    try:
        runs = api("GET", "/v3/evaluations")
    except ApiError as exc:
        show_error(exc)
        return
    if not runs:
        st.info(
            "还没有评估结果。运行 `uv run fraud-detection eval agents --run-name <名称>` 生成。"
        )
        return
    default = runs.index("d5-critic") if "d5-critic" in runs else len(runs) - 1
    run = st.selectbox("评估运行", runs, index=default)
    summary = api("GET", f"/v3/evaluations/{run}")
    t = summary["thresholds"]
    st.caption(
        f"{summary['records']} 笔灰区交易（欺诈与正常各半）；灰区真实欺诈率 "
        f"{summary['gray_prevalence']:.2%}；成本按真实欺诈率加权。"
        f"档位阈值：放行 < {t['decision_allow_below']}，OTP < {t['decision_otp_below']}，"
        f"拒绝 ≥ {t['decision_decline_at']}"
    )
    variants = summary["variants"]
    st.altair_chart(cost_chart(variants), use_container_width=True)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "方案": VARIANT_LABELS.get(v["variant"], v["variant"]),
                    "欺诈拦截率": f"{v['fraud_blocked_rate']:.1%}",
                    "正常误拒率": f"{v['false_decline_rate']:.1%}",
                    "人工复核率": f"{v['review_rate']:.1%}",
                    "OTP 率": f"{v['otp_rate']:.1%}",
                    "期望成本/笔": f"${v['expected_cost_per_txn']:.2f}",
                    "tokens/笔": v["avg_tokens"],
                    "p50 延迟": f"{v['latency_p50_ms'] / 1000:.1f}s",
                }
                for v in variants
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    with st.expander("阈值扫描（样本内）"):
        for sweep in summary.get("threshold_sweep", []):
            name = VARIANT_LABELS.get(sweep["variant"], sweep["variant"])
            st.write(
                f"{name}：{sweep['best_thresholds']}，"
                f"${sweep['current']['expected_cost_per_txn']:.2f} → "
                f"${sweep['tuned']['expected_cost_per_txn']:.2f}"
            )
    st.caption("方法、迭代过程与局限见 docs/evaluation.md。")


def main() -> None:
    st.set_page_config(page_title="欺诈调查审核工作台", page_icon="🛡️", layout="wide")
    st.sidebar.title("🛡️ 欺诈调查工作台")
    try:
        health = api("GET", "/healthz")
        st.sidebar.success(f"API 在线 · {health['mode']} · {health['model']}")
    except ApiError as exc:
        st.sidebar.error(str(exc))
    st.sidebar.caption(f"API：{API_URL}")
    pages = {
        "提交交易": page_submit,
        "待处理队列": page_queue,
        "最近决策": page_recent,
        "评估结果": page_eval,
    }
    choice = st.sidebar.radio("页面", list(pages))
    st.sidebar.caption("仅用于概念验证，不构成真实金融决策。")
    pages[choice]()


main()

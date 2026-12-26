import json
import sqlite3
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flowevo.config import settings
from flowevo.engine import CMLRAEngine
from flowevo.investigator import run_investigation
from flowevo.schemas import ApprovalRequest, ModelVersionInfo
from flowevo.store import FlowEvoStore

st.set_page_config(page_title="FlowEvo 控制台", layout="wide")
st.title("FlowEvo：会持续学习的加密流量分析助手")

store = FlowEvoStore(settings.SQLITE_PATH)
if "engine" not in st.session_state:
    st.session_state["engine"] = CMLRAEngine(settings, store)
engine: CMLRAEngine = st.session_state["engine"]
engine.store = store
if engine._quarantine_npy.exists():
    cur_mtime = engine._quarantine_npy.stat().st_mtime
    if st.session_state.get("quarantine_mtime") != cur_mtime:
        engine._load_quarantine_cache()
        st.session_state["quarantine_mtime"] = cur_mtime
        st.session_state.pop("proj_cache_key", None)

with st.sidebar:
    st.subheader("服务端点")
    st.code(
        f"快路径 Data Plane: {settings.DATA_PLANE_URL}\n"
        f"MCP 工具服务:      {settings.MCP_SERVER_URL}\n"
        f"SQLite 数据库:     {settings.SQLITE_PATH}"
    )
    try:
        resp = httpx.get(f"{settings.DATA_PLANE_URL}/health", timeout=1.5)
        if resp.status_code == 200:
            st.success("快路径服务在线")
            st.json(resp.json())
        else:
            st.warning(f"快路径 HTTP {resp.status_code}")
    except Exception:
        st.info("快路径未启动（当前直读 SQLite 与本地隔离池）")

    min_cluster_size = st.number_input(
        "HDBSCAN 最小簇规模",
        min_value=5,
        max_value=200,
        value=settings.MIN_CLUSTER_SIZE,
    )
    st.divider()
    st.subheader("一键演示场景")
    if st.button("1. 注入 25% 空流预处理故障"):
        prod_cur = store.get_version("production")
        store.record_prediction_batch(
            batch_id="demo_fault_batch",
            model_version=prod_cur.version if prod_cur else "v1.1",
            total_flows=400,
            known_flows=300,
            unknown_flows=100,
            class_distribution={"C0": 180, "C1": 120, "unknown": 100},
            mean_latency_ms=0.09,
            empty_flow_rate=0.25,
            truncated_rate=0.02,
        )
        store.log_event("demo_fault_injected", {"empty_flow_rate": 0.25})
        st.rerun()
    if st.button("2. 模拟遗忘超标自动回滚"):
        prod_cur = store.get_version("production")
        parent_v = prod_cur.version if prod_cur else "v1.1"
        sim_idx = int(st.session_state.get("sim_rollback_idx", 1))
        st.session_state["sim_rollback_idx"] = sim_idx + 1
        bad_v = f"v1.2-sim-bad-{sim_idx}"
        store.register_version(
            ModelVersionInfo(
                version=bad_v,
                parent_version=parent_v,
                stage=(prod_cur.stage + 1) if prod_cur else 2,
                seen_classes=list(range(10)),
                class_names={i: f"C{i}" for i in range(10)},
                model_path=prod_cur.model_path if prod_cur else "",
                memory_path=prod_cur.memory_path if prod_cur else "",
                storage_bytes=prod_cur.storage_bytes if prod_cur else 0,
                status="rolled_back",
                metrics={"old_acc": 0.8808, "new_acc": 0.912, "old_to_new_error_rate": 0.1581},
            )
        )
        store.log_event(
            "model_rollback",
            {"version": bad_v, "reason": "old_acc_drop=7.89pp exceeds limit 2.00pp"},
        )
        st.rerun()

health = engine.get_traffic_health("latest")
prod = store.get_version("production")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("当前线上版本", prod.version if prod else "未初始化")
c2.metric("累计流量数", health.total_flows)
c3.metric("未知流量占比", f"{health.unknown_ratio * 100:.2f}%")
c4.metric("隔离池样本数", health.quarantine_size)
c5.metric("预处理故障", "异常" if health.preprocessing_anomaly else "正常")

if health.preprocessing_anomaly:
    st.error(
        f"检测到预处理异常（空流率 {health.empty_flow_rate * 100:.1f}%，"
        f"截断率 {health.truncated_rate * 100:.1f}%），已建议暂停增量更新。"
    )

tab_main, tab_ai, tab_models = st.tabs(
    ["流量监控与闭环演进", "AI 流量调查助手", "模型中心与审计日志"]
)

with tab_main:
    left, right = st.columns(2)
    with left:
        st.subheader("流量类别分布")
        if health.class_distribution:
            dist_df = pd.DataFrame(
                [{"类别": k, "样本数": v} for k, v in sorted(health.class_distribution.items())]
            )
            st.bar_chart(dist_df.set_index("类别"))
        else:
            st.info("暂无预测批次记录。")

    with right:
        st.subheader("未知流量簇发现（HDBSCAN）")
        if st.button("执行隔离池聚类"):
            report = engine.cluster_quarantine(min_cluster_size=int(min_cluster_size))
            st.session_state["cluster_report"] = report.model_dump()
        rep = st.session_state.get("cluster_report")
        if rep:
            st.caption(
                f"隔离池总数：{rep['quarantine_total']} | 噪声点数：{rep['noise_count']} | "
                f"发现簇数：{len(rep['clusters'])}"
            )
            if rep["clusters"]:
                df_cl = pd.DataFrame(rep["clusters"]).rename(
                    columns={
                        "cluster_id": "簇 ID",
                        "size": "样本数",
                        "compactness": "紧密度",
                        "nearest_known_class": "最近已知类",
                        "nearest_known_distance": "原型余弦距离",
                        "suggested_kind": "建议类型",
                    }
                )
                st.dataframe(
                    df_cl[["簇 ID", "样本数", "紧密度", "最近已知类", "原型余弦距离", "建议类型"]],
                    use_container_width=True,
                )
        else:
            st.info("点击「执行隔离池聚类」，对隔离池中的 2048 维特征执行 HDBSCAN 聚类。")

    if engine._quarantine_embeddings:
        st.subheader("隔离池特征二维投影可视化（PCA / t-SNE）")
        proj_method = st.radio("降维方法", ["PCA（极速）", "t-SNE"], horizontal=True)
        cache_key = f"{proj_method}_{int(min_cluster_size)}_{len(engine._quarantine_embeddings)}"
        if st.session_state.get("proj_cache_key") != cache_key:
            from sklearn.decomposition import PCA

            mat = np.stack(engine._quarantine_embeddings, axis=0)
            labels_full = engine.ood._run_clustering(
                engine.ood._l2_normalize(mat.astype(np.float32)),
                int(min_cluster_size),
            )
            sample_n = min(len(mat), 600)
            mat_s = mat[:sample_n]
            labels_s = labels_full[:sample_n]
            with st.spinner(f"正在计算 {proj_method} 投影（采样 {sample_n} 条流）..."):
                if proj_method == "t-SNE" and sample_n >= 30:
                    from sklearn.manifold import TSNE

                    coords = TSNE(
                        n_components=2,
                        perplexity=min(30, max(5, sample_n // 10)),
                        random_state=42,
                    ).fit_transform(mat_s)
                else:
                    coords = PCA(n_components=2, random_state=42).fit_transform(mat_s)
            st.session_state["proj_df"] = pd.DataFrame(
                {
                    "x": coords[:, 0],
                    "y": coords[:, 1],
                    "聚类": [f"cluster_{c:03d}" if c >= 0 else "噪声" for c in labels_s],
                }
            )
            st.session_state["proj_cache_key"] = cache_key
        st.caption(f"当前方法：{proj_method}（切换单选按钮将自动重新计算并刷新散点图）")
        st.scatter_chart(st.session_state["proj_df"], x="x", y="y", color="聚类")

    st.divider()
    st.subheader("调查证据卡片与人工审批（Human-in-the-Loop）")
    cluster_list = rep["clusters"] if rep else []
    cluster_ids = [c["cluster_id"] for c in cluster_list]
    has_clusters = len(cluster_ids) > 0
    sel_cluster = st.selectbox(
        "选择候选簇",
        cluster_ids if has_clusters else ["（请先执行隔离池聚类）"],
        disabled=not has_clusters,
    )
    sel_info = next((c for c in cluster_list if c["cluster_id"] == sel_cluster), None)

    ev_left, ev_right = st.columns(2)
    with ev_left:
        st.markdown("**历史案例检索证据卡片（带 LRU 缓存）**")
        query_hint = (
            f"{sel_info['suggested_kind']} {sel_info['nearest_known_class']} cluster"
            if sel_info
            else "candidate_new_class compact unknown cluster"
        )
        if st.button("检索相似历史案例"):
            cases, cache_hit = engine.case_retriever.search(query_hint, top_k=3)
            st.session_state["rag_result"] = {
                "cases": cases,
                "cache_hit": cache_hit,
                "stats": engine.case_retriever.cache_stats(),
            }
        rag_res = st.session_state.get("rag_result")
        if rag_res:
            hit_text = "命中" if rag_res["cache_hit"] else "未命中"
            st.caption(
                f"LRU 缓存：`{hit_text}` | 累计命中率：`{rag_res['stats']['hit_rate'] * 100:.1f}%`"
            )
            for item in rag_res["cases"]:
                with st.expander(f"{item['case_id']}：{item['title']}（相似度 {item['similarity']}）"):
                    st.write(f"**摘要：** {item['summary']}")
                    st.write(f"**处置方案：** {item['resolution']}")
        else:
            st.info("点击「检索相似历史案例」，通过带 LRU 缓存的 RAG 检索匹配历史处置经验。")

    with ev_right:
        mapped_data = store.get_cluster_data_ref(sel_cluster) if has_clusters else None
        if has_clusters:
            valid_n = 0
            total_n = sel_info["size"] if sel_info else 0
            if mapped_data and Path(mapped_data).exists() and mapped_data.endswith(".npz"):
                z_info = np.load(mapped_data, allow_pickle=False)
                valid_n = len(z_info["fusion_indices"]) if "fusion_indices" in z_info else 0
            if mapped_data and valid_n < total_n:
                st.warning(f"数据完整度：有效训练特征 {valid_n} / {total_n} 条（缺失 {total_n - valid_n} 条将自动跳过）")
            st.caption(f"关联训练样本映射：`{mapped_data or '未绑定（仅记录审批）'}`")
        with st.form("approval_form"):
            label_input = st.text_input("确认新类别名称", placeholder="例如：C6_new_app", disabled=not has_clusters)
            fp_class = st.text_input("误报归回的已知类（可选）", placeholder="例如：C0", disabled=not has_clusters)
            notes_input = st.text_input("审核备注（可选）", placeholder="填写人工确认依据", disabled=not has_clusters)
            col_a, col_t, col_fp, col_r = st.columns(4)
            approve_btn = col_a.form_submit_button("仅记录批准", disabled=not has_clusters)
            train_btn = col_t.form_submit_button(
                "批准并触发GPU更新",
                disabled=(not has_clusters) or (mapped_data is None) or health.preprocessing_anomaly,
            )
            fp_btn = col_fp.form_submit_button("标记已知类误报", disabled=not has_clusters)
            reject_btn = col_r.form_submit_button("驳回该簇", disabled=not has_clusters)

            if approve_btn:
                if not label_input.strip():
                    st.warning("请先填写「确认新类别名称」后再点击批准。")
                else:
                    req = ApprovalRequest(
                        request_id=f"req_{sel_cluster}",
                        cluster_id=sel_cluster,
                        proposed_label=label_input.strip(),
                        decision="approved",
                        notes=notes_input.strip(),
                    )
                    store.save_approval(req)
                    store.log_event("approval_approved", req.model_dump())
                    st.success(f"已批准 {sel_cluster} 为新类「{label_input.strip()}」。")
            elif train_btn:
                if not label_input.strip():
                    st.warning("请先填写「确认新类别名称」后再触发增量更新。")
                else:
                    req = ApprovalRequest(
                        request_id=f"req_{sel_cluster}",
                        cluster_id=sel_cluster,
                        proposed_label=label_input.strip(),
                        decision="approved",
                        notes=f"trigger_gpu_update; {notes_input.strip()}",
                    )
                    store.save_approval(req)
                    store.log_event("approval_approved", req.model_dump())
                    with st.spinner("正在调用 pylmy GPU Worker 执行 CM-LRA 单步增量更新与门控校验（约 60 秒）..."):
                        try:
                            upd = engine.incremental_update(
                                base_version="production",
                                new_class_names=[label_input.strip()],
                                new_data_ref=sel_cluster,
                            )
                            gate = engine.evaluate_candidate(upd.candidate_version)
                            action = "promote" if gate.passed else "rollback"
                            active = engine.promote_or_rollback(
                                upd.candidate_version,
                                action,
                                reason="; ".join(gate.reasons) if gate.reasons else "all gates passed",
                            )
                            st.session_state["update_msg"] = {
                                "passed": gate.passed,
                                "text": (
                                    f"候选版本 {upd.candidate_version} 已完成训练（{upd.train_seconds:.1f}s）并执行 "
                                    f"{'上线' if gate.passed else '自动回滚'}，当前线上版本：{active.version} "
                                    f"（旧类掉点 {gate.old_acc_drop*100:.2f}pp，新类准确率 {gate.new_class_acc*100:.2f}%）。"
                                ),
                            }
                            st.rerun()
                        except Exception as exc:
                            st.error(f"增量更新执行失败：{exc}")
            elif fp_btn:
                if not fp_class.strip():
                    st.warning("请先填写「误报归回的已知类」后再标记误报。")
                else:
                    req = ApprovalRequest(
                        request_id=f"req_{sel_cluster}",
                        cluster_id=sel_cluster,
                        proposed_label=fp_class.strip(),
                        decision="rejected",
                        notes=f"false_positive_known_class={fp_class.strip()}; {notes_input.strip()}",
                    )
                    store.save_approval(req)
                    store.log_event("false_positive_feedback", req.model_dump())
                    st.info(f"已将 {sel_cluster} 标记为已知类「{fp_class.strip()}」误报。")
            elif reject_btn:
                req = ApprovalRequest(
                    request_id=f"req_{sel_cluster}",
                    cluster_id=sel_cluster,
                    proposed_label=None,
                    decision="rejected",
                    notes=notes_input.strip(),
                )
                store.save_approval(req)
                store.log_event("approval_rejected", req.model_dump())
                st.warning(f"已驳回候选簇 {sel_cluster}。")

        if st.session_state.get("update_msg"):
            um = st.session_state.pop("update_msg")
            if um["passed"]:
                st.success(um["text"])
            else:
                st.warning(um["text"])

with tab_ai:
    st.subheader("AI 流量调查助手（支持多轮对话与批次趋势对比）")
    st.caption("由大语言模型自主规划并调用流量健康、批次趋势、只读 HDBSCAN 聚类、LRU-RAG 案例库与模型版本工具。")
    q_cols = st.columns(4)
    preset_q = None
    if q_cols[0].button("为什么最近未知流量上升了？"):
        preset_q = "为什么最近未知流量上升了？请对比近期批次趋势、检查健康度与聚类并给出处置建议。"
    if q_cols[1].button("检查当前隔离池是否有值得更新的新类"):
        preset_q = "请检查当前隔离池中的未知簇，结合历史案例判断哪些值得提交人工确认，哪些可能是漂移或故障。"
    if q_cols[2].button("汇总当前模型版本与回滚风险"):
        preset_q = "请查看当前模型版本历史，说明最新线上版本与被回滚版本的差异及建议。"
    if q_cols[3].button("清空多轮对话"):
        st.session_state.pop("inv_history", None)
        st.session_state.pop("inv_turns", None)
        st.rerun()

    user_q = st.text_input("输入调查问题（支持基于上一轮追问，例如：第二个簇具体是什么情况？）", placeholder="输入问题...")
    ask_clicked = st.button("开始自主调查")
    final_q = preset_q or (user_q.strip() if ask_clicked and user_q.strip() else None)
    if final_q:
        with st.spinner("AI 调查助手正在自主调用工具分析中..."):
            try:
                inv = run_investigation(engine, final_q, history=st.session_state.get("inv_history"))
                st.session_state["inv_history"] = inv["history"]
                turns = list(st.session_state.get("inv_turns", []))
                turns.append({"question": final_q, "answer": inv["answer"], "tool_trace": inv["tool_trace"]})
                st.session_state["inv_turns"] = turns
            except Exception as exc:
                st.error(f"AI 调查调用失败：{exc}")

    for turn_idx, turn in enumerate(reversed(st.session_state.get("inv_turns", [])), start=1):
        st.markdown(f"**问题：** {turn['question']}")
        if turn.get("tool_trace"):
            with st.expander(
                f"查看 Agent 自主工具调用轨迹（共 {len(turn['tool_trace'])} 步）",
                expanded=(turn_idx == 1),
            ):
                for idx, step in enumerate(turn["tool_trace"], start=1):
                    st.markdown(f"**Step {idx}：`{step['tool']}`** 参数：`{step['args']}`")
                    if step.get("output_preview"):
                        st.code(step["output_preview"], language="json")
        st.markdown(turn["answer"])
        st.divider()

with tab_models:
    v_col, l_col = st.columns(2)
    with v_col:
        st.subheader("模型版本注册表与应急回滚")
        if settings.SQLITE_PATH.exists():
            with sqlite3.connect(settings.SQLITE_PATH) as conn:
                v_df = pd.read_sql_query(
                    "SELECT version, parent_version, stage, status, storage_bytes, created_at FROM model_versions ORDER BY created_at DESC",
                    conn,
                )
            st.dataframe(
                v_df.rename(
                    columns={
                        "version": "版本",
                        "parent_version": "父版本",
                        "stage": "阶段",
                        "status": "状态",
                        "storage_bytes": "存储字节",
                        "created_at": "创建时间",
                    }
                ),
                use_container_width=True,
            )
            rollback_targets = [
                row["version"]
                for _, row in v_df.iterrows()
                if row["status"] == "archived" and (prod is None or row["version"] != prod.version)
            ]
            if rollback_targets:
                target_v = st.selectbox("选择回滚目标版本", rollback_targets)
                if st.button("一键回滚至选中版本"):
                    try:
                        active = engine.promote_or_rollback(
                            target_v, "promote", reason="manual_emergency_rollback"
                        )
                        st.session_state["rollback_msg"] = f"已将线上版本回滚至 {active.version}。"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"回滚中止：{exc}")
            if st.session_state.get("rollback_msg"):
                st.success(st.session_state.pop("rollback_msg"))
    with l_col:
        st.subheader("最近审计日志")
        if settings.SQLITE_PATH.exists():
            with sqlite3.connect(settings.SQLITE_PATH) as conn:
                l_df = pd.read_sql_query(
                    "SELECT event_type, payload_json, created_at FROM audit_logs ORDER BY id DESC LIMIT 15",
                    conn,
                )
            if not l_df.empty:
                l_df["payload_json"] = l_df["payload_json"].apply(
                    lambda s: json.dumps(json.loads(s), ensure_ascii=False)[:140]
                )
            st.dataframe(
                l_df.rename(
                    columns={
                        "event_type": "事件类型",
                        "payload_json": "详情",
                        "created_at": "时间",
                    }
                ),
                use_container_width=True,
            )

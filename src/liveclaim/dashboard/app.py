"""LiveClaim moderator dashboard (docs/04-he-thong.md §8).

Reads the serving tables in PostgreSQL and media from HDFS. The system flags claims for a person to
decide; it draws no legal conclusion, and the page says so.

    streamlit run src/liveclaim/dashboard/app.py
"""

from __future__ import annotations

import json
import os
import time
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import psycopg
import requests
import streamlit as st
from confluent_kafka import Producer

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://liveclaim:liveclaim@localhost:25432/liveclaim")
WEBHDFS = os.environ.get("WEBHDFS_URL", "http://namenode:9870")
RAW = "hdfs://namenode:8020/liveclaim/raw"
ALERTS_PER_PAGE = 15
# Status colors with a shape and a label, so that a level never rests on color alone.
RISK_ORDER = ["VI_PHAM", "CAN_CAN_CU", "KHONG_RUI_RO"]
RISK_LABEL = {"VI_PHAM": "Violation", "CAN_CAN_CU": "Needs evidence", "KHONG_RUI_RO": "No risk"}
RISK_COLOR = {"Violation": "#d03b3b", "Needs evidence": "#fab219", "No risk": "#8b8b84"}
RISK_SHAPE = {"Violation": "diamond", "Needs evidence": "triangle-up", "No risk": "circle"}
KIND_BADGE = {"HIGH": ":red-badge[:material/report: HIGH]", "MEDIUM": ":orange-badge[:material/warning: MEDIUM]",
              "AUDIENCE": ":violet-badge[:material/forum: AUDIENCE]"}
KINDS = list(KIND_BADGE)
# Viewer intents (T5) in a fixed order, each with a label; the chart has a legend and a tooltip.
INTENT_LABEL = {"HOI_THONG_TIN": "Asks", "Y_DINH_MUA": "Wants to buy", "NGHI_NGO_PHAN_ANH": "Doubts or complains",
                "KHAC": "Other"}
INTENT_COLOR = {"Asks": "#4a7fc1", "Wants to buy": "#3a9a6b", "Doubts or complains": "#c4553a", "Other": "#9a9a92"}


@st.cache_resource
def producer() -> Producer:
    return Producer({"bootstrap.servers": os.environ.get("KAFKA", "kafka:9092")})


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with psycopg.connect(DATABASE_URL) as db, db.cursor() as cursor:
        cursor.execute(sql, params)
        return pd.DataFrame(cursor.fetchall(), columns=[c.name for c in cursor.description])


def execute(sql: str, params: tuple) -> None:
    with psycopg.connect(DATABASE_URL) as db:
        db.execute(sql, params)


@st.cache_data(ttl=3600, max_entries=300, show_spinner=False)
def hdfs_bytes(path: str) -> bytes | None:
    try:
        res = requests.get(f"{WEBHDFS}/webhdfs/v1{urlparse(path).path}?op=OPEN&user.name=root", timeout=10)
    except requests.RequestException:
        return None
    return res.content if res.ok else None


@st.cache_data(ttl=600, show_spinner=False)
def product_names(session_id: str) -> dict[str, str]:
    data = hdfs_bytes(f"{RAW}/{session_id}/catalog.json")
    return {p["code"]: p.get("name") or p["code"] for p in json.loads(data)["products"]} if data else {}


def clock(ms: float | None) -> str:
    if ms is None or pd.isna(ms):
        return "–"
    seconds = int(ms) // 1000
    return f"{seconds // 3600:d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def product_label(session_id: str, code: str | None) -> str:
    if not code or code == "NONE":
        return "no product identified"
    return f"{code} · {product_names(session_id).get(code, 'unknown')[:90]}"


def nearest_frame(session_id: str, t_ms: int) -> bytes | None:
    rows = query("SELECT image_path FROM keyframes WHERE session_id = %s AND t_ms <= %s ORDER BY t_ms DESC LIMIT 1",
                 (session_id, t_ms))
    return hdfs_bytes(rows.image_path[0]) if len(rows) else None


def alert_card(a: pd.Series, channels: dict[str, str]) -> None:
    with st.container(border=True):
        text, media = st.columns([3, 1])
        with text:
            st.markdown(f"{KIND_BADGE.get(a.kind, a.kind)} **{channels.get(a.session_id, a.session_id)}** "
                        f"at {clock(a.end_ms)}, {product_label(a.session_id, a['product'])}")
            if isinstance(a.get("vision"), str) and a.vision != a["product"]:
                st.caption("The product was unsure; reading the frame, the VLM says "
                           + ("it is not in the catalog" if a.vision == "NONE" else product_label(a.session_id, a.vision)))
            if a.kind == "AUDIENCE":
                st.caption(f"{len(a.texts)} viewers doubt or complain about this product within 5 minutes:")
            for claim in a.texts[-5:]:
                st.markdown(f"> {claim}")
            if a.kind != "AUDIENCE":
                assessment(a)
            if a.rules:
                st.caption("Rule cues in the text: " + ", ".join(a.rules))
            audio = hdfs_bytes(f"{RAW}/{a.session_id}/audio/{a.utterance_id}.flac") if a.utterance_id else None
            if audio:
                st.audio(audio, format="audio/flac")
            if a.status == "open":
                confirm, dismiss, _ = st.columns([1, 1, 3])
                if confirm.button("Confirm", key=f"c{a.alert_id}", type="primary", width="stretch"):
                    decide(a, "confirmed")
                if dismiss.button("Dismiss", key=f"d{a.alert_id}", width="stretch"):
                    decide(a, "dismissed")
            else:
                st.caption(f"Reviewed: {a.status}")
        with media:
            frame = nearest_frame(a.session_id, int(a.end_ms))
            if frame:
                st.image(frame, width="stretch")


def assessment(a: pd.Series) -> None:
    if pd.isna(a.assessed_source):
        st.caption(":material/hourglass_top: Legal assessment in progress.")
        return
    agreement = ("Claim model and precedents agree" if a.agree else
                 f"Claim model says {RISK_LABEL.get(a.t2_risk, a.t2_risk)}, precedents say {RISK_LABEL.get(a.vote_risk, a.vote_risk)}: check closely")
    st.markdown(f"**Assessment: {RISK_LABEL.get(a.assessed_risk, a.assessed_risk)}**")
    st.caption(agreement)
    if a.reviewed_reason:
        st.markdown(f"Reviewed reason for a close claim, *{a.reviewed_claim}*: {a.reviewed_reason}")
    if a.assessed_source == "pending":
        st.caption(":material/edit_note: AI draft of the reason is being written.")
    elif a.assessed_source == "on_request":
        if st.button("Draft a reason with AI (about 30 s)", key=f"r{a.alert_id}", icon=":material/edit_note:"):
            request_draft(a.alert_id)
    elif a.assessed_source != "precedent":
        st.caption(f"AI draft, not reviewed: {a.reason}")
    if a.articles:
        with st.expander("Provisions to check, verbatim"):
            for item in a.articles:
                note = " *(force under verification)*" if item.get("status") == "check" else ""
                st.markdown(f"**{item['citation']}**{note}\n\n{item['text']}")
    if a.precedents:
        with st.expander("Similar reviewed claims"):
            for p in a.precedents:
                st.markdown(f"{RISK_LABEL.get(p['risk'], p['risk'])} · similarity {p['score']:.2f} · {p['source']}: {p['text']}")


def request_draft(alert_id: str) -> None:
    """The LLM writes the sentence only when a moderator asks (DRAFT_MODE=on_demand)."""
    from liveclaim.services.drafts import ALERT_JSON, MARK_REQUESTED, draft_request

    rows = query(f"SELECT {ALERT_JSON}::text AS alert FROM alerts a WHERE a.alert_id = %s", (alert_id,))
    if rows.empty:
        return
    now = int(time.time() * 1000)
    request = draft_request(json.loads(rows.alert[0]), now)
    producer().produce("lc.draft_request", key=request["session_id"], value=json.dumps(request, ensure_ascii=False).encode())
    producer().flush(5)
    execute(MARK_REQUESTED, (now, alert_id))
    st.rerun()


def decide(a: pd.Series, status: str) -> None:
    """The decision closes the alert and becomes a precedent: a dismissed claim counts as no risk."""
    execute("UPDATE alerts SET status = %s, reviewed_at = now() WHERE alert_id = %s", (status, a.alert_id))
    if a.kind == "AUDIENCE":  # viewers' comments are no claim: they never become a precedent
        st.rerun()
    risk = (a.assessed_risk if not pd.isna(a.assessed_risk) else a.risk) if status == "confirmed" else "KHONG_RUI_RO"
    decision = {"alert_id": a.alert_id, "texts": list(a.texts), "risk": risk, "rules": list(a.rules), "status": status}
    producer().produce("lc.review", key=a.session_id, value=json.dumps(decision, ensure_ascii=False).encode())
    producer().flush(5)
    st.rerun()


def page_alerts() -> None:
    st.title("Alert queue")
    st.info("LiveClaim flags claims for a person to decide. It does not draw legal conclusions.", icon=":material/gavel:")
    channels = dict(query("SELECT session_id, channel_code FROM sessions").itertuples(index=False))
    left, right = st.columns(2)
    status = left.segmented_control("Status", ["open", "confirmed", "dismissed"], default="open")
    kinds = right.multiselect("Kind", KINDS, default=KINDS)
    alerts = query("""SELECT a.*, s.risk AS assessed_risk, s.reason, s.source AS assessed_source, s.articles, s.precedents,
                             s.t2_risk, s.vote_risk, s.agree, s.reviewed_reason, s.reviewed_claim
                      FROM alerts a LEFT JOIN assessments s USING (alert_id)
                      WHERE a.status = %s AND a.kind = ANY(%s) ORDER BY a.created_ms DESC LIMIT %s""",
                   (status or "open", kinds, ALERTS_PER_PAGE))
    if alerts.empty:
        st.write("Nothing here.")
    for _, alert in alerts.iterrows():
        alert_card(alert, channels)


def page_sessions() -> None:
    st.title("Monitored sessions")
    rows = query("""
        SELECT s.channel_code AS channel, s.group_name AS group, s.title, s.last_ms, s.ended,
               COUNT(DISTINCT c.claim_id) AS claims,
               COUNT(DISTINCT c.claim_id) FILTER (WHERE c.risk = 'VI_PHAM') AS violations,
               (SELECT COUNT(*) FROM alerts a WHERE a.session_id = s.session_id AND a.status = 'open') AS open_alerts
        FROM sessions s LEFT JOIN claims c USING (session_id)
        GROUP BY s.session_id ORDER BY s.ended, s.channel_code""")
    tiles = st.columns(4)
    tiles[0].metric("Sessions", len(rows))
    tiles[1].metric("Live now", int((~rows.ended).sum()) if len(rows) else 0)
    tiles[2].metric("Claims", int(rows.claims.sum()) if len(rows) else 0)
    tiles[3].metric("Open alerts", int(rows.open_alerts.sum()) if len(rows) else 0)
    if len(rows):
        rows["session time"] = rows.pop("last_ms").map(clock)
        st.dataframe(rows, hide_index=True, width="stretch")


def page_timeline() -> None:
    st.title("Session timeline")
    sessions = query("SELECT session_id, channel_code FROM sessions ORDER BY channel_code, session_id")
    if sessions.empty:
        st.write("No sessions yet.")
        return
    labels = dict(sessions.itertuples(index=False))
    session = st.selectbox("Session", list(labels), format_func=lambda s: f"{labels[s]} · {s.split('_')[1]}")
    claims = query("""SELECT start_ms, product, risk, aspect, text, rules, product_score FROM claims
                      WHERE session_id = %s ORDER BY start_ms""", (session,))
    if claims.empty:
        st.write("No claims in this session yet.")
        viewer_signals(session)
        return
    claims["minute"] = claims.start_ms / 60000
    claims["level"] = claims.risk.map(RISK_LABEL)
    claims["product"] = claims["product"].fillna("NONE")
    claims["time"] = claims.start_ms.map(clock)
    levels = list(RISK_COLOR)
    points = alt.Chart(claims).mark_point(filled=True, size=90, opacity=0.9, stroke="white", strokeWidth=1).encode(
        x=alt.X("minute:Q", title="Session time (minutes)", axis=alt.Axis(grid=False)),
        y=alt.Y("product:N", title=None, sort="ascending", axis=alt.Axis(grid=True, gridOpacity=0.3)),
        color=alt.Color("level:N", title="Risk level", legend=alt.Legend(symbolSize=110),
                        scale=alt.Scale(domain=levels, range=[RISK_COLOR[v] for v in levels])),
        shape=alt.Shape("level:N", title="Risk level", scale=alt.Scale(domain=levels, range=[RISK_SHAPE[v] for v in levels])),
        tooltip=[alt.Tooltip("time:N", title="Time"), alt.Tooltip("product:N", title="Product"),
                 alt.Tooltip("level:N", title="Risk"), alt.Tooltip("aspect:N", title="Aspect"),
                 alt.Tooltip("text:N", title="Claim")])
    height = max(160, 34 * claims["product"].nunique() + 60)
    st.altair_chart(points.properties(height=height), width="stretch")
    names = product_names(session)
    st.caption(" · ".join(f"{c}: {names.get(c, c)[:40]}" for c in sorted(claims["product"].unique()) if c != "NONE"))
    table = claims[["time", "product", "level", "aspect", "text"]].assign(rules=claims.rules.map(", ".join))
    st.dataframe(table, hide_index=True, width="stretch")
    viewer_signals(session)


def viewer_signals(session: str) -> None:
    """T5: what viewers say about each product, per minute of the session."""
    signals = query("SELECT t_ms, product, intent, text FROM signals WHERE session_id = %s ORDER BY t_ms", (session,))
    st.subheader("Viewer signals")
    if signals.empty:
        st.write("No comments in this session yet.")
        return
    signals["minute"] = (signals.t_ms // 60000).astype(int)
    signals["intent"] = signals.intent.map(INTENT_LABEL)
    signals["product"] = signals["product"].fillna("NONE")
    order = list(INTENT_COLOR)
    signals["intent_rank"] = signals.intent.map({k: i for i, k in enumerate(order)})
    bars = alt.Chart(signals).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("minute:O", title="Session minute", axis=alt.Axis(labelAngle=0, labelOverlap=True)),
        y=alt.Y("count():Q", title="Comments", axis=alt.Axis(grid=True, gridOpacity=0.3)),
        color=alt.Color("intent:N", title="Intent", sort=order,
                        scale=alt.Scale(domain=order, range=[INTENT_COLOR[k] for k in order])),
        order=alt.Order("intent_rank:Q"),
        tooltip=[alt.Tooltip("minute:O", title="Minute"), alt.Tooltip("intent:N", title="Intent"),
                 alt.Tooltip("count():Q", title="Comments")])
    st.altair_chart(bars.properties(height=220), width="stretch")
    per_product = (signals.pivot_table(index="product", columns="intent", values="t_ms", aggfunc="count", fill_value=0)
                   .reindex(columns=order, fill_value=0))
    names = product_names(session)
    per_product.index = [f"{c}: {names.get(c, c)[:40]}" if c != "NONE" else "No product" for c in per_product.index]
    st.dataframe(per_product, width="stretch")


STAGES = {"ASR (emitted to transcript)": "transcribed_ms", "Claim (emitted to claim)": "claimed_ms",
          "Verdict (emitted to verdict)": "judged_ms"}


def page_system() -> None:
    st.title("System metrics")
    st.caption("Measured from timestamps carried in the data. The targets are p95 at most 20 s for a claim and 120 s for an alert.")
    parts = [f"""SELECT '{name}' AS stage, COUNT(*) AS n,
                 percentile_cont(0.5) WITHIN GROUP (ORDER BY ({col} - emitted_ms) / 1000.0) AS p50,
                 percentile_cont(0.95) WITHIN GROUP (ORDER BY ({col} - emitted_ms) / 1000.0) AS p95,
                 MAX(({col} - emitted_ms) / 1000.0) AS max FROM claims""" for name, col in STAGES.items()]
    parts.append("""SELECT 'Alert (emitted to alert)', COUNT(*),
                 percentile_cont(0.5) WITHIN GROUP (ORDER BY (created_ms - emitted_ms) / 1000.0),
                 percentile_cont(0.95) WITHIN GROUP (ORDER BY (created_ms - emitted_ms) / 1000.0),
                 MAX((created_ms - emitted_ms) / 1000.0) FROM alerts""")
    parts.append("""SELECT 'Assessment (emitted to legal basis)', COUNT(*),
                 percentile_cont(0.5) WITHIN GROUP (ORDER BY (assessed_ms - emitted_ms) / 1000.0),
                 percentile_cont(0.95) WITHIN GROUP (ORDER BY (assessed_ms - emitted_ms) / 1000.0),
                 MAX((assessed_ms - emitted_ms) / 1000.0) FROM assessments""")
    parts.append("""SELECT 'AI draft (emitted to drafted reason)', COUNT(drafted_ms),
                 percentile_cont(0.5) WITHIN GROUP (ORDER BY (drafted_ms - emitted_ms) / 1000.0),
                 percentile_cont(0.95) WITHIN GROUP (ORDER BY (drafted_ms - emitted_ms) / 1000.0),
                 MAX((drafted_ms - emitted_ms) / 1000.0) FROM assessments WHERE source = 'llm'""")
    parts.append("""SELECT 'AI draft (asked to drafted reason)', COUNT(requested_ms),
                 percentile_cont(0.5) WITHIN GROUP (ORDER BY (drafted_ms - requested_ms) / 1000.0),
                 percentile_cont(0.95) WITHIN GROUP (ORDER BY (drafted_ms - requested_ms) / 1000.0),
                 MAX((drafted_ms - requested_ms) / 1000.0) FROM assessments WHERE source = 'llm' AND requested_ms IS NOT NULL""")
    latency = query(" UNION ALL ".join(parts))
    tiles = st.columns(3)
    claim = latency[latency.stage.str.startswith("Claim")].iloc[0]
    alert = latency[latency.stage.str.startswith("Assessment")].iloc[0]
    tiles[0].metric("Claim p95", f"{claim.p95:.1f} s" if claim.n else "–")
    tiles[1].metric("Alert with legal basis p95", f"{alert.p95:.1f} s" if alert.n else "–")
    tiles[2].metric("Claims processed", int(claim.n))
    st.dataframe(latency.round(2), hide_index=True, width="stretch")
    trend = query("""SELECT to_timestamp((judged_ms / 10000) * 10) AS at,
                     percentile_cont(0.95) WITHIN GROUP (ORDER BY (judged_ms - emitted_ms) / 1000.0) AS p95, COUNT(*) AS claims
                     FROM claims WHERE judged_ms > (SELECT MAX(judged_ms) - 1800000 FROM claims) GROUP BY 1 ORDER BY 1""")
    if len(trend) > 1:
        st.subheader("Emission-to-verdict p95, last 30 minutes of data")
        line = alt.Chart(trend).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True)).encode(
            x=alt.X("at:T", title=None, axis=alt.Axis(grid=False)),
            y=alt.Y("p95:Q", title="p95 latency (s)", scale=alt.Scale(zero=True), axis=alt.Axis(gridOpacity=0.3)),
            tooltip=[alt.Tooltip("at:T", title="Time", format="%H:%M:%S"), alt.Tooltip("p95:Q", title="p95 (s)", format=".1f"),
                     alt.Tooltip("claims:Q", title="Claims")])
        st.altair_chart(line.properties(height=260), width="stretch")


PAGES = {"Alerts": page_alerts, "Sessions": page_sessions, "Timeline": page_timeline, "System": page_system}


def main() -> None:
    st.set_page_config(page_title="LiveClaim", page_icon=":material/monitoring:", layout="wide")
    st.sidebar.title("LiveClaim")
    page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
    auto = st.sidebar.toggle("Auto-refresh every 5 s", value=False)
    PAGES[page]()
    if auto:
        time.sleep(5)
        st.rerun()


main()

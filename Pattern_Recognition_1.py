import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from fraud_engine import FuzzyRiskController, generate_transaction_sequence, get_model_prediction
import time
from datetime import datetime
import random

# Page Configuration
st.set_page_config(
    page_title="Neural-Fuzzy Fraud Sentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background: linear-gradient(135deg, #1e2130 0%, #151821 100%);
        padding: 20px;
        border-radius: 12px;
        border-bottom: 3px solid #00f2ff;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease;
    }
    .stMetric:hover {
        transform: translateY(-5px);
        border-bottom: 3px solid #7000ff;
    }
    .status-card {
        padding: 24px;
        border-radius: 16px;
        margin-bottom: 25px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
    }
    .low-risk { border: 1px solid rgba(0, 255, 136, 0.3); background-color: rgba(0, 255, 136, 0.05); }
    .medium-risk { border: 1px solid rgba(255, 204, 0, 0.3); background-color: rgba(255, 204, 0, 0.05); }
    .high-risk { border: 1px solid rgba(255, 75, 75, 0.3); background-color: rgba(255, 75, 75, 0.05); }
    
    h1, h2, h3 {
        background: linear-gradient(90deg, #00f2ff, #7000ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    .stButton>button {
        background: linear-gradient(45deg, #00f2ff, #7000ff) !important;
        border: none !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        padding: 0.6rem 1rem !important;
        box-shadow: 0 4px 15px rgba(112, 0, 255, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'history' not in st.session_state:
    st.session_state.history = []
if 'fuzzy' not in st.session_state:
    st.session_state.fuzzy = FuzzyRiskController()

# Sidebar
with st.sidebar:
    st.title("🛡️ Sentinel Controls")
    st.markdown("---")
    sim_type = st.radio("Simulation Pattern", ["Standard Activity", "Velocity Attack", "Large Transfer Pattern"])
    btn_sim = st.button("🚀 Trigger Transaction Sequence", use_container_width=True)
    
    st.info("System uses Temporal Transformers for sequence analysis and Fuzzy Logic for risk tiering.")

# Main Dashboard
st.title("Neural-Fuzzy Fraud Detection System")
st.caption("Temporal Transformer Sequence Modeling + Fuzzy Risk Inference")

col1, col2, col3 = st.columns(3)

def process_sequence(is_fraud=False):
    seq = generate_transaction_sequence(num_tx=8, is_fraud=is_fraud)
    score = get_model_prediction(seq)
    
    # Calculate Velocity (simple count in recent window)
    velocity = 8 if is_fraud else 2 
    
    risk_val = st.session_state.fuzzy.compute_risk(score, velocity)
    
    res = {
        'timestamp': datetime.now().strftime('%H:%M:%S'),
        'sequence': seq,
        'nn_score': score,
        'velocity': velocity,
        'risk_tier': risk_val,
        'id': f"TX-{random.randint(1000, 9999)}"
    }
    st.session_state.history.insert(0, res)
    return res

if btn_sim:
    is_fraud = sim_type != "Standard Activity"
    with st.spinner("Analyzing temporal patterns with Transformer..."):
        time.sleep(1.5)
        new_res = process_sequence(is_fraud=is_fraud)
        st.toast(f"New Sequence Analyzed: {new_res['id']}", icon="✅")

# Real-time Metrics
if st.session_state.history:
    latest = st.session_state.history[0]
    
    with col1:
        st.metric("Latest NN Fraud Score", f"{latest['nn_score']:.2%}")
    with col2:
        st.metric("Sequence Velocity", f"{latest['velocity']} tx/window")
    with col3:
        risk = latest['risk_tier']
        tier = "CLEAR" if risk < 30 else "ELEVATED" if risk < 60 else "ALERT" if risk < 85 else "CRITICAL"
        st.metric("Fuzzy Risk Tier", tier)

    # Sequence Visualization
    st.subheader("📊 Temporal Sequence Analysis")
    df_seq = pd.DataFrame(latest['sequence'])
    fig = px.line(df_seq, x='timestamp', y='amount', title="Transaction Sequence (Temporal Pattern)",
                 line_shape="spline", markers=True, template="plotly_dark")
    fig.update_traces(line_color='#00f2ff')
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.subheader("🕸️ Transaction Network Graph")
        G = nx.Graph()
        user_id = "User_Root"
        for i, tx in enumerate(latest['sequence']):
            m_id = f"Merchant_{tx['merchant_id']}"
            G.add_edge(user_id, m_id, weight=tx['amount'])
        
        pos = nx.spring_layout(G)
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        node_x = [pos[node][0] for node in G.nodes()]
        node_y = [pos[node][1] for node in G.nodes()]

        fig_net = go.Figure(data=[
            go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#888'), hoverinfo='none', mode='lines'),
            go.Scatter(x=node_x, y=node_y, mode='markers+text', 
                      text=list(G.nodes()), textposition="bottom center",
                      marker=dict(size=12, color='#00f2ff', line_width=2))
        ])
        fig_net.update_layout(showlegend=False, template="plotly_dark", height=400, margin=dict(b=0,l=0,r=0,t=0))
        st.plotly_chart(fig_net, use_container_width=True)

    with c2:
        st.subheader("🧠 Fuzzy Logic Reasoning")
        st.write(f"Refined Risk Score: **{latest['risk_tier']:.2f}**")
        
        # Display memberships (simplified logic for UI)
        st.write("Membership Activation:")
        cols = st.columns(2)
        cols[0].progress(latest['nn_score'], text="Transformer Belief")
        cols[1].progress(min(latest['velocity']/10.0, 1.0), text="Velocity Index")
        
        st.markdown(f"""
        <div class="status-card {'low-risk' if latest['risk_tier'] < 40 else 'medium-risk' if latest['risk_tier'] < 75 else 'high-risk'}">
            <h4>Security Verdict</h4>
            <p>The temporal transformer detected a <b>{'anomalous' if latest['nn_score'] > 0.5 else 'standard'}</b> sequence. 
            Fuzzy inference combined this with <b>{'high' if latest['velocity'] > 5 else 'normal'}</b> transaction velocity.</p>
            <hr>
            <b>Recommended Action:</b> {'Allow' if latest['risk_tier'] < 40 else 'Flag for MFA' if latest['risk_tier'] < 75 else 'Block & Review'}
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("👈 Use the sidebar to simulate transaction sequences and analyze patterns.")
    st.image("https://images.unsplash.com/photo-1563986768609-322da13575f3?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80", caption="Sentinel AI is watching...")

# History Table
if st.session_state.history:
    st.subheader("📜 Recent Analysis History")
    history_df = pd.DataFrame([{
        'ID': h['id'],
        'Time': h['timestamp'],
        'NN Score': f"{h['nn_score']:.3f}",
        'Risk': f"{h['risk_tier']:.1f}"
    } for h in st.session_state.history])
    st.dataframe(history_df, use_container_width=True)

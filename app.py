import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ページ設定
st.set_page_config(
    page_title="50Ω LC Matching Simulator",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- ユーティリティ関数 ---

def calculate_impedance(freq_mhz, c_pf, l_uh, r_load, x_load):
    """
    回路全体のインピーダンスとストレスを計算
    """
    omega = 2 * np.pi * freq_mhz * 1e6
    
    C = c_pf * 1e-12
    L = l_uh * 1e-6
    Z_load = complex(r_load, x_load)
    
    # 1. 直列セクション (Load + Series L)
    X_L_val = omega * L
    Z_series_branch = Z_load + 1j * X_L_val
    
    # 2. 並列セクション (Shunt C)
    if C > 0:
        Y_c = 1j * omega * C
    else:
        Y_c = 0
    
    if Z_series_branch == 0:
        Y_series = float('inf')
    else:
        Y_series = 1 / Z_series_branch
        
    Y_in = Y_series + Y_c
    
    if Y_in == 0:
        Z_in = float('inf')
    else:
        Z_in = 1 / Y_in
        
    return Z_in, Z_series_branch, X_L_val, C, omega

def calculate_vswr(Z_in, Z0=50):
    if Z_in == float('inf') or np.isnan(Z_in.real):
        return float('inf'), 1.0
    
    gamma = (Z_in - Z0) / (Z_in + Z0)
    abs_gamma = abs(gamma)
    
    if abs_gamma >= 1.0:
        vswr = float('inf')
    else:
        vswr = (1 + abs_gamma) / (1 - abs_gamma)
        
    return vswr, gamma

def calculate_stress(P_fwd, Z_in, Z_series_branch, omega, C, X_L_val, gamma_in):
    Z0 = 50
    V_fwd_peak = np.sqrt(2 * P_fwd * Z0)
    V_in_peak = V_fwd_peak * abs(1 + gamma_in)
    
    I_c_peak = V_in_peak * omega * C
    
    if abs(Z_series_branch) > 0:
        I_L_peak = V_in_peak / abs(Z_series_branch)
    else:
        I_L_peak = 0
        
    V_L_peak = I_L_peak * X_L_val
    
    return {
        "V_c_peak": V_in_peak,
        "I_c_peak": I_c_peak,
        "V_L_peak": V_L_peak,
        "I_L_peak": I_L_peak
    }

def draw_smith_chart_plotly(Z_load, freq, C_val, L_val):
    """
    スミスチャート描画 (目盛ラベル付き)
    """
    fig = go.Figure()

    # --- 1. 背景グリッドの描画 ---
    
    # 外周円 (r=0)
    theta = np.linspace(0, 2*np.pi, 300)
    fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines', 
                             line=dict(color='#666', width=2), hoverinfo='skip', showlegend=False))
    
    # 水平線 (リアクタンス0)
    fig.add_trace(go.Scatter(x=[-1, 1], y=[0, 0], mode='lines', 
                             line=dict(color='#666', width=1), hoverinfo='skip', showlegend=False))

    # 抵抗円 (Resistance Circles) & ラベル
    r_labels = [0.2, 0.5, 1.0, 2.0, 5.0]
    for r in r_labels: 
        center_x = r / (1 + r)
        radius = 1 / (1 + r)
        x_circle = center_x + radius * np.cos(theta)
        y_circle = radius * np.sin(theta)
        fig.add_trace(go.Scatter(x=x_circle, y=y_circle, mode='lines', 
                                 line=dict(color='#444', width=1, dash='dot'), hoverinfo='skip', showlegend=False))
        
        # 抵抗値ラベル
        label_x = (r - 1) / (r + 1)
        fig.add_trace(go.Scatter(
            x=[label_x], y=[0.02], mode='text',
            text=[str(r)], textposition="top center",
            textfont=dict(color='#aaa', size=10), showlegend=False, hoverinfo='skip'
        ))

    # リアクタンス円 (Reactance Arcs) & ラベル
    x_labels = [0.5, 1.0, 2.0]
    for x in x_labels:
        for sign in [1, -1]:
            x_val = x * sign
            center_y = 1 / x_val
            radius = 1 / abs(x_val)
            
            # 円弧の描画
            t_start = np.pi if sign > 0 else 0
            t_end = 2*np.pi if sign > 0 else np.pi
            t = np.linspace(t_start, t_end, 200)
            
            arc_x = 1 + radius * np.cos(t)
            arc_y = center_y + radius * np.sin(t)
            
            mask = (arc_x**2 + arc_y**2) <= 1.001
            fig.add_trace(go.Scatter(x=arc_x[mask], y=arc_y[mask], mode='lines',
                                     line=dict(color='#444', width=1, dash='dot'), hoverinfo='skip', showlegend=False))
            
            # リアクタンス値ラベル
            lx = (x_val**2 - 1) / (x_val**2 + 1)
            ly = 2*x_val / (x_val**2 + 1)
            
            label_text = f"j{x_val}" if sign > 0 else f"-j{abs(x_val)}"
            
            fig.add_trace(go.Scatter(
                x=[lx], y=[ly], mode='text',
                text=[label_text], textposition="middle left" if lx < 0 else "middle right",
                textfont=dict(color='#aaa', size=9), showlegend=False, hoverinfo='skip'
            ))


    # --- 2. VSWR等高線 (Load Planeへの逆投影) ---
    omega = 2 * np.pi * freq * 1e6
    C = C_val * 1e-12
    L = L_val * 1e-6
    
    vswr_targets = [(1.5, 'green'), (2.0, 'orange'), (3.0, 'red')]
    
    for vswr, color in vswr_targets:
        gamma_mag = (vswr - 1) / (vswr + 1)
        angles = np.linspace(0, 2*np.pi, 200)
        gammas = gamma_mag * np.exp(1j * angles)
        
        Z_ins = 50 * (1 + gammas) / (1 - gammas)
        
        # 逆変換
        Y_ins = 1 / Z_ins
        Y_before_Cs = Y_ins - 1j * omega * C
        
        Z_before_Cs = np.zeros_like(Y_before_Cs)
        mask_nz = Y_before_Cs != 0
        Z_before_Cs[mask_nz] = 1 / Y_before_Cs[mask_nz]
        Z_before_Cs[~mask_nz] = complex(float('inf'), float('inf'))
        
        Z_load_contours = Z_before_Cs - 1j * omega * L
        
        # Load Plane上のGamma
        gamma_loads = (Z_load_contours - 50) / (Z_load_contours + 50)
        
        fig.add_trace(go.Scatter(
            x=gamma_loads.real,
            y=gamma_loads.imag,
            mode='lines',
            line=dict(color=color, width=2),
            name=f'VSWR {vswr}'
        ))

    # --- 3. 現在の負荷点プロット ---
    gamma_l_point = (Z_load - 50) / (Z_load + 50)
    
    if abs(gamma_l_point) > 1.0001: 
        marker_symbol = 'square'
        marker_color = 'red'
        angle = np.angle(gamma_l_point)
        plot_x = np.cos(angle)
        plot_y = np.sin(angle)
        tooltip = "Out of Range"
    else:
        marker_symbol = 'circle'
        marker_color = 'blue'
        plot_x = gamma_l_point.real
        plot_y = gamma_l_point.imag
        tooltip = f"Load: {Z_load.real:.1f}{Z_load.imag:+.1f}j"

    fig.add_trace(go.Scatter(
        x=[plot_x], y=[plot_y],
        mode='markers',
        marker=dict(size=12, color=marker_color, symbol=marker_symbol),
        name='Current Load',
        hovertemplate=tooltip
    ))

    fig.update_layout(
        title="Smith Chart (Load Plane Projection)",
        xaxis=dict(range=[-1.1, 1.1], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-1.1, 1.1], visible=False),
        width=600, height=600,
        showlegend=True,
        plot_bgcolor='rgba(0,0,0,0)', 
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(x=1, y=1)
    )
    
    return fig

def get_circuit_svg(c_val, l_val, r_load, x_load):
    """
    回路図SVGの生成
    """
    svg_content = f"""<svg width="500" height="250" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="white" /><style>.wire {{ stroke: black; stroke-width: 2; fill: none; }}.component {{ fill: white; stroke: black; stroke-width: 2; }}.text {{ font-family: sans-serif; font-size: 14px; fill: black; }}.label {{ font-family: sans-serif; font-size: 12px; fill: #555; }}</style><line x1="50" y1="50" x2="150" y2="50" class="wire" /><line x1="150" y1="50" x2="250" y2="50" class="wire" /><line x1="150" y1="50" x2="150" y2="100" class="wire" /><line x1="130" y1="100" x2="170" y2="100" class="wire" /><line x1="130" y1="110" x2="170" y2="110" class="wire" /><line x1="150" y1="110" x2="150" y2="150" class="wire" /><line x1="130" y1="150" x2="170" y2="150" class="wire" /><text x="180" y="110" class="text">C_p</text><text x="180" y="130" class="label">{c_val} pF</text><path d="M 250 50 q 10 -20 20 0 q 10 -20 20 0 q 10 -20 20 0 q 10 -20 20 0" class="wire" fill="none"/><line x1="330" y1="50" x2="400" y2="50" class="wire" /><text x="270" y="30" class="text">L_s</text><text x="270" y="15" class="label">{l_val:.3f} µH</text><rect x="400" y="30" width="40" height="40" class="component" /><line x1="440" y1="50" x2="450" y2="50" class="wire" /><line x1="420" y1="70" x2="420" y2="150" class="wire" /><line x1="400" y1="150" x2="440" y2="150" class="wire" /><text x="405" y="55" class="text">Z_L</text><text x="450" y="40" class="label">{r_load} + j{x_load} Ω</text><text x="10" y="55" class="text">Input</text><text x="10" y="70" class="label">50Ω Src</text></svg>"""
    return svg_content

# --- メインアプリケーション ---

st.title("50Ω 系 LC 整合回路シミュレータ")
st.markdown("Web Tool for simulating L-type matching circuit (Shunt C, Series L)")

# Sidebar Parameters
st.sidebar.header("Parameters")
freq = st.sidebar.number_input("周波数 (MHz)", min_value=1.0, max_value=100.0, value=40.68, step=0.1)
power = st.sidebar.number_input("出力電力 (W)", min_value=1, max_value=1000, value=500, step=10)

st.sidebar.markdown("---")
st.sidebar.subheader("Matching Network")
var_c = st.sidebar.slider("可変容量 (pF)", min_value=0, max_value=1000, value=310, step=1)
var_l = st.sidebar.slider("可変インダクタ (µH)", min_value=0.0, max_value=0.100, value=0.046, step=0.001, format="%.3f")

st.sidebar.markdown("---")
st.sidebar.subheader("Load Impedance")
load_r = st.sidebar.number_input("負荷抵抗 (Ω)", min_value=3.0, max_value=100.0, value=3.0, step=0.5)
load_x = st.sidebar.number_input("負荷リアクタンス (Ω)", min_value=-100.0, max_value=100.0, value=0.0, step=1.0)

# Calculations
Z_in, Z_series, X_L, C_si, omega = calculate_impedance(freq, var_c, var_l, load_r, load_x)
vswr, gamma_in = calculate_vswr(Z_in)
stress = calculate_stress(power, Z_in, Z_series, omega, C_si, X_L, gamma_in)

# Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("5.3. 数値表示 (Metrics)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Input VSWR", f"{vswr:.2f}")
    m2.metric("Input R (Ω)", f"{Z_in.real:.2f}")
    m3.metric("Input X (Ω)", f"{Z_in.imag:.2f}")
    
    st.markdown("#### ストレス解析 (Peak Values)")
    s1, s2 = st.columns(2)
    s1.metric("Capacitor Voltage", f"{stress['V_c_peak']:.1f} V")
    s1.metric("Capacitor Current", f"{stress['I_c_peak']:.1f} A")
    
    s2.metric("Inductor Voltage", f"{stress['V_L_peak']:.1f} V")
    s2.metric("Inductor Current", f"{stress['I_L_peak']:.1f} A")

    st.subheader("5.2. システム系統図")
    st.markdown(get_circuit_svg(var_c, var_l, load_r, load_x), unsafe_allow_html=True)
    st.caption("回路トポロジー: Source || Shunt C || (Series L + Load)")

with col2:
    st.subheader("5.1. スミスチャート (Load Plane)")
    st.caption("現在の負荷インピーダンス（青点）と、入力端VSWR等高線の投影")
    
    Z_load_complex = complex(load_r, load_x)
    fig = draw_smith_chart_plotly(Z_load_complex, freq, var_c, var_l)
    
    # 【修正】use_container_width=True を width="stretch" に変更
    st.plotly_chart(fig, width="stretch")

st.markdown("---")
st.markdown("Based on specification: **50Ω System LC Matching Circuit Simulator** | Framework: Streamlit")
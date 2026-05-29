import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from io import BytesIO
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

st.set_page_config(layout="wide", page_title="EuroScout AI Front-Office")
st.title("🏀 EuroScout Elite Pro — AI Front-Office Terminal")
st.markdown("---")

def load_data():
    try:
        data = pd.read_csv("scouting_data.csv", encoding="utf-8")
        data.columns = [c.strip() for c in data.columns]
        
        if 'Team_x' in data.columns:
            data.rename(columns={'Team_x': 'Team'}, inplace=True)
        elif 'Team_y' in data.columns and 'Team' not in data.columns:
            data.rename(columns={'Team_y': 'Team'}, inplace=True)
        
        if 'MPG' not in data.columns:
            if 'MP' in data.columns and 'G' in data.columns:
                data['MPG'] = (data['MP'] / data['G']).round(1)
            else:
                data['MPG'] = 22.0
            data['MPG'] = pd.to_numeric(data['MPG'], errors='coerce').fillna(20.0).clip(10.0, 35.0)

        if 'USG%' not in data.columns:
            pts_36 = pd.to_numeric(data.get('PTS_36', 10.0), errors='coerce').fillna(10.0)
            ast_36 = pd.to_numeric(data.get('AST_36', 3.0), errors='coerce').fillna(3.0)
            pir_36 = pd.to_numeric(data.get('PIR_36', 12.0), errors='coerce').fillna(12.0)
            calculated_usg = ((pts_36 * 0.78) + (ast_36 * 0.22) + (pir_36 * 0.10)) / 18.5 * 20.0
            data['USG%'] = calculated_usg.clip(10.5, 34.0).round(1)

        data['ROI_Score'] = ((data['PIR_36'] / (data['Market_Value'] / 100000))).round(2)
        
        def classify_role(row):
            if row['BLK_36'] >= 1.2 and row['DRB_36'] >= 4.5:
                return "Rim Protector & Paint Anchor"
            elif row['3PAr'] >= 0.42 and row['STL_36'] >= 1.2:
                return "Pure 3-and-D Specialist"
            elif row['USG%'] >= 24.0 and row['PTS_36'] >= 16.0:
                return "Volume Scorer / Shot Creator"
            elif row['AST_36'] >= 5.5 and row['AST_TO_Ratio'] >= 1.8:
                return "Elite Floor General"
            else:
                return "System / Tactical Role Player"
                
        data['AI_Identity'] = data.apply(classify_role, axis=1)

        data.set_index('Player' if 'Player' in data.columns else data.columns[0], inplace=True)
        return data
    except Exception: 
        return None

df = load_data()

if df is None or df.empty:
    st.error("❌ Cannot find 'scouting_data.csv' in the project directory. Please run your scouting script first.")
    st.stop()

# ---------------------------------------------------------
# GLOBAL MAPS & LABELS
# ---------------------------------------------------------
advanced_features = ['PTS_36', 'AST_36', 'TRB_36', 'PIR_36', 'AST_TO_Ratio', 'TS%', 'eFG%', '3PAr', 'FTr', 'STL_36', 'BLK_36', 'DRB_36', 'Stocks_36', 'Height_cm', 'Weight_kg']
radar_features = ['PTS_36', 'AST_36', 'TRB_36', 'PIR_36', 'AST_TO_Ratio', 'TS%', 'eFG%', '3PAr', 'FTr', 'STL_36', 'BLK_36', 'DRB_36']
radar_labels = ['Points', 'Assists', 'Total Reb', 'PIR', 'AST/TO', 'TS%', 'eFG%', '3PT Att', 'FT Att', 'Steals', 'Blocks', 'Def Reb']

disclaimers = {
    'PTS_36': "Points per 36'. Τύπος: (PTS / MP) * 36", 
    'AST_36': "Assists per 36'. Τύπος: (AST / MP) * 36", 
    'TRB_36': "Total Rebounds per 36'. Τύπος: (TRB / MP) * 36", 
    'PIR_36': "Performance Index Rating per 36'. Τύπος: (PIR / MP) * 36", 
    'AST_TO_Ratio': "Assist to Turnover Ratio. Τύπος: AST / TOV", 
    'TS%': "True Shooting Percentage. Τύπος: PTS / [2 * (FGA + 0.44 * FTA)]", 
    'eFG%': "Effective Field Goal Percentage. Τύπος: (FG + 0.5 * 3P) / FGA",
    '3PAr': "3-Point Attempt Rate. Τύπος: 3PA / FGA", 
    'FTr': "Free Throw Rate. Τύπος: FTA / FGA", 
    'STL_36': "Steals per 36'. Τύπος: (STL / MP) * 36", 
    'BLK_36': "Blocks per 36'. Τύπος: (BLK / MP) * 36", 
    'DRB_36': "Defensive Rebounds per 36'. Τύπος: (DRB / MP) * 36"
}

# ---------------------------------------------------------
# SIDEBAR CONFIGURATIONS
# ---------------------------------------------------------
st.sidebar.header("💰 Financial Framework")
max_budget = st.sidebar.slider("Maximum Player Net Budget (€)", 40000, 3500000, 1200000, step=25000, format="€%d")

st.sidebar.markdown("---")
st.sidebar.header("🎯 Tactical Role Filters")
min_mpg, max_mpg = st.sidebar.slider("Minutes Per Game (MPG) Range", 10.0, 35.0, (10.0, 35.0), step=0.5)
min_usg, max_usg = st.sidebar.slider("Usage Rate (USG%) Range", 5.0, 42.0, (5.0, 42.0), step=0.5)
min_age, max_age = st.sidebar.slider("Age Restriction Window", 18, 42, (18, 42), step=1)

st.sidebar.markdown("---")
st.sidebar.header("🎯 Target Restrictions")
comp_filter = st.sidebar.multiselect("Target Leagues:", df['Competition'].unique().tolist(), default=df['Competition'].unique().tolist())
pos_filter = st.sidebar.multiselect("Target Positions:", sorted(df['Position'].dropna().unique().tolist()), default=sorted(df['Position'].dropna().unique().tolist()))

# Data Normalization Matrix
df_clean_features = df[advanced_features].fillna(0).copy()
scaler = MinMaxScaler()
df_scaled_values = scaler.fit_transform(df_clean_features)
df_scaled = pd.DataFrame(df_scaled_values, index=df.index, columns=advanced_features)

columns_to_display = ['Competition', 'Team', 'Position', 'AI_Identity', 'Age', 'Height_cm', 'Weight_kg', 'MPG', 'USG%', 'Market_Value', 'ROI_Score', 'PIR_36', 'PTS_36', 'AST_36', 'TRB_36', 'Stocks_36']

# Reusable PDF Report Function
def generate_pdf(p1_name, p2_name, rank, dist_val, df_source, metrics, labels, is_blueprint=False, blueprint_raw_vals=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'], fontSize=22, textColor=colors.HexColor('#004b23'), spaceAfter=5)
    story = []
    story.append(Paragraph("EUROSCOUT PRO AI EXECUTIVE REPORT", title_style))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# ΔΗΜΙΟΥΡΓΙΑ 6 ΑΥΤΟΝΟΜΩΝ TABS
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Player Similarity Matcher", 
    "🛠️ Custom Blueprint Generator", 
    "🎯 AI Coach Playstyle Engine", 
    "🔬 AI Lineup Simulator & Synergy", 
    "⚖️ AI Player Comparison Board",
    "📖 Front-Office Glossary"
])

# =========================================================
# TAB 1: PLAYER SIMILARITY MATCHER
# =========================================================
with tab1:
    col1_t1, col2_t1 = st.columns([1.1, 0.9])
    with col1_t1:
        all_players = sorted(df.index.tolist())
        target_player = st.selectbox("Select Target Player Profile:", all_players, index=all_players.index("Kostas Sloukas") if "Kostas Sloukas" in all_players else 0)
        
        st.markdown("### ⚖️ Fine-Tune Weights for Player Matcher")
        synergy_need = st.selectbox("Roster Optimization Synergy Preset:", ["Balanced (Standard Weights)", "Pure Scoring Focus", "Playmaking & Spacing", "Elite Rim Protection", "Lockdown Perimeter Defense"], key="syn_t1")
        
        if synergy_need == "Pure Scoring Focus": w_pts, w_ast, w_shoot, w_stl, w_blk, w_drb, w_stocks = 2.0, 0.6, 1.6, 0.6, 0.4, 0.4, 0.4
        elif synergy_need == "Playmaking & Spacing": w_pts, w_ast, w_shoot, w_stl, w_blk, w_drb, w_stocks = 0.8, 2.0, 1.8, 1.2, 0.2, 0.4, 0.8
        elif synergy_need == "Elite Rim Protection": w_pts, w_ast, w_shoot, w_stl, w_blk, w_drb, w_stocks = 0.6, 0.4, 0.8, 0.4, 2.0, 1.8, 1.6
        elif synergy_need == "Lockdown Perimeter Defense": w_pts, w_ast, w_shoot, w_stl, w_blk, w_drb, w_stocks = 0.8, 1.0, 0.8, 2.0, 0.6, 0.8, 1.6
        else: w_pts, w_ast, w_shoot, w_stl, w_blk, w_drb, w_stocks = 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
        w_body = 0.4
        
        weights = np.array([w_pts, w_ast, (w_drb*0.5), ((w_pts+w_ast+w_stocks)/3), w_ast, w_shoot, w_shoot, w_pts, w_pts, w_stl, w_blk, w_drb, w_stocks, w_body, w_body])
        df_weighted = df_scaled * weights
        
        target_stats = df_weighted.loc[target_player].values.reshape(1, -1)
        distances = np.sqrt(np.sum((df_weighted.values - target_stats) ** 2, axis=1))
        dist_df = pd.DataFrame({'Distance': distances}, index=df.index).sort_values(by='Distance')
        if target_player in dist_df.index: dist_df = dist_df.drop(target_player)
        
        df_filtered_candidates = df[
            (df['Competition'].isin(comp_filter)) & (df['Position'].isin(pos_filter)) & 
            (df['Market_Value'] <= max_budget) & 
            (df['MPG'] >= min_mpg) & (df['MPG'] <= max_mpg) & 
            (df['USG%'] >= min_usg) & (df['USG%'] <= max_usg) &
            (df['Age'] >= min_age) & (df['Age'] <= max_age)
        ]
        
        if df_filtered_candidates.empty:
            st.warning("No players found matching your exact framework constraints. Broaden Sidebar filters.")
            top_10_matches = pd.DataFrame()
        else:
            top_10_matches = dist_df[dist_df.index.isin(df_filtered_candidates.index)].head(10)
        
        if not top_10_matches.empty:
            results_table = top_10_matches.join(df[columns_to_display]).round(2)
            results_table.reset_index(inplace=True)
            results_table.insert(0, 'Match_Rank', range(1, len(results_table) + 1))
            
            st.subheader(f"📊 Target Baseline Profile: {target_player}")
            target_display = df[columns_to_display].loc[target_player].to_frame().T.copy()
            target_display['Market_Value'] = target_display['Market_Value'].apply(lambda x: f"€{x:,}")
            st.dataframe(target_display, use_container_width=True)
            
            st.subheader("🔍 Top 10 Scaled, Affordable & High-ROI Matches")
            results_display = results_table.copy()
            results_display['Market_Value'] = results_display['Market_Value'].apply(lambda x: f"€{x:,}" if isinstance(x, (int, float, np.integer)) else x)
            event_t1 = st.dataframe(results_display, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="df_t1")
            
            selected_rows_t1 = event_t1.get("selection", {}).get("rows", [])
            selected_match_name = results_table.iloc[selected_rows_t1[0]]['Player'] if selected_rows_t1 else results_table.iloc[0]['Player']
            match_number = results_table.iloc[selected_rows_t1[0]]['Match_Rank'] if selected_rows_t1 else 1
        else:
            results_table = pd.DataFrame()

    with col2_t1:
        st.subheader("🕸️ 360° AI Performance Radar")
        if not results_table.empty and selected_match_name:
            t_scaled = df_scaled.loc[target_player, radar_features].values.tolist()
            t_scaled = t_scaled + [t_scaled[0]]
            m_scaled = df_scaled.loc[selected_match_name, radar_features].values.tolist()
            m_scaled = m_scaled + [m_scaled[0]]
            
            t_real = df.loc[target_player, radar_features].values.tolist()
            m_real = df.loc[selected_match_name, radar_features].values.tolist()
            
            t_hover = [f"<b>{target_player}</b><br>{radar_labels[i]}: <b>{t_real[i]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + [f"<b>{target_player}</b>"]
            m_hover = [f"<b>{selected_match_name}</b><br>{radar_labels[i]}: <b>{m_real[i]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + [f"<b>{selected_match_name}</b>"]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=t_scaled, theta=radar_labels + [radar_labels[0]], fill='toself', name=target_player, line_color='#004b23', text=t_hover, hoverinfo='text'))
            fig.add_trace(go.Scatterpolar(r=m_scaled, theta=radar_labels + [radar_labels[0]], fill='toself', name=f"{selected_match_name} (# {match_number})", line_color='#cc0000', text=m_hover, hoverinfo='text'))
            fig.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])), showlegend=True, legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"), margin=dict(l=40, r=40, t=10, b=10), height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            p_age = df.loc[selected_match_name, 'Age']
            p_growth = (df.loc[selected_match_name, 'AI_Growth_2027'] - 1) * 100
            st.markdown(f"🔮 **AI 2027 Projections:** Player is {p_age} yrs old. Projected change: **{p_growth:+.1f}%**")
            proj_data = {'Metric': ['PIR / 36\'', 'Points / 36\'', 'Assists / 36\''], 'Current': [f"{df.loc[selected_match_name, 'PIR_36']:.2f}", f"{df.loc[selected_match_name, 'PTS_36']:.2f}", f"{df.loc[selected_match_name, 'AST_36']:.2f}"], 'Projected': [f"{df.loc[selected_match_name, 'Proj_PIR_36_2027']:.2f}", f"{df.loc[selected_match_name, 'Proj_PTS_36_2027']:.2f}", f"{df.loc[selected_match_name, 'Proj_AST_36_2027']:.2f}"]}
            st.table(pd.DataFrame(proj_data))
            
            current_dist = top_10_matches.loc[top_10_matches.index[match_number-1], 'Distance']
            pdf_data_t1 = generate_pdf(target_player, selected_match_name, match_number, current_dist, df, radar_features, radar_labels, is_blueprint=False)
            st.download_button(label="📥 Download AI Scout Report (PDF)", data=pdf_data_t1, file_name=f"AI_Scout_Report_{selected_match_name.replace(' ', '_')}.pdf", mime="application/pdf", use_container_width=True, key="btn_pdf_t1")

# =========================================================
# TAB 2: REVERSE SCOUTING MODE (Blueprint Matcher)
# =========================================================
with tab2:
    st.subheader("🛠️ Build Your Ideal Player Blueprint")
    col1_t2, col2_t2 = st.columns([0.5, 0.5])
    with col1_t2:
        st.markdown("#### Physical Target Window")
        inp_height = st.slider("Ideal Height (cm)", 170, 225, 195, step=1, key="s_h")
        inp_weight = st.slider("Ideal Weight (kg)", 65, 130, 95, step=1, key="s_w")
        inp_age = st.slider("Ideal Age (Years)", 18, 40, 26, step=1, key="s_age")
        
        st.markdown("#### Primary Offensive Metrics (Per 36 Minutes)")
        inp_pts = st.slider("Scoring Frequency (Points)", 0.0, 30.0, 14.0, step=0.5, key="s_pts")
        inp_ast = st.slider("Playmaking Volume (Assists)", 0.0, 12.0, 4.0, step=0.5, key="s_ast")
        inp_pir = st.slider("Total Efficiency Index (PIR)", 0.0, 30.0, 15.0, step=0.5, key="s_pir")
        inp_ast_to = st.slider("Assist-to-Turnover Ratio", 0.0, 5.0, 1.8, step=0.1, key="s_ato")
    with col2_t2:
        st.markdown("#### Efficiency & Shooting Form")
        inp_ts = st.slider("True Shooting Efficiency (TS%)", 0.30, 0.75, 0.58, step=0.01, key="s_ts")
        inp_efg = st.slider("Effective Field Goal (eFG%)", 0.30, 0.75, 0.53, step=0.01, key="s_efg")
        inp_3par = st.slider("3-Point Attempt Frequency (3PAr)", 0.0, 0.8, 0.35, step=0.02, key="s_3p")
        inp_ftr = st.slider("Free Throw Drawing Frequency (FTr)", 0.0, 0.7, 0.25, step=0.02, key="s_ft")
        st.markdown("#### Defensive Impact Metrics")
        inp_stl = st.slider("Steals Volume", 0.0, 4.0, 1.2, step=0.1, key="s_stl")
        inp_blk = st.slider("Rim Protection Volume (Blocks)", 0.0, 4.0, 0.4, step=0.1, key="s_blk")
        inp_drb = st.slider("Defensive Rebounding Frequency", 0.0, 12.0, 3.5, step=0.2, key="s_drb")

    st.markdown("---")
    inp_trb_total = inp_drb + 1.2
    inp_stocks = inp_stl + inp_blk
    stats_features = advanced_features[:-2]
    blueprint_stats_raw = [inp_pts, inp_ast, inp_trb_total, inp_pir, inp_ast_to, inp_ts, inp_efg, inp_3par, inp_ftr, inp_stl, inp_blk, inp_drb, inp_stocks]
    
    blueprint_stats_scaled = []
    for i, feat in enumerate(stats_features):
        f_min = df_clean_features[feat].min()
        f_max = df_clean_features[feat].max()
        val_s = (blueprint_stats_raw[i] - f_min) / (f_max - f_min) if (f_max - f_min) > 0 else 0.5
        blueprint_stats_scaled.append(val_s)
    blueprint_stats_scaled = np.array(blueprint_stats_scaled)
    
    height_tolerance, weight_tolerance, age_tolerance = 4, 7, 1
    
    df_filtered_b = df[
        (df['Competition'].isin(comp_filter)) & (df['Position'].isin(pos_filter)) & 
        (df['Market_Value'] <= max_budget) & 
        (df['MPG'] >= min_mpg) & (df['MPG'] <= max_mpg) & 
        (df['USG%'] >= min_usg) & (df['USG%'] <= max_usg) &
        (df['Height_cm'] >= (inp_height - height_tolerance)) & (df['Height_cm'] <= (inp_height + height_tolerance)) &
        (df['Weight_kg'] >= (inp_weight - weight_tolerance)) & (df['Weight_kg'] <= (inp_weight + weight_tolerance)) &
        (df['Age'] >= (inp_age - age_tolerance)) & (df['Age'] <= (inp_age + age_tolerance))
    ]
    
    col1_results_t2, col2_results_t2 = st.columns([1.1, 0.9])
    with col1_results_t2:
        st.subheader("🎯 Matching Profiles Based on Blueprint Specifications")
        if not df_filtered_b.empty:
            b_weights = np.array([1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            df_scaled_stats_only = df_scaled.loc[df_filtered_b.index, stats_features] * b_weights
            blueprint_weighted = blueprint_stats_scaled * b_weights
            
            distances_b = np.sqrt(np.sum((df_scaled_stats_only.values - blueprint_weighted) ** 2, axis=1))
            dist_df_b = pd.DataFrame({'Distance': distances_b}, index=df_filtered_b.index).sort_values(by='Distance')
            
            top_5_blueprint_matches = dist_df_b.head(5)
            results_b = top_5_blueprint_matches.join(df[columns_to_display]).round(2)
            results_b.reset_index(inplace=True)
            results_b.insert(0, 'Rank', range(1, len(results_b) + 1))
            
            results_b_display = results_b.copy()
            results_b_display['Market_Value'] = results_b_display['Market_Value'].apply(lambda x: f"€{x:,}")
            event_t2 = st.dataframe(results_b_display, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="df_t2")
            
            selected_rows_t2 = event_t2.get("selection", {}).get("rows", [])
            best_match_name = results_b.iloc[selected_rows_t2[0]]['Player'] if selected_rows_t2 else results_b.iloc[0]['Player']
            match_rank_b = results_b.iloc[selected_rows_t2[0]]['Rank'] if selected_rows_t2 else 1
        else:
            st.warning("No players found matching current spec range. Try broadening your active Sidebar filters.")
            best_match_name = None

    with col2_results_t2:
        if best_match_name:
            st.subheader("🕸️ Blueprint Specification vs Selected Best Match")
            b_radar_spec = [blueprint_stats_scaled[stats_features.index(f)] for f in radar_features]
            b_radar_spec = b_radar_spec + [b_radar_spec[0]]
            
            player_radar_spec = df_scaled.loc[best_match_name, radar_features].values.tolist()
            player_radar_spec = player_radar_spec + [player_radar_spec[0]]
            
            m_real_b = df.loc[best_match_name, radar_features].values.tolist()
            
            b_hover_t2 = [f"<b>Blueprint Spec</b><br>{radar_labels[i]}: <b>{blueprint_stats_raw[stats_features.index(f)]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + ["<b>Blueprint Spec</b>"]
            m_hover_t2 = [f"<b>{best_match_name}</b><br>{radar_labels[i]}: <b>{m_real_b[i]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + [f"<b>{best_match_name}</b>"]
            
            fig_b = go.Figure()
            fig_b.add_trace(go.Scatterpolar(r=b_radar_spec, theta=radar_labels + [radar_labels[0]], fill='toself', name="Blueprint Spec", line_color='#1976D2', text=b_hover_t2, hoverinfo='text'))
            fig_b.add_trace(go.Scatterpolar(r=player_radar_spec, theta=radar_labels + [radar_labels[0]], fill='toself', name=f"Match: {best_match_name}", line_color='#cc0000', text=m_hover_t2, hoverinfo='text'))
            fig_b.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])), showlegend=True, legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"), margin=dict(l=40, r=40, t=10, b=10), height=400)
            st.plotly_chart(fig_b, use_container_width=True)
            
            current_dist_b = top_5_blueprint_matches.loc[top_5_blueprint_matches.index[match_rank_b-1], 'Distance']
            pdf_data_t2 = generate_pdf("Custom Blueprint Specification", best_match_name, match_rank_b, current_dist_b, df, radar_features, radar_labels, is_blueprint=True, blueprint_raw_vals=blueprint_stats_raw)
            st.download_button(label="📥 Download AI Blueprint Report (PDF)", data=pdf_data_t2, file_name=f"AI_Blueprint_Report_{best_match_name.replace(' ', '_')}.pdf", mime="application/pdf", use_container_width=True, key="btn_pdf_t2")

# =========================================================
# TAB 3: AI COACH PLAYSTYLE ENGINE
# =========================================================
with tab3:
    st.header("🎯 AI Coach Playstyle & Tactical Systems Engine")
    st.markdown("Απομονώστε και φιλτράρετε ολόκληρη τη βάση δεδομένων με βάση τη **στρατηγική φιλοσοφία και τα συστήματα παιχνιδιού** των κορυφαίων Ευρωπαίων προπονητών.")
    
    selected_playstyle = st.radio(
        "Επιλέξτε Φιλοσοφία Συστήματος (Playstyle):",
        ["🚀 Up-Tempo Motion & High Pace", "🛡️ Grit & Grind Heavy Half-Court Defense", "🕹️ Elaborate Pick 'n Roll Execution"],
        horizontal=True
    )
    
    if "Up-Tempo" in selected_playstyle:
        metric_desc = "Assists, AST/TO Ratio, 3-Point Attempt Rate"
        df_system = df[(df['AST_36'] >= 4.0) & (df['AST_TO_Ratio'] >= 1.4) & (df['3PAr'] >= 0.30)]
        def calculate_fit(row):
            score = (min(row['AST_36']/6.0, 1.0)*40) + (min(row['AST_TO_Ratio']/2.2, 1.0)*30) + (min(row['3PAr']/0.55, 1.0)*30)
            return round(score, 1)
    elif "Grit & Grind" in selected_playstyle:
        metric_desc = "Defensive Stocks, Defensive Rebounds, Weight"
        df_system = df[(df['Stocks_36'] >= 1.6) & (df['DRB_36'] >= 3.4) & (df['Weight_kg'] >= 90.0)]
        def calculate_fit(row):
            score = (min(row['Stocks_36']/2.5, 1.0)*40) + (min(row['DRB_36']/5.5, 1.0)*40) + (min(row['Weight_kg']/110.0, 1.0)*20)
            return round(score, 1)
    else:
        metric_desc = "Points, True Shooting %, PIR"
        df_system = df[(df['PTS_36'] >= 13.5) & (df['TS%'] >= 0.53) & (df['PIR_36'] >= 11.5)]
        def calculate_fit(row):
            score = (min(row['PTS_36']/19.0, 1.0)*40) + (min(row['TS%']/0.65, 1.0)*30) + (min(row['PIR_36']/18.0, 1.0)*30)
            return round(score, 1)

    df['Tactical_Fit_%'] = df.apply(calculate_fit, axis=1)
    col_left, col_right = st.columns([1.1, 0.9])
    
    with col_left:
        st.markdown(f"**AI Recommended Recruits** (Εμφανίζονται όλοι οι διαθέσιμοι παίκτες με Tactical Fit $\ge$ 80% στις μετρικές: *{metric_desc}*)")
        df_recruits = df_system[
            (df_system['Competition'].isin(comp_filter)) & (df_system['Position'].isin(pos_filter)) & 
            (df_system['Market_Value'] <= max_budget) & (df_system['Age'] >= min_age) & (df_system['Age'] <= max_age)
        ].copy()
        df_recruits['Tactical_Fit_%'] = df_recruits.apply(calculate_fit, axis=1)
        
        df_recruits = df_recruits[df_recruits['Tactical_Fit_%'] >= 80.0].sort_values(by='Tactical_Fit_%', ascending=False)
        
        if df_recruits.empty:
            st.info("💡 Δεν βρέθηκαν παίκτες με Tactical Fit $\ge$ 80% βάσει των τρεχόντων φίλτρων του Sidebar.")
        else:
            display_recruits = df_recruits[['Competition', 'Team', 'Position', 'Age', 'Market_Value', 'Tactical_Fit_%', 'AI_Identity']].copy()
            display_recruits['Market_Value'] = display_recruits['Market_Value'].apply(lambda x: f"€{x:,}")
            st.dataframe(display_recruits, use_container_width=True)

    with col_right:
        st.markdown("**Live Player Tactical Fit Evaluation (Crash Test)**")
        scout_player = st.selectbox("Επιλέξτε Παίκτη για Έλεγχο Συμβατότητας Συστήματος:", sorted(df.index.tolist()), key="scout_system_player")
        
        if scout_player:
            player_fit = df.loc[scout_player, 'Tactical_Fit_%']
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number", value = player_fit, domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': f"System Compatibility Score: {scout_player}", 'font': {'size': 16}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1}, 'bar': {'color': "#004b23"}, 'bgcolor': "white",
                    'steps': [{'range': [0, 50], 'color': '#ffcccc'}, {'range': [50, 75], 'color': '#fff3cd'}, {'range': [75, 100], 'color': '#d4edda'}]
                }
            ))
            fig_gauge.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            if player_fit >= 80.0: st.success(f"💎 **Elite System Fit ({player_fit}%):** Ο {scout_player} ταιριάζει απόλυτα.")
            elif player_fit >= 60.0: st.warning(f"⚠️ **Conditional Role Player ({player_fit}%):** Έχει καλό fit, αλλά με περιορισμούς.")
            else: st.error(f"🚨 **Tactical System Conflict ({player_fit}%):** Αντίθετο playstyle, κίνδυνος ανισορροπίας.")

# =========================================================
# 🔥 TAB 4: AI LINEUP SIMULATOR & ROSTER SYNERGY (10-PLAYER FULL HYBRID ROTATION)
# =========================================================
with tab4:
    st.header("🔬 Professional 10-Player Full Roster Simulator & Hybrid Game Projections")
    st.markdown("Συμπληρώστε το Roster σας (5 Βασικοί + 5 Αναπληρωματικοί). Επιλέξτε για **κάθε παίκτη ξεχωριστά** τη Βάση Υπολογισμού (Real Minutes ή Per 36')[cite: 5].")
    
    all_players_pool = sorted(df.index.tolist())

    pg_options = sorted(df[df['Position'].isin(['PG', 'SG'])].index.tolist())
    sg_options = sorted(df[df['Position'].isin(['PG', 'SG', 'F'])].index.tolist())
    sf_options = sorted(df[df['Position'].isin(['SF', 'SG', 'PF', 'F'])].index.tolist())
    pf_options = sorted(df[df['Position'].isin(['SF', 'PF', 'F', 'C'])].index.tolist())
    c_options  = sorted(df[df['Position'].isin(['PF', 'C', 'F'])].index.tolist())
    
    st.subheader("1. Starting Lineup Selection (Βασικοί)")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: p1_start = st.selectbox("Point Guard (PG):", pg_options, index=None, key="lineup_pg")
    with c2: p2_start = st.selectbox("Shooting Guard (SG):", sg_options, index=None, key="lineup_sg")
    with c3: p3_start = st.selectbox("Small Forward (SF):", sf_options, index=None, key="lineup_sf")
    with c4: p4_start = st.selectbox("Power Forward (PF):", pf_options, index=None, key="lineup_pf")
    with c5: p5_start = st.selectbox("Center (C):", c_options, index=None, key="lineup_c")
    
    st.subheader("2. Bench Rotation Selection (Πάγκος - 5 Παίκτες)")
    cb1, cb2, cb3, cb4, cb5 = st.columns(5)
    with cb1: p6_bench = cb1.selectbox("6th Man (Guard):", pg_options, index=None, key="bench_g")
    with cb2: p7_bench = cb2.selectbox("Tactical Wing (Forward):", sf_options, index=None, key="bench_f")
    with cb3: p8_bench = cb3.selectbox("Backup Big (Center):", c_options, index=None, key="bench_c")
    # 🔥 ΠΡΟΣΘΗΚΗ: ΑΛΛΟΙ 2 ΠΑΙΚΤΕΣ ΣΤΟ ROTATION
    with cb4: p9_bench = cb4.selectbox("Utility Forward:", all_players_pool, index=None, key="bench_utility_f")
    with cb5: p10_bench = cb5.selectbox("Scorer (Guard/Forward):", all_players_pool, index=None, key="bench_scorer")
    
    selected_rotation = [p for p in [p1_start, p2_start, p3_start, p4_start, p5_start, p6_bench, p7_bench, p8_bench, p9_bench, p10_bench] if p is not None]
    
    if len(selected_rotation) < 10:
        st.info("💡 Παρακαλώ επιλέξτε και τους 10 παίκτες (5 βασικούς + 5 αναπληρωματικούς) για να ενεργοποιηθεί το Hybrid Roster Framework[cite: 5].")
    else:
        st.markdown("---")
        st.subheader("⏱️ 3. Hybrid Minutes & Calculation Mode Interface (10-Player Matrix)")
        st.markdown("Ορίστε τα λεπτά συμμετοχής και επιλέξτε τη **Βάση Υπολογισμού (Mode)**. Το άθροισμα των λεπτών πρέπει να ισούται με **200 λεπτά**[cite: 5].")
        
        row1_cols = st.columns(5)
        row2_cols = st.columns(5)
        
        # 5 Βασικοί
        with row1_cols[0]:
            st.write(f"**{p1_start} (PG)**")
            m_p1 = st.slider("Minutes:", 5, 38, 22, key="min_p1")
            mode_p1 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p1", horizontal=True)
        with row1_cols[1]:
            st.write(f"**{p2_start} (SG)**")
            m_p2 = st.slider("Minutes:", 5, 38, 22, key="min_p2")
            mode_p2 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p2", horizontal=True)
        with row1_cols[2]:
            st.write(f"**{p3_start} (SF)**")
            m_p3 = st.slider("Minutes:", 5, 38, 22, key="min_p3")
            mode_p3 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p3", horizontal=True)
        with row1_cols[3]:
            st.write(f"**{p4_start} (PF)**")
            m_p4 = st.slider("Minutes:", 5, 38, 22, key="min_p4")
            mode_p4 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p4", horizontal=True)
        with row1_cols[4]:
            st.write(f"**{p5_start} (C)**")
            m_p5 = st.slider("Minutes:", 5, 38, 22, key="min_p5")
            mode_p5 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p5", horizontal=True)
            
        # 5 Αναπληρωματικοί
        with row2_cols[0]:
            st.write(f"**{p6_bench} (B-G)**")
            m_p6 = st.slider("Minutes:", 2, 35, 18, key="min_p6")
            mode_p6 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p6", horizontal=True)
        with row2_cols[1]:
            st.write(f"**{p7_bench} (B-F)**")
            m_p7 = st.slider("Minutes:", 2, 35, 18, key="min_p7")
            mode_p7 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p7", horizontal=True)
        with row2_cols[2]:
            st.write(f"**{p8_bench} (B-C)**")
            m_p8 = st.slider("Minutes:", 2, 35, 18, key="min_p8")
            mode_p8 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p8", horizontal=True)
        with row2_cols[3]:
            st.write(f"**{p9_bench} (B-F2)**")
            m_p9 = st.slider("Minutes:", 2, 35, 18, key="min_p9")
            mode_p9 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p9", horizontal=True)
        with row2_cols[4]:
            st.write(f"**{p10_bench} (B-C2)**")
            m_p8_2 = st.slider("Minutes:", 2, 35, 18, key="min_p10")
            mode_p10 = st.radio("Base:", ["Real Min", "Per 36'"], key="mode_p10", horizontal=True)
            
        allocated_minutes = m_p1 + m_p2 + m_p3 + m_p4 + m_p5 + m_p6 + m_p7 + m_p8 + m_p9 + m_p8_2
        st.markdown(f"**Συνολικός Χρόνος Ομάδας:** `{allocated_minutes} / 200` λεπτά[cite: 5].")
        
        if allocated_minutes != 200:
            st.error(f"🚨 **Minutes Allocation Error:** Το άθροισμα των λεπτών πρέπει να είναι ακριβώς 200 λεπτά (40' x 5 θέσεις στο παρκέ)[cite: 5].")
        else:
            st.success("✅ **Minutes Match:** Το 10-Player Roster είναι έτοιμο για Hybrid Προσομοίωση[cite: 5]!")
            
            df_rotation = df.loc[selected_rotation].copy()
            minutes_list = [m_p1, m_p2, m_p3, m_p4, m_p5, m_p6, m_p7, m_p8, m_p9, m_p8_2]
            modes_list = [mode_p1, mode_p2, mode_p3, mode_p4, mode_p5, mode_p6, mode_p7, mode_p8, mode_p9, mode_p10]
            df_rotation['Sim_Minutes'] = minutes_list
            df_rotation['Calc_Mode'] = modes_list
            
            real_pts, real_ast, real_trb, real_stocks = [], [], [], []
            for idx, row in df_rotation.iterrows():
                factor_min = 36.0 if row['Calc_Mode'] == "Per 36'" else row['Sim_Minutes']
                real_pts.append((row['PTS_36'] / 36.0) * factor_min)
                real_ast.append((row['AST_36'] / 36.0) * factor_min)
                real_trb.append((row['TRB_36'] / 36.0) * factor_min)
                real_stocks.append((row['Stocks_36'] / 36.0) * factor_min)
                
            df_rotation['Sim_PTS'] = real_pts
            df_rotation['Sim_AST'] = real_ast
            df_rotation['Sim_TRB'] = real_trb
            df_rotation['Sim_Stocks'] = real_stocks
            
            team_pts = df_rotation['Sim_PTS'].sum()
            team_ast = df_rotation['Sim_AST'].sum()
            team_trb = df_rotation['Sim_TRB'].sum()
            team_stocks = df_rotation['Sim_Stocks'].sum()
            total_roster_cost = df_rotation['Market_Value'].sum()
            
            st.markdown("### 📊 4. 10-Player Roster Hybrid Output Projections")
            db1, db2, db3, db4, db5 = st.columns(5)
            db1.metric("Projected Points", f"{team_pts:.1f} pts")
            db2.metric("Projected Assists", f"{team_ast:.1f} ast")
            db3.metric("Projected Rebounds", f"{team_trb:.1f} reb")
            db4.metric("Projected Stocks", f"{team_stocks:.1f} stl/blk")
            db5.metric("Total Cost", f"€{total_roster_cost:,}")
            
            st.dataframe(df_rotation[['Competition', 'Team', 'Position', 'Sim_Minutes', 'Calc_Mode', 'Sim_PTS', 'Sim_AST', 'Sim_TRB', 'Sim_Stocks', 'Market_Value', 'USG%']], use_container_width=True)

        # Backup Pool Generator
        slot_positions = {"PG": ['PG', 'SG'], "SG": ['PG', 'SG', 'F'], "SF": ['SF', 'PF', 'F'], "PF": ['SF', 'PF', 'F'], "C": ['PF', 'C']}
        st.session_state['backups_pool'] = {}
        for pos_key, starter_name in zip(["PG", "SG", "SF", "PF", "C"], [p1_start, p2_start, p3_start, p4_start, p5_start]):
            st_val = df.loc[starter_name, 'Market_Value']
            st_scaled = df_scaled.loc[starter_name].values.reshape(1, -1)
            dists = np.sqrt(np.sum((df_scaled.values - st_scaled) ** 2, axis=1))
            backup_df = pd.DataFrame({'Distance': dists}, index=df.index).sort_values(by='Distance')
            filtered = df[
                (df.index != starter_name) & (df['Position'].isin(slot_positions[pos_key])) &
                (df['Competition'].isin(comp_filter)) & (df['Market_Value'] <= (st_val * 1.35)) &
                (df['Market_Value'] <= max_budget) & (df['MPG'] >= min_mpg) & (df['MPG'] <= max_mpg) &
                (df['USG%'] >= min_usg) & (df['USG%'] <= max_usg) & (df['Age'] >= min_age) & (df['Age'] <= max_age)
            ]
            st.session_state['backups_pool'][pos_key] = backup_df[backup_df.index.isin(filtered.index)].head(3).index.tolist()

# =========================================================
# TAB 5: AI PLAYER COMPARISON BOARD & LIVE LINEUP SWAP
# =========================================================
with tab5:
    if 'backups_pool' not in st.session_state or len(selected_rotation) < 10:
        st.warning("⚠️ **Roster Requirement Missing:** Παρακαλώ συμπληρώστε πρώτα ολόκληρη την 10άδα του rotation στο **Tab 4**[cite: 5].")
    else:
        st.header("⚖️ AI Front-Office Player Comparison Board & Live Lineup Swap")
        st.markdown("Συγκρίνετε live τους βασικούς παίκτες με τους αντικαταστάτες τους **και δείτε ακαριαία πώς μεταβάλλονται οι ισορροπίες της 5άδας** αν γίνει η αλλαγή.")
        
        c_comp1, c_comp2, c_comp3, c_comp4, c_comp5 = st.columns(5)
        with c_comp1:
            st.write(f"**PG Starter:** `{p1_start}`")
            pg_backups = st.session_state['backups_pool'].get("PG", [])
            chosen_pg_backup = st.selectbox("Select PG Backup/Upgrade:", pg_backups, index=0 if pg_backups else None, key="comp_pg")
            swap_pg = st.checkbox("🔄 Swap PG to Lineup", key="swap_pg_bool")
            
        with c_comp2:
            st.write(f"**SG Starter:** `{p2_start}`")
            sg_backups = st.session_state['backups_pool'].get("SG", [])
            chosen_sg_backup = st.selectbox("Select SG Backup/Upgrade:", sg_backups, index=0 if sg_backups else None, key="comp_sg")
            swap_sg = st.checkbox("🔄 Swap SG to Lineup", key="swap_sg_bool")
            
        with c_comp3:
            st.write(f"**SF Starter:** `{p3_start}`")
            sf_backups = st.session_state['backups_pool'].get("SF", [])
            chosen_sf_backup = st.selectbox("Select SF Backup/Upgrade:", sf_backups, index=0 if sf_backups else None, key="comp_sf")
            swap_sf = st.checkbox("🔄 Swap SF to Lineup", key="swap_sf_bool")
            
        with c_comp4:
            st.write(f"**PF Starter:** `{p4_start}`")
            pf_backups = st.session_state['backups_pool'].get("PF", [])
            chosen_pf_backup = st.selectbox("Select PF Backup/Upgrade:", pf_backups, index=0 if pf_backups else None, key="comp_pf")
            swap_pf = st.checkbox("🔄 Swap PF to Lineup", key="swap_pf_bool")
            
        with c_comp5:
            st.write(f"**C Starter:** `{p5_start}`")
            c_backups = st.session_state['backups_pool'].get("C", [])
            chosen_c_backup = st.selectbox("Select C Backup/Upgrade:", c_backups, index=0 if c_backups else None, key="comp_c")
            swap_c = st.checkbox("🔄 Swap C to Lineup", key="swap_c_bool")
            
        live_simulated_lineup = [
            chosen_pg_backup if (swap_pg and chosen_pg_backup) else p1_start,
            chosen_sg_backup if (swap_sg and chosen_sg_backup) else p2_start,
            chosen_sf_backup if (swap_sf and chosen_sf_backup) else p3_start,
            chosen_pf_backup if (swap_pf and chosen_pf_backup) else p4_start,
            chosen_c_backup  if (swap_c and chosen_c_backup) else p5_start
        ]
        
        df_sim_lineup = df.loc[live_simulated_lineup]
        sim_total_budget = df_sim_lineup['Market_Value'].sum()
        sim_avg_usg = df_sim_lineup['USG%'].sum() 
        sim_avg_spacing = df_sim_lineup['3PAr'].mean() * 100
        sim_avg_defense = df_sim_lineup['Stocks_36'].sum()
        
        # ΑΥΤΟΜΑΤΟΣ ΥΠΟΛΟΓΙΣΜΟΣ ΤΩΝ BASELINES ΤΗΣ ΑΡΧΙΚΗΣ ΠΕΝΤΑΔΑΣ ΓΙΑ ΤΗΝ ΑΠΟΦΥΓΗ ΤΟΥ NAMEERROR
        df_orig = df.loc[[p1_start, p2_start, p3_start, p4_start, p5_start]]
        total_budget = df_orig['Market_Value'].sum()
        avg_usg = df_orig['USG%'].sum()
        avg_spacing = df_orig['3PAr'].mean() * 100
        avg_defense = df_orig['Stocks_36'].sum()

        st.markdown("---")
        st.markdown("### 🎛️ 2. Real-Time Simulated Lineup Impact")
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Simulated Lineup Cost", f"€{sim_total_budget:,}", f"€{sim_total_budget - total_budget:,}", delta_color="inverse")
        col_m2.metric("Simulated Cumulative Usage", f"{sim_avg_usg:.1f}%", f"{sim_avg_usg - avg_usg:+.1f}%", delta_color="inverse" if sim_avg_usg > 115 else "normal")
        col_m3.metric("Simulated Spacing (3PAr)", f"{sim_avg_spacing:.1f}%", f"{sim_avg_spacing - avg_spacing:+.1f}%")
        col_m4.metric("Simulated Defensive Stocks", f"{sim_avg_defense:.1f}", f"{sim_avg_defense - avg_defense:+.1f}")
        
        st.dataframe(df_sim_lineup[['Competition', 'Team', 'Position', 'AI_Identity', 'Age', 'MPG', 'USG%', 'Market_Value', 'PIR_36', 'TS%', '3PAr', 'Stocks_36']], use_container_width=True)

        st.markdown("---")
        st.markdown("### 📊 3. Head-to-Head Slot Variance Explorer")
        selected_slot_to_compare = st.radio("Επιλέξτε Θέση για Head-to-Head Ανάλυση:", ["Point Guard", "Shooting Guard", "Small Forward", "Power Forward", "Center"], horizontal=True)
        
        slot_map = {
            "Point Guard": (p1_start, chosen_pg_backup), "Shooting Guard": (p2_start, chosen_sg_backup),
            "Small Forward": (p3_start, chosen_sf_backup), "Power Forward": (p4_start, chosen_pf_backup),
            "Center": (p5_start, chosen_c_backup)
        }
        starter, backup = slot_map[selected_slot_to_compare]
        
        if starter and backup:
            comparison_metrics = ['Market_Value', 'ROI_Score', 'USG%', 'MPG', 'PIR_36', 'PTS_36', 'AST_36', 'TRB_36', 'Stocks_36', 'TS%', '3PAr', 'Height_cm', 'Weight_kg']
            comparison_labels = ['Market Value (€)', 'ROI Score (PIR/100k)', 'Usage Rate (USG%)', 'Minutes Per Game (MPG)', 'Efficiency (PIR_36)', 'Points Per 36\'', 'Assists Per 36\'', 'Total Rebounds Per 36\'', 'Defensive Stocks Per 36\'', 'True Shooting (TS%)', '3-Point Attempt Rate (3PAr)', 'Height (cm)', 'Weight (kg)']
            
            comp_data = []
            for lbl, feat in zip(comparison_labels, comparison_metrics):
                v_start = df.loc[starter, feat]
                v_back = df.loc[backup, feat]
                v_diff = v_back - v_start
                if feat == 'Market_Value': start_str, back_str, diff_str = f"€{int(v_start):,}", f"€{int(v_back):,}", f"€{int(v_diff):+,}"
                elif feat in ['TS%', '3PAr']: start_str, back_str, diff_str = f"{v_start*100:.1f}%", f"{v_back*100:.1f}%", f"{v_diff*100:+.1f}%"
                else: start_str, back_str, diff_str = f"{v_start:.2f}", f"{v_back:.2f}", f"{v_diff:+.2f}"
                comp_data.append({"Advanced Basketball Metric": lbl, f"Starter: {starter}": start_str, f"Backup: {backup}": back_str, "Net Variance": diff_str})
                
            st.table(pd.DataFrame(comp_data).set_index("Advanced Basketball Metric"))
            
            # Radar Overlay
            st_scaled = df_scaled.loc[starter, radar_features].values.tolist() + [df_scaled.loc[starter, radar_features[0]]]
            bk_scaled = df_scaled.loc[backup, radar_features].values.tolist() + [df_scaled.loc[backup, radar_features[0]]]
            
            t_hover_c = [f"<b>{starter}</b><br>{radar_labels[i]}: <b>{df.loc[starter, f]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + [f"<b>{starter}</b>"]
            m_hover_c = [f"<b>{backup}</b><br>{radar_labels[i]}: <b>{df.loc[backup, f]:.2f}</b><br><span style='font-size:10px;color:black;'>{disclaimers[f]}</span>" for i, f in enumerate(radar_features)] + [f"<b>{backup}</b>"]

            fig_comp = go.Figure()
            fig_comp.add_trace(go.Scatterpolar(r=st_scaled, theta=radar_labels + [radar_labels[0]], fill='toself', name=f"Starter: {starter}", line_color='#004b23', text=t_hover_c, hoverinfo='text'))
            fig_comp.add_trace(go.Scatterpolar(r=bk_scaled, theta=radar_labels + [radar_labels[0]], fill='toself', name=f"Backup/Upgrade: {backup}", line_color='#cc0000', text=m_hover_c, hoverinfo='text'))
            fig_comp.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])), height=400, margin=dict(l=40, r=40, t=20, b=20))
            st.plotly_chart(fig_comp, use_container_width=True)

# =========================================================
# TAB 6: FRONT-OFFICE GLOSSARY
# =========================================================
with tab6:
    st.subheader("📋 Πλήρες Υπόμνημα Advanced Μετρικών & Φορμουλών")
    st.markdown("Αυτό το αυτόνομο ευρετήριο επεξηγεί την προέλευση, τη μονάδα μέτρησης και τους ακριβείς μαθηματικούς τύπους των advanced στατιστικών που τροφοδοτούν το AI Terminal.")
    
    st.markdown("#### 1. Δομικά Χαρακτηριστικά & Τακτικοί Ρόλοι")
    glossary_roles = {
        "Στατιστικό": ["Height_cm", "Weight_kg", "MPG (Minutes Per Game)", "USG% (Usage Rate)", "ROI_Score"],
        "Τι Αντιπροσωπεύει": [
            "Το πραγματικό ύψος του αθλητή σε εκατοστά.",
            "Το πραγματικό σωματικό βάρος του αθλητή σε κιλά.",
            "Ο μέσος χρόνος συμμετοχής του παίκτη ανά αγώνα.",
            "Το ποσοστό των ομαδικών κατοχών που ολοκληρώνει ο παίκτης όσο βρίσκεται στο παρκέ.",
            "Return on Investment: Πόσες μονάδες PIR_36 παράγει ο παίκτης ανά 100.000€ του συμβολαίου του."
        ],
        "Μονάδα Μέτρησης / Τύπος": ["Εκατοστά (cm)", "Κιλά (kg)", "Λεπτά ανά Αγώνα", "Επίσημη Εξίσωση FIBA/NBA (Βλέπε παρακάτω)", "PIR_36 / (Market_Value / 100000)"]
    }
    st.table(pd.DataFrame(glossary_roles))

    st.info("💡 **Η Επίσημη Εξίσωση του Usage Rate (USG%):**")
    st.latex(r"USG\% = \frac{(FGA + 0.44 \times FTA + TOV) \times (\frac{Team\_MP}{5})}{MP \times (Team\_FGA + 0.44 \times Team\_FTA + Team\_TOV)} \times 100")

    st.markdown("#### 2. Απόδοση Αναγωγή ανά 36 Λεπτά (Normalize per 36')")
    glossary_per36 = {
        "Μετρική (Per 36')": ["PTS_36", "AST_36", "TRB_36", "DRB_36", "STL_36", "BLK_36", "Stocks_36"],
        "Μαθηματικός Τύπος": ["(PTS / MP) * 36", "(AST / MP) * 36", "(TRB / MP) * 36", "(DRB / MP) * 36", "(STL / MP) * 36", "(BLK / MP) * 36", "STL_36 + BLK_36"]
    }
    st.table(pd.DataFrame(glossary_per36))

    st.markdown("#### 3. Advanced Δείκτες Αποδοτικότητας & Ευστοχίας")
    glossary_adv = {
        "Advanced Metric": ["PIR_36 (Performance Index Rating)", "AST_TO_Ratio", "TS% (True Shooting Percentage)", "eFG% (Effective Field Goal)", "3PAr (3-Point Attempt Rate)", "FTr (Free Throw Rate)"],
        "Μαθηματικός Τύπος": [
            "[(PTS + TRB + AST + STL + BLK) - (FGA - FG) - (FTA - FT) - TOV] / MP * 36",
            "AST / TOV (Αν TOV=0, επιστρέφει το AST)",
            "PTS / [2 * (FGA + 0.44 * FTA)]",
            "(FG + 0.5 * 3P) / FGA",
            "3PA / FGA",
            "FTA / FGA"
        ]
    }
    st.table(pd.DataFrame(glossary_adv))
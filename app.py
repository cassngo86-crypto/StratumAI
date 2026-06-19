# app.py
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import LabelEncoder
import pandas.api.types as papi

from crewai import Crew, Process
from agents import TechMentalHealthCrew
try:
    from tasks import TechMentalHealthTasks
except ImportError:
    TechMentalHealthTasks = None

st.set_page_config(page_title="Universal Business Intelligence Workspace", layout="wide")

st.title("📊 Strategic Data Intelligence Workbench")
st.markdown("Upload operational datasets to resolve structural features and trigger predictive simulators.")

# -------------------------------------------------------------------
# 💾 INITIALIZE GLOBAL STATE MANAGEMENT CONTAINERS
# -------------------------------------------------------------------
if 'df_cleaned' not in st.session_state:
    st.session_state['df_cleaned'] = None
if 'model_results' not in st.session_state:
    st.session_state['model_results'] = None
if 'top_driver' not in st.session_state:
    st.session_state['top_driver'] = "Engineered Structural Interaction Terms"
if 'selected_case' not in st.session_state:
    st.session_state['selected_case'] = "General Multi-Variable Interaction Framework"

# -------------------------------------------------------------------
# 📥 1. DYNAMIC MULTI-FILE UPLOAD LAYER (PURE DATA SEPARATION)
# -------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "Drop your dataset(s) here (Accepts single or multiple CSVs):", 
    type=["csv"], 
    accept_multiple_files=True
)

if uploaded_files:
    @st.cache_data
    def load_raw_datasets(files):
        processed_dfs = []
        for file in files:
            file.seek(0) 
            data = pd.read_csv(file)
            data.columns = data.columns.str.strip()
            if len(files) > 1:
                data['source_file_origin'] = file.name
            for age_col in [c for c in data.columns if 'age' in c.lower()]:
                try:
                    data[age_col] = pd.to_numeric(data[age_col], errors='coerce')
                    if data[age_col].median() > 120:
                        data[age_col] = round(data[age_col] / (365.25 if data[age_col].max() > 10000 else 10))
                    data[age_col] = data[age_col].clip(lower=18, upper=85)
                except:
                    pass
            processed_dfs.append(data)
        return processed_dfs

    raw_dfs = load_raw_datasets(uploaded_files)
    
    # Resolve structural alignment
    if len(raw_dfs) == 1:
        st.session_state['df_cleaned'] = raw_dfs[0]
    else:
        first_cols = set(raw_dfs[0].columns)
        if all(set(d.columns) == first_cols for d in raw_dfs):
            st.session_state['df_cleaned'] = pd.concat(raw_dfs, ignore_index=True)
        else:
            base_df = raw_dfs[0]
            all_intersections = set(base_df.columns)
            for next_df in raw_dfs[1:]:
                all_intersections = all_intersections.intersection(set(next_df.columns))
            common_keys = list(all_intersections)
            if 'source_file_origin' in common_keys: common_keys.remove('source_file_origin')
                
            if common_keys:
                st.warning("🔗 Multiple schemas detected! Confirm row alignment primary key identifier:")
                selected_join_key = st.selectbox("Select Primary Key / ID Column:", common_keys, key="manual_pipeline_join_key")
                
                df_merged = raw_dfs[0].copy()
                for next_df in raw_dfs[1:]:
                    df_merged = pd.merge(df_merged, next_df, on=selected_join_key, how='inner', suffixes=('', '_drop'))
                st.session_state['df_cleaned'] = df_merged.loc[:, ~df_merged.columns.str.endswith('_drop')]
            else:
                st.error("❌ Schema Mismatch: No common columns found to link files.")
                st.session_state['df_cleaned'] = raw_dfs[0]

# -------------------------------------------------------------------
# 🚀 CORE ANALYTICAL EXECUTION BLOCK (IF DATA LOADED)
# -------------------------------------------------------------------
if st.session_state['df_cleaned'] is not None:
    df = st.session_state['df_cleaned']
    all_columns = list(df.columns)
    
    # Automated KPI Panel Block
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Total Records", f"{len(df):,}", "Rows Stacked/Merged")
    kpi2.metric("Dataset Width", f"{len(df.columns)} Attributes", "Columns Synced")
    kpi3.metric("Data Gaps", f"{df.isnull().sum().sum():,} Cells", "Null Count")
    
    st.markdown("---")
    
    # -------------------------------------------------------------------
    # 🎛️ 2. COLUMN MAPPING & CONFIGURATION CONTROL REGION
    # -------------------------------------------------------------------
    # -------------------------------------------------------------------
    # 🎛️ 2. COLUMN MAPPING & CONFIGURATION CONTROL REGION
    # -------------------------------------------------------------------
    def find_best_column(names, candidates):
        for c in candidates:
            match = [col for col in names if c.lower() in col.lower()]
            if match: return match[0]
        return None

    # Auto-scouts, but lets you change it directly in the UI
    scouted_target = find_best_column(all_columns, ["default", "flag", "status", "target", "disease", "outcome"]) or all_columns[-1]
    
    st.markdown("### 🎯 Objective Configuration")
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        # 🌟 NEW: Explicit Target Variable Dropdown Selection
        target_col = st.selectbox("Select the Target Variable to Predict:", all_columns, index=all_columns.index(scouted_target))
    with t_col2:
        p_days_col = find_best_column(all_columns, ["processing", "process", "proc", "approval", "duration", "days"])
        f_days_col = find_best_column(all_columns, ["funding", "fund", "disburse"])
        o_days_col = find_best_column(all_columns, ["outstanding", "due", "out", "exposure", "shipping_cost"])
        cat_col = find_best_column(all_columns, ["country", "region", "geo", "state", "location", "department", "gender"])
        age_col = find_best_column(all_columns, ["age", "demographic"])

    ml_framework_cases = {}
    ml_framework_cases["General Multi-Variable Interaction Framework"] = {"type": "generic", "desc": f"Constructs multi-variable cross interaction patterns to predict `{target_col}`."}
    if p_days_col or f_days_col or o_days_col:
        ml_framework_cases["Operational Efficiency & Credit Risk Evaluation Pipeline"] = {"type": "risk", "desc": f"Interacts delivery/processing costs with attributes to predict `{target_col}`."}
    
    st.session_state['selected_case'] = st.selectbox("Choose Framework Architecture Mapping:", list(ml_framework_cases.keys()))
    case_meta = ml_framework_cases[st.session_state['selected_case']]
    
    # -------------------------------------------------------------------
    # ⚡ 3. CONTROLS COCKPIT - GLOBAL SLIDERS MOVED UP STREAM TO INFLUENCE PIPELINE
    # -------------------------------------------------------------------
    st.markdown("### 🎛️ Model Hyperparameter & Tuning Constraints")
    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        est_count = st.slider("Random Forest Tree Depth Estimators (n_estimators):", 10, 300, 100, step=10)
    with ctrl_col2:
        test_ratio = st.slider("Evaluation Splitting Holdout Ratio (Test Size):", 0.10, 0.50, 0.25, step=0.05)

    # -------------------------------------------------------------------
    # 🤖 4. MATHEMATICAL ENGINE PIPELINE RUNNER (EXPLICIT DIAGNOSTIC EDITION)
    # -------------------------------------------------------------------
    if st.button("Execute Framework Model Pipeline", type="primary") or st.session_state['model_results'] is None:
        
        # Create a fresh copy to isolate mutations
        model_df = df.copy()
        
        # 1. Clean tracking columns and highly unique write-in strings immediately
        blacklist = ['timestamp', 'comments', 'id']
        all_potential_features = [
            c for c in all_columns 
            if c != target_col and not any(b in c.lower() for b in blacklist)
        ]
        
        final_training_features = []
        
        # 2. Convert and Encode Features
        for col in all_potential_features:
            if papi.is_numeric_dtype(model_df[col]):
                # Fill numbers with median values safely
                med = model_df[col].median()
                model_df[col] = pd.to_numeric(model_df[col], errors='coerce').fillna(med if not pd.isna(med) else 0)
                final_training_features.append(col)
            else:
                # Process Survey Text Categoricals
                model_df[col] = model_df[col].astype(str).str.strip()
                mode_vals = model_df[col].mode()
                fallback = mode_vals.iloc[0] if not mode_vals.empty else "Missing"
                model_df[col] = model_df[col].replace(["nan", "None", "", "NA"], fallback).fillna(fallback)
                
                # Only train on structured multiple-choice attributes (under 20 unique responses)
                if 1 < model_df[col].nunique() <= 20:
                    le_feat = LabelEncoder()
                    encoded_name = f"{col}_encoded"
                    model_df[encoded_name] = le_feat.fit_transform(model_df[col])
                    final_training_features.append(encoded_name)

        # 3. Secure matching row matrices
        X = model_df[final_training_features].select_dtypes(include=[np.number]).fillna(0)
        
        # Force a safe, categorical LabelEncoder transformation on the Target column
        model_df[target_col] = model_df[target_col].astype(str).str.strip().fillna("Unknown")
        le_target = LabelEncoder()
        model_df["TARGET_Y"] = le_target.fit_transform(model_df[target_col])
        y = model_df["TARGET_Y"]

        # 💡 Live Status Indicators printed to UI to verify alignment
        st.write(f"⚙️ **Data Matrix Specs:** Shape: {X.shape} | Target Variations: {y.nunique()} Classes")

        if not X.empty and len(X) == len(y):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_ratio, random_state=42)

            # Fit Random Forest Classifier
            model_engine = RandomForestClassifier(n_estimators=est_count, random_state=42, max_depth=6)
            model_engine.fit(X_train, y_train)
            
            score = accuracy_score(y_test, model_engine.predict(X_test))
            
            # Save metrics safely to session state
            st.session_state['model_results'] = {
                'lbl': "Framework Predictive Accuracy",
                'fmt': f"{score * 100:.2f}%",
                'features': list(X.columns),
                'importances': list(model_engine.feature_importances_)
            }
            st.session_state['top_driver'] = X.columns[np.argmax(model_engine.feature_importances_)] if len(X.columns) > 0 else "Engineered Vectors"
            st.toast("🔮 Model pipeline executed successfully!")
            st.rerun()
        else:
            st.error("❌ Vector Alignment Mismatch: Check that your selected Target Column isn't entirely empty or a unique row ID.")

    # -------------------------------------------------------------------
    # 🖥️ 5. INTERACTIVE WORKSPACE MODULES (PRESERVED STATE DISPLAY COCKPIT)
    # -------------------------------------------------------------------
    st.header(f"🤖 Active Framework Diagnostics: {st.session_state['selected_case']}")
    
    tab1, tab2, tab3 = st.tabs(["📊 Descriptive Analytics", "🔗 Advanced Feature Association", "🔮 Predictive Engine Drivers"])
    
    with tab1:
        st.subheader("📋 Dataset Statistical Distribution Profiles")
        
        # 🌟 FORCE RENDER: This radio button will now show up unconditionally
        profile_mode = st.radio(
            "Select Analytics Grain Focus:", 
            ["Continuous Variables (Numeric Summary)", "Categorical Attributes (Text / Survey Summary)"], 
            key="global_profile_mode_toggle",
            horizontal=True
        )
        
        # Guard against empty filtering passes safely
        numeric_df = df.select_dtypes(include=[np.number])
        categorical_df = df.select_dtypes(exclude=[np.number])
        
        if profile_mode == "Continuous Variables (Numeric Summary)":
            if not numeric_df.empty:
                st.dataframe(df.describe(include=[np.number]).T, use_container_width=True)
            else:
                st.info("No continuous numeric columns found in the active layout dataframe.")
        else:
            if not categorical_df.empty:
                st.dataframe(df.describe(exclude=[np.number]).T, use_container_width=True)
            else:
                st.info("No categorical text columns found in the active layout dataframe.")
                
    with tab2:
        st.subheader("🔗 Multi-Variable Feature Association Maps")
        
        # Gather all real numeric columns (including your newly encoded ones if the model ran)
        v_cols = [c for c in df.columns if papi.is_numeric_dtype(df[c]) and df[c].nunique() > 1 and not c.lower().endswith('id')]
        
        if len(v_cols) >= 2:
            # We have enough numerical attributes to draw a real, dynamic matrix
            corr_mat = df[v_cols].corr()
            fig_corr = px.imshow(
                corr_mat, 
                text_auto=".2f", 
                color_continuous_scale=px.colors.diverging.RdBu_r,
                title="Variable Interaction Correlation Matrix"
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            # 💡 SURVEY FALLBACK: If Age is the only numeric column, show a cross-tabulation matrix of text features
            text_cols = [c for c in df.columns if not papi.is_numeric_dtype(df[c]) and df[c].nunique() <= 15 and not c.lower().endswith('id')]
            
            if len(text_cols) >= 2:
                st.info("📊 Survey/Classification Profile Detected. Generating an interactive Categorical Cross-Tabulation to investigate text behaviors:")
                
                c1, c2 = st.columns(2)
                with c1:
                    feature_x = st.selectbox("Select Splitting Factor (X-Axis):", text_cols, index=0)
                with c2:
                    feature_y = st.selectbox("Select Target Segment (Color Breakdown):", text_cols, index=min(1, len(text_cols)-1))
                
                # Build normalized percentage crosstab representation
                cross_tab = pd.crosstab(df[feature_x], df[feature_y], normalize='index') * 100
                fig_cross = px.bar(
                    cross_tab, 
                    title=f"Distribution Split: Profile of {feature_y} Across {feature_x} Levels", 
                    barmode="group",
                    color_discrete_sequence=px.colors.qualitative.Safe
                )
                st.plotly_chart(fig_cross, use_container_width=True)
            else:
                st.info("Insufficient unique column attributes found to calculate association graphics.")
    with tab3:
        st.subheader("🔮 Predictive Drivers Model Result Panel")
        
        if st.session_state['model_results'] is not None:
            res = st.session_state['model_results']
            m_col1, m_col2 = st.columns([1, 2])
            with m_col1:
                st.metric(label=res['lbl'], value=res['fmt'])
                st.markdown("**Processed Training Variables:**")
                # Remove suffix strings to display clean variable names in the UI list
                for f in res['features']: 
                    st.write(f"- `{f.replace('_encoded', '')}`")
            with m_col2:
                feat_imp_df = pd.DataFrame({
                    'Feature Component': [f.replace('_encoded', '') for f in res['features']],
                    'Relative Importance': res['importances']
                }).sort_values(by='Relative Importance', ascending=True)
                
                fig_imp = px.bar(
                    feat_imp_df, 
                    x='Relative Importance', 
                    y='Feature Component', 
                    orientation='h', 
                    title="Feature Metric Contributions",
                    color='Relative Importance',
                    color_continuous_scale=px.colors.sequential.Tealgrn
                )
                st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Pipeline processing parameters pending verification runs. Click 'Execute Framework Model Pipeline' above to calculate drivers.")
    # -------------------------------------------------------------------
    # 🧠 6. DEEP-DIVE COOPERATIVE AGENT ROADMAP ENGINE (LOCKED AT THE END)
    # -------------------------------------------------------------------
    st.markdown("---")
    st.header("📋 Strategic Execution Phase")
    st.subheader(f"🧠 AI Roadmap Synthesis Environment")
    
    if st.button("Compile Executive Strategic Roadmap", type="primary"):
        if TechMentalHealthTasks is None:
            st.error("❌ CrewAI components missing from standard path vectors.")
        else:
            with st.spinner("Processing analytical framework variables across operational agents..."):
                try:
                    leadership_translation = "Risk & Operations Leadership" if case_meta.get("type") in ["risk", "bottleneck"] else "Strategic Enterprise Leadership"
                    
                    dataset_context = (
                        f"The user has selected the custom data framework: '{st.session_state['selected_case']}'.\n"
                        f"The primary focus target column is `{target_col}`.\n"
                        f"The statistical machine learning loops have resolved that the highest impact driver variable is `{st.session_state['top_driver']}`.\n\n"
                        f"DOCUMENTATION CONFIGURATION OVERRIDES:\n"
                        f"1. Section 5 MUST be titled exactly: '5. Business Insights (Translation for {leadership_translation})'.\n"
                        f"2. Section 6 and Section 9 MUST explicitly display the title framework tracker string: '{st.session_state['selected_case']}'."
                    )
                    
                    crew_factory = TechMentalHealthCrew()
                    tasks_factory = TechMentalHealthTasks()
                    
                    p_agt, e_agt, s_agt, r_agt = crew_factory.data_profiler(), crew_factory.data_engineer(), crew_factory.statistical_analyst(), crew_factory.report_synthesizer()
                    t1 = tasks_factory.profile_task(p_agt, dataset_context)
                    t2 = tasks_factory.engineer_task(e_agt, dataset_context)
                    t3 = tasks_factory.analyze_task(s_agt, dataset_context)
                    t4 = tasks_factory.synthesize_task(r_agt, [t1, t2, t3], dataset_context)
                    
                    analysis_crew = Crew(agents=[p_agt, e_agt, s_agt, r_agt], tasks=[t1, t2, t3, t4], process=Process.sequential, verbose=False)
                    
                    # Store final roadmap document into session memory states to secure view retention
                    st.session_state['final_executive_roadmap'] = analysis_crew.kickoff().raw
                    st.toast("🎯 Executive Roadmap successfully appended to layout base layer.")
                except Exception as ex:
                    st.error(f"Agent Engine Loop Interrupted: {str(ex)}")

    # Display Roadmap at the absolute bottom layer if it has been generated
    if 'final_executive_roadmap' in st.session_state and st.session_state['final_executive_roadmap']:
        st.markdown("---")
        st.success("✅ Executive Roadmap Successfully Compiled!")
        st.markdown(st.session_state['final_executive_roadmap'])
else:
    st.info("👋 Welcome! Please upload your dataset to launch the updated rectification pipeline.")
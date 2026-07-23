import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="🏠 House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS STYLING
# ============================================================
st.markdown("""
<style>
    /* Main Container */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* Title Styling */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        color: #1e3a8a;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }

    .sub-title {
        font-size: 1.2rem;
        text-align: center;
        color: #64748b;
        margin-bottom: 2rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a8a 0%, #0f172a 100%);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #0066CC 0%, #0052a3 100%);
        color: white;
        border-radius: 12px;
        height: 50px;
        width: 100%;
        font-size: 18px;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 102, 204, 0.3);
        transition: all 0.3s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 102, 204, 0.4);
    }

    /* Metric Cards */
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        text-align: center;
        transition: transform 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-5px);
    }

    /* Section Headers */
    h1, h2, h3 {
        color: #1e3a8a !important;
    }

    /* Dataframe Styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #64748b;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER SECTION
# ============================================================
st.markdown("<p class='main-title'>🏠 House Price Prediction System</p>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Machine Learning Internship Project | Built with Streamlit</p>", unsafe_allow_html=True)

# ============================================================
# DATA LOADING (Cached for Performance)
# ============================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_data():
    """Load and cache the dataset for better performance."""
    try:
        df = pd.read_csv("House Price India.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Dataset file 'House Price India.csv' not found! Please ensure the file is in the same directory.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        return pd.DataFrame()

# Load data
df = load_data()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    ["🏠 Home", "📊 EDA", "🤖 Prediction", "📈 Model Comparison", "ℹ️ About"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip:** Use the sidebar to navigate between different sections of the app.")

# ============================================================
# HOME PAGE
# ============================================================
if page == "🏠 Home":
    st.header("📋 Project Overview")

    if df.empty:
        st.warning("⚠️ No data loaded. Please check your dataset file.")
    else:
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("📊 Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("📈 Total Columns", df.shape[1])
        with col3:
            missing_count = df.isnull().sum().sum()
            st.metric("⚠️ Missing Values", f"{missing_count:,}")
        with col4:
            st.metric("📁 File Size", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")

        st.write("---")

        # Dataset Preview
        st.subheader("🔍 Dataset Preview (First 10 Rows)")
        st.dataframe(df.head(10), use_container_width=True)

        st.write("---")

        # Columns Info
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("📋 Column Names")
            columns_df = pd.DataFrame({
                "S.No.": range(1, len(df.columns) + 1),
                "Column Name": df.columns
            })
            st.dataframe(columns_df, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("📊 Data Types")
            dtype_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str)
            })
            st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.write("---")

        # Quick Stats
        st.subheader("⚡ Quick Statistics")
        st.dataframe(df.describe().T, use_container_width=True)

# ============================================================
# EDA PAGE
# ============================================================
elif page == "📊 EDA":
    st.header("📊 Exploratory Data Analysis")

    if df.empty:
        st.warning("⚠️ No data available for analysis.")
    else:
        data = df.copy()

        # Missing Values Analysis
        st.subheader("🔍 Missing Values Analysis")
        missing = data.isnull().sum()
        missing_df = missing[missing > 0].reset_index()
        missing_df.columns = ["Column", "Missing Count"]

        if not missing_df.empty:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

            # Visualize missing values
            fig, ax = plt.subplots(figsize=(10, 4))
            missing_df.plot(x="Column", y="Missing Count", kind="bar", ax=ax, color="#e74c3c")
            ax.set_title("Missing Values by Column", fontsize=14, fontweight="bold")
            ax.set_ylabel("Count")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("✅ No missing values found in the dataset!")

        # Clean data
        data = data.dropna()
        st.info(f"📊 Dataset shape after cleaning: **{data.shape[0]} rows × {data.shape[1]} columns**")

        st.write("---")

        # Statistical Summary
        st.subheader("📋 Statistical Summary")
        st.dataframe(data.describe().T, use_container_width=True)

        st.write("---")

        # Get numerical columns
        numerical_cols = list(data.select_dtypes(include=[np.number]).columns)

        if numerical_cols:
            # Histogram
            st.subheader("📈 Distribution Analysis (Histogram)")
            feature = st.selectbox("Select a numerical feature:", numerical_cols, key="hist")

            col1, col2 = st.columns([3, 1])
            with col1:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(data[feature], bins=30, color="#3498db", edgecolor="white", alpha=0.8)
                ax.set_title(f"Distribution of {feature}", fontsize=14, fontweight="bold")
                ax.set_xlabel(feature)
                ax.set_ylabel("Frequency")
                ax.grid(axis="y", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col2:
                st.metric("Mean", f"{data[feature].mean():.2f}")
                st.metric("Median", f"{data[feature].median():.2f}")
                st.metric("Std Dev", f"{data[feature].std():.2f}")
                st.metric("Min", f"{data[feature].min():.2f}")
                st.metric("Max", f"{data[feature].max():.2f}")

            st.write("---")

            # Box Plot
            st.subheader("📦 Outlier Analysis (Box Plot)")
            feature2 = st.selectbox("Select a feature for boxplot:", numerical_cols, key="box")

            fig2, ax2 = plt.subplots(figsize=(10, 4))
            bp = ax2.boxplot(data[feature2], patch_artist=True, 
                             boxprops=dict(facecolor="#9b59b6", color="#8e44ad"),
                             medianprops=dict(color="white", linewidth=2))
            ax2.set_title(f"Box Plot of {feature2}", fontsize=14, fontweight="bold")
            ax2.set_ylabel(feature2)
            ax2.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

            st.write("---")

            # Correlation Heatmap
            st.subheader("🔥 Correlation Heatmap")

            if len(numerical_cols) > 1:
                corr = data[numerical_cols].corr()

                fig3, ax3 = plt.subplots(figsize=(14, 10))
                sns.heatmap(corr, annot=True, cmap="RdYlBu_r", center=0, 
                           fmt=".2f", linewidths=0.5, ax=ax3, cbar_kws={"shrink": 0.8})
                ax3.set_title("Feature Correlation Matrix", fontsize=16, fontweight="bold", pad=20)
                plt.tight_layout()
                st.pyplot(fig3)
                plt.close(fig3)

                st.write("---")

                # Correlation Table
                st.subheader("📊 Correlation Matrix (Table)")
                st.dataframe(corr, use_container_width=True)
            else:
                st.info("ℹ️ Need at least 2 numerical columns for correlation analysis.")

# ============================================================
# MODEL COMPARISON PAGE
# ============================================================
elif page == "📈 Model Comparison":
    st.header("📈 Machine Learning Model Comparison")

    if df.empty:
        st.warning("⚠️ No data available for model training.")
    else:
        with st.spinner("🔄 Training models... Please wait..."):
            data = df.copy()
            data.dropna(inplace=True)

            # Encode categorical columns
            le = LabelEncoder()
            categorical_cols = data.select_dtypes(include="object").columns
            for col in categorical_cols:
                data[col] = le.fit_transform(data[col].astype(str))

            target = "Price"

            if target not in data.columns:
                st.error(f"❌ Target column '{target}' not found in dataset.")
                st.info(f"Available columns: {list(data.columns)}")
            else:
                X = data.drop(target, axis=1)
                y = data[target]

                # Train Test Split
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.20, random_state=42
                )

                # Initialize Models
                models = {
                    "Linear Regression": LinearRegression(),
                    "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=10),
                    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                }

                # Train and Evaluate
                results = []
                predictions = {}

                for name, model in models.items():
                    model.fit(X_train, y_train)
                    pred = model.predict(X_test)
                    predictions[name] = pred

                    results.append({
                        "Model": name,
                        "R² Score": r2_score(y_test, pred),
                        "MAE": mean_absolute_error(y_test, pred),
                        "RMSE": np.sqrt(np.mean((y_test - pred) ** 2))
                    })

                results_df = pd.DataFrame(results)

                st.success("✅ Models trained successfully!")

                st.write("---")

                # Results Table
                st.subheader("📋 Model Performance Comparison")
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                # Best Model
                best = results_df.sort_values("R² Score", ascending=False).iloc[0]
                st.balloons()

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🏆 Best Model", best["Model"])
                with col2:
                    st.metric("📊 R² Score", f"{best['R² Score']:.4f}")
                with col3:
                    st.metric("📉 MAE", f"{best['MAE']:,.2f}")

                st.write("---")

                # Performance Visualization
                st.subheader("📊 Performance Visualization")

                col_chart1, col_chart2 = st.columns(2)

                with col_chart1:
                    fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
                    colors = ["#e74c3c", "#f39c12", "#27ae60"]
                    bars = ax_bar.bar(results_df["Model"], results_df["R² Score"], color=colors, edgecolor="white", linewidth=2)
                    ax_bar.set_title("R² Score Comparison", fontsize=14, fontweight="bold")
                    ax_bar.set_ylabel("R² Score")
                    ax_bar.set_ylim(0, 1)
                    for bar, score in zip(bars, results_df["R² Score"]):
                        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                                   f"{score:.4f}", ha="center", va="bottom", fontweight="bold")
                    plt.tight_layout()
                    st.pyplot(fig_bar)
                    plt.close(fig_bar)

                with col_chart2:
                    fig_mae, ax_mae = plt.subplots(figsize=(8, 5))
                    bars_mae = ax_mae.bar(results_df["Model"], results_df["MAE"], color=colors, edgecolor="white", linewidth=2)
                    ax_mae.set_title("MAE Comparison (Lower is Better)", fontsize=14, fontweight="bold")
                    ax_mae.set_ylabel("Mean Absolute Error")
                    for bar, mae in zip(bars_mae, results_df["MAE"]):
                        ax_mae.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(results_df["MAE"])*0.01, 
                                   f"{mae:,.0f}", ha="center", va="bottom", fontweight="bold")
                    plt.tight_layout()
                    st.pyplot(fig_mae)
                    plt.close(fig_mae)

                st.write("---")

                # Feature Importance (Random Forest)
                st.subheader("⭐ Feature Importance (Random Forest)")

                rf_model = models["Random Forest"]
                importance_df = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": rf_model.feature_importances_
                }).sort_values("Importance", ascending=False)

                col_imp1, col_imp2 = st.columns([2, 1])

                with col_imp1:
                    fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
                    top_features = importance_df.head(10)
                    ax_imp.barh(top_features["Feature"][::-1], top_features["Importance"][::-1], color="#3498db")
                    ax_imp.set_title("Top 10 Feature Importances", fontsize=14, fontweight="bold")
                    ax_imp.set_xlabel("Importance Score")
                    plt.tight_layout()
                    st.pyplot(fig_imp)
                    plt.close(fig_imp)

                with col_imp2:
                    st.dataframe(importance_df.head(10), use_container_width=True, hide_index=True)

                st.write("---")

                # Actual vs Predicted
                st.subheader("📉 Actual vs Predicted (Best Model: Random Forest)")

                fig_scatter, ax_scatter = plt.subplots(figsize=(10, 7))
                rf_pred = predictions["Random Forest"]
                ax_scatter.scatter(y_test, rf_pred, alpha=0.5, color="#3498db", s=30)

                # Perfect prediction line
                min_val = min(y_test.min(), rf_pred.min())
                max_val = max(y_test.max(), rf_pred.max())
                ax_scatter.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")

                ax_scatter.set_xlabel("Actual Price", fontsize=12)
                ax_scatter.set_ylabel("Predicted Price", fontsize=12)
                ax_scatter.set_title("Random Forest: Actual vs Predicted", fontsize=14, fontweight="bold")
                ax_scatter.legend()
                ax_scatter.grid(alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_scatter)
                plt.close(fig_scatter)

# ============================================================
# PREDICTION PAGE
# ============================================================
elif page == "🤖 Prediction":
    st.header("🏠 House Price Prediction")

    if df.empty:
        st.warning("⚠️ No data available for prediction.")
    else:
        with st.spinner("🔄 Preparing model..."):
            data = df.copy()
            data.dropna(inplace=True)

            # Encode categorical columns
            le = LabelEncoder()
            categorical_cols = data.select_dtypes(include="object").columns
            for col in categorical_cols:
                data[col] = le.fit_transform(data[col].astype(str))

            target = "Price"

            if target not in data.columns:
                st.error(f"❌ Target column '{target}' not found.")
            else:
                X = data.drop(target, axis=1)
                y = data[target]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.20, random_state=42
                )

                # Train Final Model
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                model.fit(X_train, y_train)

                st.success("✅ Model is ready for predictions!")

                st.write("---")

                # Input Form
                st.subheader("📝 Enter House Details")

                user_input = {}
                columns = list(X.columns)

                # Create input fields in 3 columns
                cols_per_row = 3
                for i in range(0, len(columns), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for j, col_idx in enumerate(range(i, min(i + cols_per_row, len(columns)))):
                        feature = columns[col_idx]
                        default_value = float(X[feature].median())

                        with row_cols[j]:
                            user_input[feature] = st.number_input(
                                f"📌 {feature}",
                                value=default_value,
                                format="%.2f",
                                help=f"Median value: {default_value:.2f}"
                            )

                input_df = pd.DataFrame([user_input])

                st.write("---")

                # Prediction Button
                if st.button("🔮 Predict House Price", use_container_width=True):
                    with st.spinner("🧮 Calculating..."):
                        prediction = model.predict(input_df)[0]

                        st.balloons()

                        # Display Prediction
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                    padding: 30px; border-radius: 20px; text-align: center; 
                                    color: white; margin: 20px 0;">
                            <h2 style="color: white; margin: 0;">🏠 Estimated House Price</h2>
                            <h1 style="color: white; font-size: 3rem; margin: 10px 0;">₹ {prediction:,.2f}</h1>
                            <p style="color: rgba(255,255,255,0.8);">Predicted using Random Forest Regressor</p>
                        </div>
                        """, unsafe_allow_html=True)

                        # Summary Table
                        st.subheader("📋 Input Summary")
                        summary_df = pd.DataFrame({
                            "Feature": input_df.columns,
                            "Value": input_df.iloc[0].values,
                            "Unit": ["-"] * len(input_df.columns)
                        })
                        st.dataframe(summary_df, use_container_width=True, hide_index=True)

                        st.info("💡 This prediction is an estimate based on the trained Random Forest model.")

# ============================================================
# ABOUT PAGE
# ============================================================
elif page == "ℹ️ About":
    st.header("ℹ️ About This Project")

    st.markdown("""
    <div style="background: white; padding: 25px; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.08);">
        <h2 style="color: #1e3a8a;">🏠 House Price Prediction Using Machine Learning</h2>
        <p style="font-size: 1.1rem; color: #475569;">
            This project predicts house prices using different Machine Learning Regression algorithms.
            It helps buyers and sellers estimate property prices based on various house features.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("---")

    # Project Objectives
    st.subheader("🎯 Project Objectives")
    objectives = [
        "Predict house prices accurately using ML models",
        "Compare multiple Machine Learning regression algorithms",
        "Perform comprehensive Exploratory Data Analysis (EDA)",
        "Deploy the project as an interactive Streamlit web application"
    ]
    for obj in objectives:
        st.markdown(f"✅ {obj}")

    st.write("---")

    # Technologies Used
    st.subheader("⚙️ Technologies Used")

    tech_data = {
        "Technology": ["Python", "Pandas", "NumPy", "Matplotlib", "Seaborn", "Scikit-learn", "Streamlit"],
        "Purpose": ["Programming Language", "Data Manipulation", "Numerical Computing", 
                   "Data Visualization", "Statistical Visualization", "Machine Learning", "Web App Framework"],
        "Version": ["3.10+", "2.0+", "1.24+", "3.7+", "0.12+", "1.3+", "1.28+"]
    }
    tech_df = pd.DataFrame(tech_data)
    st.dataframe(tech_df, use_container_width=True, hide_index=True)

    st.write("---")

    # ML Models
    st.subheader("🤖 Machine Learning Models")

    col_m1, col_m2, col_m3 = st.columns(3)

    with col_m1:
        st.markdown("""
        <div style="background: #e8f4fd; padding: 20px; border-radius: 12px; text-align: center;">
            <h4 style="color: #0066CC;">📈 Linear Regression</h4>
            <p style="color: #64748b; font-size: 0.9rem;">Simple baseline model for price prediction</p>
        </div>
        """, unsafe_allow_html=True)

    with col_m2:
        st.markdown("""
        <div style="background: #fef3c7; padding: 20px; border-radius: 12px; text-align: center;">
            <h4 style="color: #d97706;">🌳 Decision Tree</h4>
            <p style="color: #64748b; font-size: 0.9rem;">Tree-based model for non-linear relationships</p>
        </div>
        """, unsafe_allow_html=True)

    with col_m3:
        st.markdown("""
        <div style="background: #d1fae5; padding: 20px; border-radius: 12px; text-align: center;">
            <h4 style="color: #059669;">🌲 Random Forest</h4>
            <p style="color: #64748b; font-size: 0.9rem;">Ensemble model for best accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("---")

    # Workflow
    st.subheader("📋 Project Workflow")

    workflow_steps = [
        ("📁 Dataset Collection", "Gather house price data with relevant features"),
        ("🧹 Data Cleaning", "Handle missing values and outliers"),
        ("📊 EDA", "Explore patterns and relationships in data"),
        ("🔧 Feature Engineering", "Encode categorical variables and scale features"),
        ("✂️ Train-Test Split", "Split data for training and evaluation"),
        ("🤖 Model Training", "Train multiple regression models"),
        ("📈 Model Evaluation", "Compare models using R², MAE, RMSE metrics"),
        ("🚀 Deployment", "Deploy as interactive Streamlit application")
    ]

    for step, desc in workflow_steps:
        st.markdown(f"**{step}** → {desc}")

    st.write("---")

    # Developer Info
    st.subheader("👨‍💻 Developed By")
    st.info("""
    **Machine Learning Internship Project**

    House Price Prediction Using Machine Learning

    Built with ❤️ using Python and Streamlit
    """)

    st.success("🎉 Project Completed Successfully!")

# ============================================================
# FOOTER
# ============================================================
st.write("---")
st.markdown("""
<div class="footer">
    <p>❤️ Developed with <b>Streamlit</b> | House Price Prediction Project</p>
    <p style="font-size: 0.8rem; color: #94a3b8;">© 2024 ML Internship Project</p>
</div>
""", unsafe_allow_html=True)
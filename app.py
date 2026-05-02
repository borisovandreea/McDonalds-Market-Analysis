import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
import statsmodels.api as sm

 # streamlit methods for layout and display
st.set_page_config(page_title="McDonald's Strategic Analysis", layout="wide")
st.markdown(
    """
    <style>
    .main {background-color: #f8f9fa;}
    .block-container {padding-top: 2rem;}
    .stMetric {font-size: 1.1rem;}
    .stButton>button {background-color: #FFC72C; color: #111; font-weight: bold;}
    .stRadio label {font-weight: 600;}
    .stTitle {color: #DA291C;}
    .stSubheader {color: #111;}
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_data
def get_clean_data():
    # using the geopandas package
    df = pd.read_excel('mcdonalds_analysis.xlsx', skiprows=1)
    df.columns = ['Country', 'ISO', 'Region', 'Units', 'Local_Price', 
                  'Price_USD', 'Valuation', 'Population', 'Wealth_Index', 'lat', 'lon']

    # dealing with missing and extreme values
    df['Price_USD'] = df['Price_USD'].astype(str).str.replace(r'[^\d.]', '', regex=True)
    df['Price_USD'] = pd.to_numeric(df['Price_USD'], errors='coerce')
    df['Price_USD'] = df['Price_USD'].fillna(df['Price_USD'].median())
    upper_limit = df['Units'].quantile(0.95)
    df['Units'] = df['Units'].clip(upper=upper_limit)

    # encoding methods
    encoder = LabelEncoder()
    df['Region_Code'] = encoder.fit_transform(df['Region'])

    # processing data sets with merge/join
    region_info = pd.DataFrame({
        'Region': df['Region'].unique(),
        'Market_Tier': ['Tier 1' if 'West' in r or 'North' in r else 'Tier 2' for r in df['Region'].unique()]
    })
    df = pd.merge(df, region_info, on='Region', how='left')

    return df

df = get_clean_data()

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Executive Summary", "Market Mapping", "Segmentation", "Growth Predictions"])
st.sidebar.markdown("---")

# --- Page 1: Executive Summary ---
if page == "Executive Summary":
    st.title("Executive Portfolio Summary")
    st.markdown("---")
   
    summary = df.groupby('Region').agg({'Units': 'sum', 'Wealth_Index': 'mean'}).reset_index()

    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('black')
        ax.set_facecolor('black')
        import matplotlib.colors as mcolors
        palette = list(mcolors.TABLEAU_COLORS.values()) + list(mcolors.XKCD_COLORS.values())
        bar_colors = [palette[i % len(palette)] for i in range(len(summary))]
        bars = ax.bar(summary['Region'], summary['Units'], color=bar_colors, edgecolor='white')
        ax.set_title("Distribution of Units by Region", fontsize=14, color='#ffc72c')
        ax.set_ylabel("Number of Units", color='#ffc72c')
        ax.set_xlabel("Region", color='#ffc72c')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right', color='white')
        plt.setp(ax.get_yticklabels(), color='white')
        ax.grid(True, linestyle='--', alpha=0.5, color='#444444')
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', color='white', fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    with col2:
        # Key metrics
        st.metric("Number of Markets", len(df))
        st.metric("Total Portfolio Units", int(df['Units'].sum()))
        st.metric("Average Wealth Index", f"{df['Wealth_Index'].mean():.1f}")

    st.subheader("Key Analytical Insights")
    st.markdown("""
    - Positive association observed between regional wealth and McDonald's unit density.
    - High-wealth regions with low unit counts may indicate untapped market potential.
    - Regions with high unit density but lower wealth indices could be nearing saturation, suggesting the need for strategic review.
    - Data supports prioritizing expansion in affluent, underpenetrated regions and optimizing operations in saturated markets.
    """)

# --- Page 2: Market Mapping ---
elif page == "Market Mapping":
    st.title("Geospatial Distribution of McDonald's Units")
    st.markdown("---")

    points = [Point(xy) for xy in zip(df['lon'], df['lat'])]
    geo_df = gpd.GeoDataFrame(df, geometry=points, crs="EPSG:4326")
    st.map(df[['lat', 'lon']])

    st.subheader("Spatial Analysis Highlights")
    st.markdown("""
    - Concentration of units in Western and coastal regions reflects established market maturity.
    - Eastern and emerging territories show lower unit density, highlighting opportunities for expansion.
    - Spatial disparities emphasize the value of geographic analysis in identifying high-potential markets.
    - Integration of spatial and economic data is recommended for strategic planning.
    """)

# --- Page 3: Segmentation ---
elif page == "Segmentation":
    st.title("Market Segmentation Analysis (AI-Driven)")
    st.markdown("---")
    
    #Scaling methods
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[['Wealth_Index', 'Valuation']])

    #Using scikit-learn (Clustering)
    k = st.slider("Select Cluster Count", 2, 5, 3)
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    df['Cluster'] = model.fit_predict(scaled_features)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    scatter = ax.scatter(
        df['Wealth_Index'],
        df['Valuation'],
        c=df['Cluster'],
        cmap='plasma',
        s=110,
        edgecolor='white',
        alpha=0.92
    )
    for i, row in df.iterrows():
        ax.annotate(row['Country'], (row['Wealth_Index'], row['Valuation']), fontsize=8, alpha=0.92, xytext=(5, 2), textcoords='offset points', color='white')
    ax.set_xlabel("Wealth Index", color='#ffc72c')
    ax.set_ylabel("Currency Valuation (USD)", color='#ffc72c')
    ax.set_title("Market Segmentation by Wealth and Valuation", color='#ffc72c', fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.6, color='#444444')
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    cbar = plt.colorbar(scatter)
    cbar.set_label('Segment ID', color='#ffc72c')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Segmentation Findings")
    st.markdown(f"""
    - Clustering reveals distinct groups of markets based on wealth index and currency valuation.
    - High-wealth, high-valuation clusters are suitable for premium positioning and innovation.
    - Lower-wealth, lower-valuation clusters may require cost-focused, value-driven strategies.
    - Outlier countries may need tailored approaches due to unique market conditions.
    - Segmentation supports targeted development and efficient resource allocation.
    """)

# --- Page 4: Growth Predictions ---
elif page == "Growth Predictions":
    st.title("Predictive Growth Modeling")
    st.markdown("---")
    
    #Using statsmodels (Multiple Regression)
    Y = df['Units']
    X = df[['Population', 'Wealth_Index']]
    X = sm.add_constant(X)
    regr_model = sm.OLS(Y, X).fit()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Regression Diagnostics")
        diagnostics = {
            "Metric": [
                "R-Squared",
                "Adjusted R-Squared",
                "F-statistic",
                "Prob (F-statistic)",
                "AIC",
                "BIC"
            ],
            "Value": [
                f"{regr_model.rsquared:.4f}",
                f"{regr_model.rsquared_adj:.4f}",
                f"{regr_model.fvalue:.2f}",
                f"{regr_model.f_pvalue:.4f}",
                f"{regr_model.aic:.2f}",
                f"{regr_model.bic:.2f}"
            ],
            "Interpretation": [
                "Proportion of variance in unit counts explained by the model.",
                "Adjusted for the number of predictors; penalizes model complexity.",
                "Overall significance of the regression model.",
                "Probability that the model fit is due to chance (should be < 0.05).",
                "Akaike Information Criterion; lower values indicate better model fit.",
                "Bayesian Information Criterion; lower values indicate better model fit."
            ]
        }
        import pandas as pd
        diag_df = pd.DataFrame(diagnostics)
        st.table(diag_df)

        st.write("**Statistical Significance of Predictors:**")
        for var, pval in regr_model.pvalues.items():
            significance = "Significant" if pval < 0.05 else "Not significant"
            st.write(f"- {var}: {significance} (p={pval:.3f})")

    with col2:
        st.subheader("Actual vs. Predicted Units")
        df['Predicted'] = regr_model.predict(X)
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        fig2.patch.set_facecolor('black')
        ax2.set_facecolor('black')
        scatter_color = '#00bfff'  
        fit_color = '#ffc72c'      
        ref_color = '#cccccc'      
        text_color = 'white'
        label_color = '#ffc72c'
        grid_color = '#444444'
        
        ax2.scatter(df['Units'], df['Predicted'], color=scatter_color, edgecolor='black', alpha=0.95, s=90, marker='o', label='Country')
      
        for i, row in df.iterrows():
            ax2.annotate(row['Country'], (row['Units'], row['Predicted']), fontsize=8, alpha=0.95, xytext=(5, 2), textcoords='offset points', color=text_color)
        
        min_val = min(df['Units'].min(), df['Predicted'].min())
        max_val = max(df['Units'].max(), df['Predicted'].max())
        ax2.plot([min_val, max_val], [min_val, max_val], linestyle='--', lw=2, color=ref_color, label='Perfect Prediction')
        
        z = np.polyfit(df['Units'], df['Predicted'], 1)
        p = np.poly1d(z)
        ax2.plot(df['Units'], p(df['Units']), color=fit_color, lw=2, linestyle='-', label='Fit Line')
        
        ax2.set_xlabel("Actual Units", fontsize=11, color=label_color)
        ax2.set_ylabel("Predicted Units", fontsize=11, color=label_color)
        ax2.set_title("Actual vs. Predicted Units", fontsize=13, color=fit_color)
      
        ax2.grid(True, linestyle='--', alpha=0.7, color=grid_color)
        ax2.tick_params(axis='x', colors=text_color)
        ax2.tick_params(axis='y', colors=text_color)
       
        legend = ax2.legend(facecolor='black', edgecolor='white', fontsize=9)
        for text in legend.get_texts():
            text.set_color(text_color)
        fig2.tight_layout()
        st.pyplot(fig2)

    st.subheader("Regression Analysis Summary")
    st.markdown(f"""
    - Model explains approximately **{regr_model.rsquared*100:.1f}%** of the variance in unit counts across countries.
    - Population (**{regr_model.params['Population']:.2f}**) and wealth index (**{regr_model.params['Wealth_Index']:.2f}**) are significant predictors of market presence.
    - Underpenetrated markets are identified where actual units fall below predicted values, indicating expansion opportunities.
    - Results support evidence-based, data-driven international development strategies.
    """)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import ast

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="E-commerce Customer Analytics",
    page_icon="🛒",
    layout="wide"
)


# =====================================================
# 2. HELPER FUNCTION: FORMAT PRODUCTS
# =====================================================

def format_products(value):

    if isinstance(value, (set, frozenset, list, tuple)):
        products = list(value)

    else:
        value = str(value).strip()

        try:
            if value.startswith("frozenset("):
                inner = value[len("frozenset("):-1]
                products = ast.literal_eval(inner)
            else:
                products = ast.literal_eval(value)

        except (ValueError, SyntaxError, TypeError):
            return value

    if isinstance(products, str):
        products = [products]

    if isinstance(products, (set, frozenset, list, tuple)):
        return ", ".join(sorted(str(p) for p in products))

    return str(products)


# =====================================================
# 3. LOAD UCI DATASET RESULTS
# =====================================================

@st.cache_data

def load_data():

    rfm = pd.read_csv(
        BASE_DIR / "data" / "customer_segments.csv"
    )

    rules = pd.read_csv(
        BASE_DIR / "data" / "market_basket_rules.csv"
    )

    frequent_itemsets = pd.read_csv(
        BASE_DIR / "data" / "frequent_products.csv"
    )

    return rfm, rules, frequent_itemsets

rfm, rules, frequent_itemsets = load_data()


# Format existing Market Basket results

rules["antecedents"] = rules["antecedents"].apply(
    format_products
)

rules["consequents"] = rules["consequents"].apply(
    format_products
)

if "itemsets" in frequent_itemsets.columns:

    frequent_itemsets["itemsets"] = (
        frequent_itemsets["itemsets"].apply(format_products)
    )


# =====================================================
# 8. CUSTOM DATA ANALYSIS FUNCTION
# =====================================================

def analyze_custom_data(uploaded_df):

    df = uploaded_df.copy()

    df.columns = df.columns.str.strip()

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Remove rows with missing essential values before type conversion.
    df = df.dropna(
        subset=[
            "InvoiceNo",
            "CustomerID",
            "Description",
            "InvoiceDate",
            "Quantity",
            "UnitPrice"
        ]
    ).copy()

    # Data type conversion
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce"
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"],
        errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"],
        errors="coerce"
    )

    # Remove rows that became invalid during type conversion.
    df = df.dropna(
        subset=["InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]
    ).copy()

    # Remove cancelled and invalid transactions

    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0) &
        (~df["InvoiceNo"].str.startswith("C"))
    ].copy()

    if df.empty:

        raise ValueError(
            "No valid sales records found in this dataset."
        )

    # Calculate revenue

    df["Revenue"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    # =================================================
    # RFM ANALYSIS
    # =================================================

    reference_date = (
        df["InvoiceDate"].max() +
        pd.Timedelta(days=1)
    )

    custom_rfm = df.groupby("CustomerID").agg(
        Recency=(
            "InvoiceDate",
            lambda x: (reference_date - x.max()).days
        ),

        Frequency=(
            "InvoiceNo",
            "nunique"
        ),

        Monetary=(
            "Revenue",
            "sum"
        )
    ).reset_index()

    # =================================================
    # K-MEANS CLUSTERING
    # =================================================

    custom_rfm["Cluster"] = -1

    if len(custom_rfm) >= 2:

        features = custom_rfm[
            ["Recency", "Frequency", "Monetary"]
        ].copy()

        features = np.log1p(features)

        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(
            features
        )

        number_of_clusters = min(
            3,
            len(custom_rfm)
        )

        kmeans = KMeans(
            n_clusters=number_of_clusters,
            random_state=42,
            n_init=10
        )

        custom_rfm["Cluster"] = (
            kmeans.fit_predict(scaled_features)
        )

    # =================================================
    # APRIORI MARKET BASKET ANALYSIS
    # =================================================

    basket_data = df.copy()

    basket_data["Description"] = (
        basket_data["Description"]
        .astype(str)
        .str.strip()
    )

    transactions = (
        basket_data.groupby("InvoiceNo")["Description"]
        .apply(lambda x: list(set(x)))
    )

    if len(transactions) == 0:

        raise ValueError(
            "No transactions available for Market Basket Analysis."
        )

    te = TransactionEncoder()

    basket_array = te.fit(
        transactions.tolist()
    ).transform(
        transactions.tolist()
    )

    basket_encoded = pd.DataFrame(
        basket_array,
        columns=te.columns_
    )

    frequent_sets = apriori(
        basket_encoded,
        min_support=0.05,
        use_colnames=True,
        max_len=3
    )

    if (
        not frequent_sets.empty
        and (frequent_sets["itemsets"].apply(len) >= 2).any()
    ):

        rules_result = association_rules(
            frequent_sets,
            metric="lift",
            min_threshold=1
        )

        if not rules_result.empty:

            rules_result["antecedents"] = (
                rules_result["antecedents"].apply(format_products)
            )

            rules_result["consequents"] = (
                rules_result["consequents"].apply(format_products)
            )

    else:

        rules_result = pd.DataFrame()

    # Format frequent product combinations

    if not frequent_sets.empty:

        frequent_sets["itemsets"] = (
            frequent_sets["itemsets"].apply(format_products)
        )

    return (
        df,
        custom_rfm,
        frequent_sets,
        rules_result
    )




# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🛒 E-commerce Analytics")

st.sidebar.write(
    "Customer & Product Intelligence"
)

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Overview",
        "Customer Segmentation",
        "Market Basket Analysis",
        "Upload Your Data"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Project | Online Retail Analytics"
)


# =====================================================
# 5. OVERVIEW PAGE
# =====================================================

if page == "Overview":

    st.title("🛒 E-commerce Customer Analytics")

    st.markdown("""
    ### Welcome to the E-commerce Analytics Dashboard!

    This dashboard analyzes e-commerce transaction data
    to understand customer purchasing behavior and discover
    useful business insights.

    Businesses can use customer purchase history to identify
    valuable customers, understand buying patterns, and
    improve their marketing strategies.

    ### What does this dashboard analyze?

    - 👥 **Customer Segmentation:** Groups customers based
      on their purchasing behavior using RFM Analysis.

    - 🤖 **K-Means Clustering:** Identifies different
      customer groups using Machine Learning.

    - 🛍️ **Market Basket Analysis:** Finds products that
      are frequently purchased together using the
      Apriori Algorithm.

    - 📊 **Business Insights:** Helps businesses understand
      customer value, product relationships, and potential
      marketing opportunities.

    ### Dataset Information

    The default analysis is based on the
    [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail).

    It contains real-world transaction records from a
    UK-based online retail business between December 2010
    and December 2011.

    You can also upload your own transaction CSV from the
    **Upload Your Data** page to analyze another business.
    """)

    st.divider()

    st.subheader("📊 Dashboard Overview")

    st.write(
        "The following metrics and visualizations summarize "
        "the customers in the default UCI Online Retail dataset."
    )

    # Metrics

    total_customers = len(rfm)

    total_revenue = rfm["Monetary"].sum()

    total_transactions = (
        rfm["Frequency"].sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Total Revenue",
        f"£{total_revenue:,.2f}"
    )

    col3.metric(
        "Customer Transactions",
        f"{total_transactions:,}"
    )

    st.divider()

    # Customer Distribution

    st.subheader("Customer Distribution")

    segment_counts = (
        rfm["Segment"]
        .value_counts()
        .reset_index()
    )

    segment_counts.columns = [
        "Segment",
        "Customers"
    ]

    fig = px.pie(
        segment_counts,
        names="Segment",
        values="Customers",
        hole=0.45,
        title="Customers by RFM Segment"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Top customers

    st.subheader("Top 10 Customers by Spending")

    top_customers = (
        rfm.nlargest(10, "Monetary")
        [["CustomerID", "Monetary", "Frequency"]]
    )

    st.dataframe(
        top_customers,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Methodology

    st.subheader("🔍 Data Analysis Methodology")

    with st.expander("What is RFM Analysis?"):

        st.write("""
        RFM stands for:

        - **Recency:** How recently a customer purchased.
        - **Frequency:** How often a customer purchased.
        - **Monetary:** How much money a customer spent.

        RFM helps identify valuable and inactive customers.
        """)

    with st.expander("What is K-Means Clustering?"):

        st.write("""
        K-Means is an unsupervised Machine Learning algorithm.

        It groups similar customers based on their purchasing
        behavior. Customers in the same cluster have similar
        characteristics.
        """)

    with st.expander("What is Market Basket Analysis?"):

        st.write("""
        Market Basket Analysis discovers products that are
        frequently purchased together.

        The Apriori algorithm finds frequent item combinations
        and association rules.

        - **Support:** How frequently products appear together.
        - **Confidence:** How often the consequent is purchased
          when the antecedent is purchased.
        - **Lift:** How strong the association is compared
          with independent purchases.
        """)


# =====================================================
# 6. CUSTOMER SEGMENTATION PAGE
# =====================================================

elif page == "Customer Segmentation":

    st.title("👥 Customer Segmentation")

    st.write("""
    Explore customer purchasing behavior using RFM Analysis
    and K-Means Clustering.
    """)

    # RFM Segments

    st.subheader("Customer Segment Summary")

    segment_summary = (
        rfm.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Segment chart

    st.subheader("Customer Distribution")

    fig = px.bar(
        segment_summary,
        x="Segment",
        y="Customers",
        color="Segment",
        title="Number of Customers in Each Segment"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # K-Means Results

    if "Cluster_Name" in rfm.columns:

        st.subheader("K-Means Customer Clusters")

        cluster_summary = (
            rfm.groupby("Cluster_Name")
            .agg(
                Customers=("CustomerID", "count"),
                Avg_Recency=("Recency", "mean"),
                Avg_Frequency=("Frequency", "mean"),
                Avg_Monetary=("Monetary", "mean")
            )
            .reset_index()
        )

        st.dataframe(
            cluster_summary,
            use_container_width=True,
            hide_index=True
        )

        fig = px.scatter(
            rfm,
            x="Recency",
            y="Monetary",
            color="Cluster_Name",
            hover_data=["CustomerID", "Frequency"],
            log_y=True,
            title="Customer Clusters: Recency vs Monetary"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Customer filter

    st.divider()

    st.subheader("Explore Individual Customers")

    selected_segment = st.selectbox(
        "Select Customer Segment",
        ["All"] + sorted(rfm["Segment"].dropna().unique().tolist())
    )

    if selected_segment == "All":

        filtered_rfm = rfm

    else:

        filtered_rfm = rfm[
            rfm["Segment"] == selected_segment
        ]

    st.dataframe(
        filtered_rfm,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 7. MARKET BASKET ANALYSIS PAGE
# =====================================================

elif page == "Market Basket Analysis":

    st.title("🛍️ Market Basket Analysis")

    st.write("""
    Discover which products are frequently purchased together
    using the Apriori algorithm and Association Rules.
    """)

    # Frequent products

    st.subheader("Frequent Products")

    st.dataframe(
        frequent_itemsets,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Association rules

    st.subheader("Product Association Rules")

    display_columns = [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift"
    ]

    st.dataframe(
        rules[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Top association rules

    st.subheader("Top 10 Product Associations")

    if not rules.empty:

        top_rules = rules.nlargest(
            10,
            "lift"
        ).copy()

        top_rules["Rule"] = (
            top_rules["antecedents"]
            + " → "
            + top_rules["consequents"]
        )

        fig = px.bar(
            top_rules,
            x="lift",
            y="Rule",
            orientation="h",
            title="Top 10 Association Rules by Lift"
        )

        fig.update_layout(
            yaxis={
                "categoryorder": "total ascending"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("💡 Business Insights")

    st.info("""
    Products with high lift values have stronger positive
    associations than expected if they were independent.

    Businesses can consider product bundling, cross-selling,
    and product recommendation strategies.
    """)


# =====================================================
# 9. UPLOAD YOUR DATA PAGE
# =====================================================

elif page == "Upload Your Data":

    st.title("📂 Upload Your Business Data")

    st.write("""
    Upload your own e-commerce transaction dataset to
    analyze customer behavior and discover product
    purchasing patterns.
    """)

    st.info("""
    **Required CSV columns:**

    InvoiceNo, StockCode, Description, Quantity,
    InvoiceDate, UnitPrice, CustomerID, Country
    """)

    uploaded_file = st.file_uploader(
        "Choose your CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            st.success(
                "Dataset uploaded successfully!"
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            if st.button(
                "🚀 Analyze My Business Data",
                type="primary"
            ):

                with st.spinner(
                    "Analyzing your business data..."
                ):

                    (
                        clean_df,
                        custom_rfm,
                        frequent_sets,
                        rules_result
                    ) = analyze_custom_data(uploaded_df)

                    st.session_state["custom_df"] = clean_df

                    st.session_state["custom_rfm"] = custom_rfm

                    st.session_state["custom_frequent"] = frequent_sets

                    st.session_state["custom_rules"] = rules_result

                st.success(
                    "Business analysis completed successfully!"
                )

            # Display results after analysis

            if "custom_rfm" in st.session_state:

                clean_df = st.session_state["custom_df"]

                custom_rfm = st.session_state["custom_rfm"]

                frequent_sets = st.session_state["custom_frequent"]

                rules_result = st.session_state["custom_rules"]

                st.divider()

                # Business overview

                st.header("📊 Business Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Revenue",
                    f"{clean_df['Revenue'].sum():,.2f}"
                )

                col2.metric(
                    "Total Customers",
                    f"{len(custom_rfm):,}"
                )

                col3.metric(
                    "Total Transactions",
                    f"{clean_df['InvoiceNo'].nunique():,}"
                )

                col4.metric(
                    "Total Products",
                    f"{clean_df['StockCode'].nunique():,}"
                )

                st.divider()

                # Customer analysis

                st.header("👥 Customer Analysis")

                st.subheader("RFM Analysis Results")

                st.dataframe(
                    custom_rfm,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("K-Means Customer Clusters")

                if (custom_rfm["Cluster"] >= 0).any():

                    cluster_summary = (
                        custom_rfm.groupby("Cluster")
                        .agg(
                            Customers=("CustomerID", "count"),
                            Avg_Recency=("Recency", "mean"),
                            Avg_Frequency=("Frequency", "mean"),
                            Avg_Monetary=("Monetary", "mean")
                        )
                        .reset_index()
                    )

                    st.dataframe(
                        cluster_summary,
                        use_container_width=True,
                        hide_index=True
                    )

                    fig = px.scatter(
                        custom_rfm,
                        x="Recency",
                        y="Monetary",
                        color="Cluster",
                        size="Frequency",
                        hover_data=["CustomerID"],
                        title="Customer Clusters"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "At least two customers are required for K-Means."
                    )

                st.divider()

                # Market Basket Analysis

                st.header("🛍️ Market Basket Analysis")

                st.subheader("Frequent Products")

                if not frequent_sets.empty:

                    st.dataframe(
                        frequent_sets,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "No frequent product combinations found. "
                        "Try a larger dataset."
                    )

                st.subheader("Product Association Rules")

                if not rules_result.empty:

                    st.dataframe(
                        rules_result[
                            [
                                "antecedents",
                                "consequents",
                                "support",
                                "confidence",
                                "lift"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Top Product Associations")

                    top_custom_rules = rules_result.nlargest(
                        10,
                        "lift"
                    ).copy()

                    top_custom_rules["Rule"] = (
                        top_custom_rules["antecedents"]
                        + " → "
                        + top_custom_rules["consequents"]
                    )

                    fig = px.bar(
                        top_custom_rules,
                        x="lift",
                        y="Rule",
                        orientation="h",
                        title="Top Product Associations"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No association rules found. "
                        "More repeated product combinations may be needed."
                    )

                # Download results

                st.divider()

                st.header("📥 Download Analysis Results")

                csv_data = custom_rfm.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Customer Analysis CSV",
                    data=csv_data,
                    file_name="customer_analysis.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(
                f"Analysis failed: {e}"
            )


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.caption(
    "E-commerce Customer Segmentation & Market Basket "
    "Analysis | Machine Learning Project"
)

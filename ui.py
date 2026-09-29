import streamlit as st


# ============================================================
# GLASSMORPHISM UI
# ============================================================

def apply_custom_css():

    st.markdown(
        """
        <style>

        /* ====================================================
           GLOBAL BACKGROUND
           ==================================================== */

        .stApp {

            background:
                radial-gradient(
                    circle at 10% 0%,
                    rgba(76, 201, 240, 0.45),
                    transparent 28%
                ),

                radial-gradient(
                    circle at 90% 15%,
                    rgba(144, 224, 239, 0.30),
                    transparent 30%
                ),

                linear-gradient(
                    135deg,
                    #dff7ff 0%,
                    #eefbff 40%,
                    #ffffff 100%
                );

            background-attachment: fixed;
        }


        /* ====================================================
           MAIN CONTAINER
           ==================================================== */

        .block-container {

            max-width: 1450px;

            padding-top: 2rem;
            padding-bottom: 3rem;
        }


        /* ====================================================
           BLUE TOP WAVE / GLOW
           ==================================================== */

        .main .block-container::before {

            content: "";

            position: fixed;

            top: -100px;
            left: -10%;
            width: 120%;
            height: 220px;

            background:
                radial-gradient(
                    ellipse at center,
                    rgba(24, 185, 231, 0.65),
                    rgba(24, 185, 231, 0.20) 45%,
                    transparent 70%
                );

            border-radius: 0 0 50% 50%;

            filter: blur(8px);

            z-index: -1;

            pointer-events: none;
        }


        /* ====================================================
           HEADINGS
           ==================================================== */

        h1 {

            color: #123b52 !important;

            font-size: 2.4rem !important;

            font-weight: 800 !important;

            letter-spacing: -0.5px;
        }

        h2 {

            color: #164b65 !important;

            font-weight: 750 !important;
        }

        h3 {

            color: #17617e !important;

            font-weight: 700 !important;
        }


        /* ====================================================
           SIDEBAR GLASS
           ==================================================== */

        [data-testid="stSidebar"] {

            background:
                linear-gradient(
                    180deg,
                    rgba(225, 248, 255, 0.82),
                    rgba(255, 255, 255, 0.72)
                ) !important;

            backdrop-filter: blur(20px);

            -webkit-backdrop-filter: blur(20px);

            border-right: 1px solid
                rgba(255, 255, 255, 0.75);

            box-shadow:
                8px 0 30px
                rgba(31, 135, 170, 0.10);
        }


        [data-testid="stSidebar"] h2 {

            color: #075a7a !important;

            font-size: 1.45rem !important;
        }


        [data-testid="stSidebar"] .stRadio label {

            color: #28566b !important;

            font-weight: 600;
        }


        /* ====================================================
           GLASS METRIC CARDS
           ==================================================== */



        [data-testid="stMetric"]:hover {

            transform: translateY(-4px);

            box-shadow:

                0 14px 35px
                rgba(31, 120, 150, 0.18),

                inset 0 1px 0
                rgba(255,255,255,1);
        }


        [data-testid="stMetricLabel"] {

            color: #607d8b !important;

            font-weight: 600;
        }


        [data-testid="stMetricValue"] {

            color: #087ba8 !important;

            font-weight: 800 !important;
        }


        /* ====================================================
           GLASS BUTTONS
           ==================================================== */

        .stButton > button,
        .stDownloadButton > button {

            background:
                rgba(255,255,255,0.62) !important;

            color: #075a7a !important;

            backdrop-filter: blur(14px);

            -webkit-backdrop-filter: blur(14px);

            border:

                1px solid
                rgba(125, 215, 242, 0.55) !important;

            border-radius: 14px !important;

            min-height: 44px;

            font-weight: 700;

            box-shadow:

                0 6px 20px
                rgba(30, 140, 175, 0.10),

                inset 0 1px 0
                rgba(255,255,255,0.9);

            transition:
                all 0.25s ease;
        }


        .stButton > button:hover,
        .stDownloadButton > button:hover {

            background:
                rgba(220,247,255,0.85) !important;

            border-color:
                rgba(54,190,230,0.75) !important;

            transform:
                translateY(-2px);

            box-shadow:

                0 10px 28px
                rgba(30, 140, 175, 0.16);
        }


        /* ====================================================
           FILE UPLOADER GLASS
           ==================================================== */

        [data-testid="stFileUploader"] {

            background:
                rgba(255,255,255,0.55);

            backdrop-filter: blur(18px);

            -webkit-backdrop-filter: blur(18px);

            border:

                1.5px dashed
                rgba(75,190,225,0.60);

            border-radius: 20px;

            padding: 16px;

            box-shadow:

                0 8px 28px
                rgba(40,130,165,0.10),

                inset 0 1px 0
                rgba(255,255,255,0.85);

            transition:
                all 0.25s ease;
        }


        [data-testid="stFileUploader"]:hover {

            background:
                rgba(255,255,255,0.75);

            border-color:
                rgba(30,175,220,0.85);

            transform:
                translateY(-2px);
        }


        /* ====================================================
           DATAFRAME GLASS CONTAINER
           ==================================================== */

        [data-testid="stDataFrame"] {

            border-radius: 18px;

            overflow: hidden;

            border:

                1px solid
                rgba(180,225,240,0.75);

            box-shadow:

                0 8px 28px
                rgba(40,120,150,0.10);
        }


        /* ====================================================
           SELECT BOX
           ==================================================== */

        [data-baseweb="select"] > div {

            background:
                rgba(255,255,255,0.70) !important;

            backdrop-filter: blur(12px);

            -webkit-backdrop-filter: blur(12px);

            border:

                1px solid
                rgba(160,220,235,0.75) !important;

            border-radius: 12px !important;
        }


        /* ====================================================
           TEXT INPUTS
           ==================================================== */

        input,
        textarea {

            background:
                rgba(255,255,255,0.65) !important;

            backdrop-filter: blur(12px);

            -webkit-backdrop-filter: blur(12px);

            border:

                1px solid
                rgba(160,220,235,0.70) !important;

            border-radius: 12px !important;
        }


        /* ====================================================
           GLASS EXPANDERS
           ==================================================== */

        [data-testid="stExpander"] {

            background:
                rgba(255,255,255,0.58);

            backdrop-filter: blur(18px);

            -webkit-backdrop-filter: blur(18px);

            border:

                1px solid
                rgba(255,255,255,0.80);

            border-radius: 18px;

            box-shadow:

                0 8px 30px
                rgba(40,130,160,0.08);
        }


        /* ====================================================
           ALERTS
           ==================================================== */

        [data-testid="stAlert"] {

            border-radius: 15px;

            backdrop-filter: blur(12px);

            -webkit-backdrop-filter: blur(12px);

            border:

                1px solid
                rgba(255,255,255,0.70);
        }


        /* ====================================================
           MAP GLASS FRAME
           ==================================================== */

        [data-testid="stMap"] {

            border-radius: 20px;

            overflow: hidden;

            border:

                1px solid
                rgba(170,220,235,0.80);

            box-shadow:

                0 10px 35px
                rgba(30,120,155,0.14);
        }


        /* ====================================================
           TABS
           ==================================================== */

        button[data-baseweb="tab"] {

            color: #416b7d !important;

            font-weight: 650 !important;
        }


        button[data-baseweb="tab"][aria-selected="true"] {

            color: #087ba8 !important;
        }


        /* ====================================================
           DIVIDERS
           ==================================================== */

        hr {

            border-color:
                rgba(120,200,225,0.35);
        }


        /* ====================================================
           CAPTIONS
           ==================================================== */

        .stCaption {

            color: #627d98 !important;
        }


        /* ====================================================
           SCROLLBAR
           ==================================================== */

        ::-webkit-scrollbar {

            width: 8px;
        }

        ::-webkit-scrollbar-track {

            background: rgba(255,255,255,0.4);
        }

        ::-webkit-scrollbar-thumb {

            background: rgba(80,185,220,0.45);

            border-radius: 10px;
        }


        /* ====================================================
           FOOTER
           ==================================================== */

        footer {

            visibility: hidden;
        }

/* ============================================================
   PREMIUM GLASS METRIC CARDS
   ============================================================ */

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.82),
        rgba(220,247,255,0.52)
    );

    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);

    border: 1px solid rgba(255,255,255,0.9);

    border-radius: 20px;

    padding: 18px 20px;

    box-shadow:
        0 15px 35px rgba(20,120,160,0.14),
        inset 0 1px 0 rgba(255,255,255,0.95);

    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);

    box-shadow:
        0 20px 45px rgba(20,120,160,0.20),
        inset 0 1px 0 rgba(255,255,255,1);
}

[data-testid="stMetricLabel"] {
    color: #52758a !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #075a7a !important;
    font-weight: 800;
}

/* ============================================================
   PREMIUM GLASS SECTION CARDS
   ============================================================ */

.glass-section {
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.78),
        rgba(220,247,255,0.45)
    );

    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);

    border: 1px solid rgba(255,255,255,0.85);

    border-radius: 24px;

    padding: 24px;

    margin: 18px 0;

    box-shadow:
        0 18px 45px rgba(20,120,160,0.14),
        inset 0 1px 0 rgba(255,255,255,0.95);

    transition: all 0.25s ease;
}

.glass-section:hover {
    transform: translateY(-2px);

    box-shadow:
        0 22px 50px rgba(20,120,160,0.19),
        inset 0 1px 0 rgba(255,255,255,1);
}

.glass-section h2,
.glass-section h3 {
    color: #075a7a;
    font-weight: 750;
}

.glass-section p {
    color: #627d98;
}

/* ============================================================
   PREMIUM GLASS BUTTONS
   ============================================================ */

.stButton > button {
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.85),
        rgba(210,245,255,0.65)
    ) !important;

    color: #075a7a !important;

    border: 1px solid rgba(255,255,255,0.9) !important;

    border-radius: 14px !important;

    padding: 10px 20px !important;

    font-weight: 700 !important;

    box-shadow:
        0 8px 22px rgba(20,120,160,0.14),
        inset 0 1px 0 rgba(255,255,255,0.95);

    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);

    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);

    box-shadow:
        0 13px 30px rgba(20,120,160,0.22),
        inset 0 1px 0 rgba(255,255,255,1);
}


/* ============================================================
   SIDEBAR GLASS EFFECT
   ============================================================ */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        rgba(235,250,255,0.90),
        rgba(255,255,255,0.82)
    ) !important;

    backdrop-filter: blur(25px);
    -webkit-backdrop-filter: blur(25px);

    border-right: 1px solid rgba(255,255,255,0.85);

    box-shadow:
        8px 0 30px rgba(20,120,160,0.08);
}


/* Sidebar text */

[data-testid="stSidebar"] * {
    color: #075a7a;
}

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():

    with st.sidebar:

        st.markdown(
            "## 🗺️ Land Intelligence"
        )

        st.caption(
            "Urban Land Record Platform"
        )

        st.markdown("---")

        st.markdown(
            "### Navigation"
        )

        st.radio(
            "Go to",
            [
                "🏠 Dashboard",
                "📂 Data Integration",
                "🔗 Parcel Matching",
                "🗺️ Geospatial Intelligence",
                "⚠️ Conflicts & Anomalies",
                "🤖 Local AI",
                "📊 Analytics",
                "📤 Reports"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")

        st.caption(
            "ML + Geospatial Intelligence"
        )

        st.caption(
            "Local Processing • No External API"
        )
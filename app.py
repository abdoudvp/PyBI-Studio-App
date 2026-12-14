"""PyBI Studio. Start with: python -m streamlit run app.py"""

from pathlib import Path

import streamlit as st

from pybi.ui import components
from pybi.ui.pages import ask_data, cleaning, dashboard, data_import, explorer, ml_studio, report_builder, visualization

ASSETS = Path(__file__).parent / "assets"

st.set_page_config(page_title="PyBI Studio", page_icon=":material/insights:", layout="wide")
components.apply_style()
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))

PAGES = {
    "Prepare": [
        st.Page(data_import.render, title="Data Import", icon=":material/upload_file:", url_path="import", default=True),
        st.Page(explorer.render, title="Data Explorer", icon=":material/search_insights:", url_path="explorer"),
        st.Page(cleaning.render, title="Data Cleaning", icon=":material/cleaning_services:", url_path="cleaning"),
    ],
    "Analyse": [
        st.Page(visualization.render, title="Visualization", icon=":material/bar_chart:", url_path="visualization"),
        st.Page(dashboard.render, title="Dashboard & KPIs", icon=":material/space_dashboard:", url_path="dashboard"),
        st.Page(report_builder.render, title="Report Builder", icon=":material/description:", url_path="report"),
    ],
    "Predict and ask": [
        st.Page(ml_studio.render, title="Machine Learning Studio", icon=":material/model_training:", url_path="ml"),
        st.Page(ask_data.render, title="Ask Data", icon=":material/forum:", url_path="ask"),
    ],
}

st.navigation(PAGES).run()

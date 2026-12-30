Urban Land Record Harmonization

An AI-powered geospatial application for integrating, matching, and analyzing land records from multiple data sources.

Overview

Urban Land Record Harmonization helps identify corresponding land parcels across different land-record datasets using machine learning, text similarity, and geospatial analysis.

The application supports parcel matching, conflict detection, anomaly scoring, analytics, and evidence-based AI explanations.

Key Features

- Data Integration: Upload and validate land records from multiple sources.
- Parcel Matching: Identify potential matches using owner and area similarity.
- Machine Learning: Random Forest-based parcel match prediction.
- Geospatial Intelligence: Geographic distance calculations and polygon overlap analysis when valid spatial data is available.
- Conflict Detection: Identify potential owner, area, parcel, and geographic inconsistencies.
- Anomaly Detection: Calculate anomaly scores for matched parcels.
- Local AI: Generate evidence-grounded explanations using Ollama.
- Analytics: Explore matching results and model evaluation metrics.
- Reports: Export parcel matching and conflict reports to Excel.

Technology Stack

Component| Technology
Programming Language| Python
UI| Streamlit
Data Processing| Pandas, NumPy
Machine Learning| Scikit-learn, Random Forest
Geospatial Processing| GeoPandas, Shapely, PyProj
Optimization| SciPy
Excel Export| OpenPyXL
Local GenAI| Ollama
HTTP Requests| Requests

Project Structure

urban_land_harmonization/
│
├── app.py
├── ui.py
├── local_genai.py
├── requirements.txt
├── README.md
└── data/

Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL
cd urban_land_harmonization

Create a virtual environment:

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

Install dependencies:

python -m pip install -r requirements.txt

Run the Application

python -m streamlit run app.py

The application will open in your browser.

Input Data

The application supports land-record uploads in CSV, XLSX, GeoJSON, and ZIP formats.

Optional coordinate files can be uploaded separately in CSV or XLSX format to enable geographic analysis.

Coordinate-based results depend on valid latitude and longitude data and compatible spatial reference systems.

Machine Learning Evaluation

The matching model is evaluated using cross-validation and metrics including:

- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

Evaluation limitation: The current training dataset contains 26 synthetic/labeled examples. Its evaluation metrics are exploratory and should not be interpreted as proof of real-world matching accuracy.

Local AI Configuration

The Local AI module uses Ollama.

Configured model:

llama3.2:3b

The local Ollama server runs at:

http://localhost:11434

Local AI explanations require Ollama to be installed and running.

A cloud deployment cannot directly access Ollama running on a developer's computer. Cloud-hosted AI functionality requires a separately configured accessible inference service or an appropriate fallback.

Important Limitations

- Matching predictions depend on the quality and representativeness of training data.
- Owner-name similarity does not establish legal identity.
- Missing coordinates limit geographic analysis.
- Missing polygon geometry prevents boundary-overlap calculations.
- Potential matches and detected conflicts require appropriate human verification.
- The application is an analytical support tool, not a legal land-ownership verification system.

Future Improvements

- Expand and validate the training dataset.
- Improve matching reliability with real-world labeled records.
- Add comprehensive automated testing.
- Improve cloud deployment compatibility.
- Strengthen monitoring and model evaluation.

Disclaimer

This project is intended for research, demonstration, and decision-support purposes. Its predictions should not be treated as official legal determinations of land ownership.
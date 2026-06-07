from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        # Arial bold 15
        self.set_font('helvetica', 'B', 16)
        # Title
        self.cell(0, 10, 'Project Portfolio Summary', ln=True, align='C')
        self.set_font('helvetica', 'I', 12)
        self.cell(0, 10, 'End-to-End Customer Churn Prediction CRM', ln=True, align='C')
        # Line break
        self.ln(10)

# Create PDF object
pdf = PDF()
pdf.add_page()

sections = {
    "CONTEXT": "Demonstrated full-stack data science capabilities by solving a high-impact business problem: predicting customer churn for a telecom company to improve retention strategies and prevent revenue loss.",
    
    "ACTION": "Architected a complete Machine Learning pipeline using Python, Pandas, and Scikit-Learn. Extracted and cleaned over 7,000 customer records, resolving messy data types. Applied One-Hot Encoding and SMOTE to resolve class imbalance. Trained an advanced XGBoost classification algorithm. Integrated SHAP (game theory) values for model interpretability and deployed the final model into an interactive Streamlit CRM dashboard.",
    
    "RESULT": "Successfully built and deployed a predictive model with an 83.57% accuracy rate. Proved mathematically that 'Tenure' and 'Month-to-Month Contracts' were the primary drivers of churn, enabling the simulated business to proactively target at-risk customers with customized 1-year contract upgrade incentives.",
    
    "LEARN": "Mastered the end-to-end data lifecycle from raw data acquisition to web app deployment. Gained practical experience in handling data leakage (StandardScaler alignment), managing imbalanced datasets, and translating 'black box' Artificial Intelligence decisions into actionable, executive-level business insights."
}

for title, text in sections.items():
    # Section Title
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_text_color(0, 51, 102) # Dark blue
    pdf.cell(0, 10, title, ln=True)
    
    # Section Text
    pdf.set_font('helvetica', '', 11)
    pdf.set_text_color(0, 0, 0) # Black
    pdf.multi_cell(0, 6, text)
    
    # Line break
    pdf.ln(5)

# Save the PDF
file_name = "Churn_Project_CARL_Summary.pdf"
pdf.output(file_name)
print(f"Successfully generated {file_name}")

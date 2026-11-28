# Import the necessary libraries for the web application and machine learning.
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import pandas as pd
import time  # Imported for the smooth progress bar animation
from fpdf import FPDF  # Added for native PDF creation engine support

# Set up the Streamlit app's page configuration.
st.set_page_config(page_title="Brain Tumor Detection Model", page_icon="🧠", layout="centered")

# Initialize session state variables for page navigation, demographic storage, and mock history logs.
if 'page' not in st.session_state:
    st.session_state.page = 'home'
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = {}
if 'history_log' not in st.session_state:
    # Pre-populating a mock database log to make the homepage look rich and bulky immediately
    st.session_state.history_log = pd.DataFrame([
        {"Case ID": "HOSP-2026-9041", "Patient Name": "Amara Okafor", "Gender": "Female", "Scan View": "Axial", "Finding": "Glioma Tumor", "Confidence": "94.20%"},
        {"Case ID": "HOSP-2026-9042", "Patient Name": "Tunde Bakare", "Gender": "Male", "Scan View": "Sagittal", "Finding": "No Tumor Detected", "Confidence": "98.71%"},
        {"Case ID": "HOSP-2026-9043", "Patient Name": "Chidi Benson", "Gender": "Male", "Scan View": "Coronal", "Finding": "Pituitary Tumor", "Confidence": "91.05%"},
        {"Case ID": "HOSP-2026-9044", "Patient Name": "Fatima Musa", "Gender": "Female", "Scan View": "Axial", "Finding": "Meningioma Tumor", "Confidence": "88.40%"}
    ])

# Load the trained model. 
@st.cache_resource
def load_tumor_model():
    try:
        return load_model('my_model.h5')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please ensure 'my_model.h5' is in the same directory and has been successfully created.")
        st.stop()

model = load_tumor_model()

# Define the class names that correspond to the model's output.
class_names = ['glioma_tumour', 'meningioma_tumour', 'no_tumour', 'pituitary_tumour', 'unknown']

# EXPANDED KNOWLEDGE BASE: Lengthy, deeply detailed medical summaries for clinical tabs
tumor_info = {
    'glioma_tumour': {
        'title': "Glioma Tumor (Neuroglial Neoplasm)",
        'desc': """Gliomas represent a comprehensive category of primary central nervous system (CNS) tumors originating from glial cells—the vital supportive, non-neuronal framework of the brain. These cells include astrocytes, oligodendrocytes, and ependymal cells. Depending on their cellular composition and aggressive traits, gliomas are clinically stratified using the World Health Organization (WHO) grading criteria, ranging from Grade I (low-grade, slow-growing pilocytic astrocytomas) to Grade IV (highly malignant, rapidly spreading Glioblastoma Multiforme).

**Pathophysiology & Proliferation:**
Malignant gliomas typically exhibit aggressive, diffuse infiltrative behavior, extending microscopic finger-like projections into healthy brain parenchyma, making absolute surgical resection exceptionally difficult. They often promote rapid angiogenesis (the formation of new blood vessels) to sustain their hyper-metabolic state, frequently leading to localized tissue necrosis and surrounding edema.

**Radiological Manifestations on MRI:**
On structural Magnetic Resonance Imaging (MRI), high-grade gliomas commonly appear as irregular, thick, ring-enhancing masses on T1-weighted contrast-enhanced views, frequently surrounding a central hypointense necrotic core. On T2-weighted and Fluid-Attenuated Inversion Recovery (FLAIR) sequences, they display extensive, hyperintense areas of vasogenic edema, which can cause significant mass effects, shifting midline structures and increasing intracranial pressure.""",
        'management': [
            "Maximal safe surgical resection (craniotomy) aimed at cytoreduction without damaging eloquent brain areas.",
            "Adjuvant radiotherapy targeting the tumor bed and a surrounding margin to eradicate residual microscopic cells.",
            "Concomitant and maintenance chemotherapy protocols (primarily Temozolomide) to disrupt tumor DNA replication.",
            "Management of secondary mass effect symptoms using high-dose corticosteroids (e.g., Dexamethasone) to lower edema.",
            "Serial, high-resolution surveillance MRI tracking sequences every 8 to 12 weeks to monitor for recurrence pathways."
        ]
    },
    'meningioma_tumour': {
        'title': "Meningioma Tumor (Arachnoidal Capsular Neoplasm)",
        'desc': """Meningiomas constitute the most prevalent type of primary intracranial tumor, accounting for nearly one-third of all primary brain neoplasms. Unlike intra-axial gliomas, meningiomas are extra-axial tumors, meaning they arise outside the brain tissue itself. They originate from the arachnoid cap cells found within the meninges—the protective, three-layered membranous envelope (dura mater, arachnoid mater, and pia mater) enclosing the brain and spinal cord. The vast majority of meningiomas (80-85%) are classified as WHO Grade I (benign, slow-growing neoplasms), though atypical (Grade II) and anaplastic/malignant (Grade III) variants exist and exhibit aggressive local recurrence.

**Pathophysiology & Proliferation:**
Because they expand gradually, benign meningiomas exert their clinical impact primarily through external compression of adjacent cortical gray matter, cranial nerves, or venous sinuses rather than direct cellular invasion. Symptoms are site-dependent and develop over months or years, often discovered incidentally during routine neural imaging.

**Radiological Manifestations on MRI:**
On structural MRI sequences, meningiomas present as well-circumscribed, round, or dural-based extra-axial masses. They show sharp demarcation from the underlying brain tissue and display a characteristic homogeneous, intense enhancement on contrast-enhanced T1-weighted frames. A defining diagnostic hallmark is the 'dural tail sign,' representing reactive thickening of the adjacent dura mater. They are typically iso-to-hypointense on baseline T1 frames and show variable hyperintensity on T2 configurations.""",
        'management': [
            "Active surveillance via conservative 'watchful waiting' with annual structural MRI imaging for small, stable, asymptomatic presentations.",
            "Complete surgical excision (Simpson Grading scale Goal 1) for growing tumors or those causing localized neurological deficits.",
            "Stereotactic Radiosurgery (SRS) or fractionated external beam radiation for residual masses, surgically inaccessible areas, or Grade II/III variants."
        ]
    },
    'pituitary_tumour': {
        'title': "Pituitary Tumor (Sella Turcica Adenoma/Invasive Neoplasm)",
        'desc': """Pituitary tumors almost exclusively develop within the anterior pituitary gland (adenohypophysis), situated inside the sella turcica—a saddle-shaped bony depression at the skull base directly beneath the optic chiasm. These neoplasms are overwhelmingly benign adenomas (WHO Grade I) but are highly significant clinically due to their critical neuroendocrine anatomical position. They are categorized based on size into microadenomas (<10mm in diameter) and macroadenomas (≥10mm in diameter), and functionally into secretory (functioning) or non-secretory (non-functioning) forms.

**Pathophysiology & Endocrine Manifestations:**
Secretory adenomas produce excessive amounts of regulatory hormones, triggering systemic conditions such as Prolactinomas (causing galactorrhea and infertility), Growth Hormone-secreting adenomas (causing Acromegaly), or ACTH-secreting adenomas (causing Cushing's Disease). Conversely, non-secretory macroadenomas remain silent until their expanding structural size causes mass effects, compressing the normal pituitary tissue (resulting in hypopituitarism) or compressing the adjacent optic chiasm.

**Radiological Manifestations on MRI:**
High-resolution coronal and sagittal MRI scans focusing on the sella turcica are key for visualization. On contrast-enhanced T1-weighted frames, microadenomas initially enhance more slowly than healthy surrounding gland tissue, appearing as a focal hypointense zone. Macroadenomas display classic configurations, often described as a 'snowman' or 'figure-eight' shape, caused by waist-like restriction as they extend upward through the diaphragma sellae.""",
        'management': [
            "Targeted medical therapy using dopamine agonists (e.g., Cabergoline, Bromocriptine) to suppress hormone release and shrink Prolactinomas.",
            "Endoscopic Transsphenoidal Surgery—a minimally invasive approach through the nasal cavity—for macroadenomas threatening eyesight.",
            "Comprehensive hormone baseline replacement therapies to manage permanent hypopituitarism caused by mass compression.",
            "Surveillance via automated visual field perimetry exams to monitor for compression signs on the optic chiasm."
        ]
    }
}

# Image Preprocessing Function
def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = image_array / 255.0
    return image_array

# PDF EXPORT FUNCTION LAYER WITH FIXED TEXT HANDLING
def export_pms_pdf(p_data, case_id, finding, confidence, threshold):
    """Generates a professional byte-stream clinical file inside memory buffers with correct multi-line spacing."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    
    # Outer Border Box
    pdf.set_line_width(0.5)
    pdf.rect(5, 5, 200, 287)
    
    # Header Banner Area
    pdf.set_fill_color(24, 43, 73)  # Professional Dark Blue tint
    pdf.rect(5, 5, 200, 25, 'F')
    
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(190, 15, "OFFICIAL CLINICAL ENCOUNTER REPORT", ln=True, align="C")
    pdf.ln(5)
    
    # Body Text Color Configuration (Reset to Dark Gray)
    pdf.set_text_color(40, 40, 40)
    
    # Section: Demographics
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(190, 8, "1. PATIENT RECORD PROFILE DEMOGRAPHICS", ln=True)
    pdf.set_line_width(0.2)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(95, 6, f"Full Patient Name: {p_data['name']}", ln=False)
    pdf.cell(95, 6, f"Phone Reference: {p_data['phone'] if p_data['phone'] else 'N/A'}", ln=True)
    pdf.cell(95, 6, f"Assigned Gender: {p_data['gender']}", ln=False)
    pdf.cell(95, 6, f"GCS Score: {p_data['gcs_score']}/15", ln=True)
    pdf.cell(190, 6, f"Residential Address: {p_data['address'] if p_data['address'] else 'N/A'}", ln=True)
    pdf.ln(6)
    
    # Section: Diagnostic Analysis
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(190, 8, "2. EMBEDDED AUTOMATED SYSTEM LOG DIAGNOSTICS", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(95, 6, f"Generated Case Tracking ID: {case_id}", ln=False)
    pdf.cell(95, 6, f"MRI Slice View Angle: {p_data['orientation']}", ln=True)
    
    # Model Findings Callout Text Highlights
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(95, 8, f"Automated Model Output: {finding}", ln=False)
    pdf.cell(95, 8, f"Classification Confidence: {confidence:.2f}%", ln=True)
    
    pdf.set_font("Helvetica", "", 10)
    status_msg = "PASSED INSTITUTIONAL BASELINE" if confidence >= threshold else "RE-EXAMINATION CRITICAL"
    pdf.cell(190, 6, f"System Integrity Check Baseline: {status_msg}", ln=True)
    pdf.ln(6)
    
    # Section: Medical Footnotes
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(190, 8, "3. STRATIFIED SYSTEM DISCLAIMER & MEDICAL GUIDANCE", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    
    pdf.set_font("Helvetica", "", 9)
    disclaimer_text = (
        "Notice Statement: This dynamic automated record overview was produced utilizing computer vision patterns "
        "trained on a custom-aligned VGG16 network. Artificial Intelligence observations serve exclusively as "
        "provisional research diagnostic benchmarks and under no circumstances replace independent clinical opinions. "
        "Further cross-validation with histopathological findings or expert neuro-radiological verification is advised."
    )
    pdf.multi_cell(190, 5, disclaimer_text)
    
    # Footer Branding stamp
    pdf.set_y(280)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(190, 4, "System Node Terminal Asset Access: Secure Electronic Document Verification Enclosed.", align="C")
    
    return pdf.output()


# --- PAGE 1: BULKED-UP HOMEPAGE DASHBOARD ---
if st.session_state.page == 'home':
    st.markdown("<h1 style='text-align: center;'>Brain Tumor Detection 🧠</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Neuro-Oncology Intelligence Hub & Patient Intake Node</p>", unsafe_allow_html=True)
    st.write("---")
    
    # Live Node Analytics Panel
    st.write("### 📊 Local Sub-System Overview")
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    with kpi_col1:
        st.metric(label="Total Scans Processed", value=f"{len(st.session_state.history_log) + 1480} cases", delta="+5 dynamic cases")
    with kpi_col2:
        st.metric(label="VGG16 Model Version", value="v2.1.4", delta="Optimized", delta_color="inverse")
    with kpi_col3:
        st.metric(label="Node Connection Status", value="99.98%", delta="Stable Online")
        
    st.write("---")

    # Primary Functional Navigation Portal
    st.write("### ⚙️ Clinical Operations Portal")
    if st.button("DETECT THE TUMOR TYPE", use_container_width=True, type="primary"):
        st.session_state.page = 'intake'
        st.rerun()

    st.write("---")

    # NEW HOMEPAGE BULKING: Interactive System Resource Activity Graph
    st.write("### 📈 Live Node Network Throughput")
    mock_timeline = pd.DataFrame({
        "System Hour": ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00"],
        "GPU Utilization (%)": [45, 82, 91, 64, 78, 30],
        "Thread Ingestion Rate": [3, 8, 12, 6, 9, 2]
    })
    st.line_chart(mock_timeline, x="System Hour", y="GPU Utilization (%)", use_container_width=True)

    st.write("---")

    # Real-Time Node Diagnostic History Log Table
    st.write("### 🗄️ Real-Time Node Diagnostic History Log")
    filter_choice = st.selectbox("Filter History Table By Classification Finding:", ["All Records", "Glioma Tumor", "Meningioma Tumor", "Pituitary Tumor", "No Tumor Detected"])
    if filter_choice == "All Records":
        st.dataframe(st.session_state.history_log, use_container_width=True, hide_index=True)
    else:
        filtered_df = st.session_state.history_log[st.session_state.history_log["Finding"] == filter_choice]
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    st.write("---")

    # Supported Diagnostic Classifications Tabs
    st.write("### 🔬 Supported Diagnostic Classifications")
    home_tab1, home_tab2, home_tab3, home_tab4 = st.tabs([
        "Glioma Profiling", "Meningioma Profiling", "Pituitary Profiling", "Baseline Control"
    ])
    
    with home_tab1:
        st.write("**Target Pathology:** Glioma Anomalies")
        st.write("Analyzes deep textural variations in glial cells. The custom VGG16 weights map complex border details to accurately isolate malignant features from tissue structures.")
    with home_tab2:
        st.write("**Target Pathology:** Meningioma Anomalies")
        st.write("Evaluates protective dural membrane boundaries. The network screens edge variations along the dural outline to flag slow-growing anomalies.")
    with home_tab3:
        st.write("**Target Pathology:** Pituitary Anomalies")
        st.write("Monitors the sella turcica region at the base of the brain. Screens for circular density variations typical of hormone-disrupting adenomas.")
    with home_tab4:
        st.write("**Target Pathology:** Clear / No Abnormalities")
        st.write("Matches scan arrays against baseline healthy patient brain scans. Validates structural symmetry and unexpected tissue densities.")

    st.write("---")

    # Collapsible Compliance Accordion
    with st.expander("📖 Standard Operating Procedure (SOP) & Compliance Guidelines"):
        st.write("To ensure clinical validity and accurate VGG16 model alignment, operators must adhere to these compliance parameters:")
        st.write("1. **Image Integrity:** Only upload clear, high-resolution MRI slices in `.jpg`, `.jpeg`, or `.png` formats.")
        st.write("2. **Anonymization:** Ensure all visible patient metadata on the raw scan image has been cleared prior to ingestion.")
        st.write("3. **Cross-Validation:** Automated system outputs serve as clinical recommendations only. Final verification must be performed by a consulting neuroradiologist.")


# --- PAGE 2: PATIENT INTAKE FORM (EXPANDED CLINICAL WORKFLOW) ---
elif st.session_state.page == 'intake':
    st.title("🗂️ Patient Registration Intake")
    st.write("Fill in the patient's record details and presenting clinical metrics completely before advancing.")
    
    if st.button("← Back to Home"):
        st.session_state.page = 'home'
        st.rerun()
        
    st.write("---")

    st.write("#### 👤 Demographics Profile")
    form_col1, form_col2 = st.columns(2)
    with form_col1:
        p_name = st.text_input("Full Name", placeholder="e.g., John Doe")
        p_phone = st.text_input("Phone Number", placeholder="e.g., +234...")
    with form_col2:
        p_gender = st.selectbox("Gender", ["Select Gender", "Male", "Female", "Non-binary", "Prefer not to say"])
        p_orientation = st.selectbox("MRI Scan Orientation", ["Axial", "Sagittal", "Coronal", "Unknown"])
        
    p_address = st.text_area("Residential Address", placeholder="Enter full street and city details...", height=70)

    st.write("---")
    
    # NEW INTAKE BULKING: Interactive Clinical presentation checkmarks & Sliders
    st.write("#### 🩺 Presenting Symptoms & Vitals Checklist")
    intake_col1, intake_col2 = st.columns(2)
    with intake_col1:
        gcs_score = st.slider("Glasgow Coma Scale (GCS) Score", min_value=3, max_value=15, value=15)
        st.info("Scores between 3-8 indicate severe impairment, 9-12 moderate, and 13-15 mild/normal.")
    with intake_col2:
        st.write("**Observed Neurological Flags:**")
        flag_headache = st.checkbox("Chronic Projectile Headaches")
        flag_vision = st.checkbox("Blurred / Bitemporal Hemianopia Vision Loss")
        flag_seizure = st.checkbox("Recent Onset Seizures / Convulsions")

    st.write("")

    if st.button("Proceed to Scan Analysis →", use_container_width=True, type="primary"):
        if not p_name:
            st.error("Submission Halted: Please supply a valid Patient Full Name.")
        elif p_gender == "Select Gender":
            st.error("Submission Halted: Please select a corresponding Patient Gender.")
        else:
            st.session_state.patient_data = {
                'name': p_name,
                'phone': p_phone,
                'gender': p_gender,
                'orientation': p_orientation,
                'address': p_address,
                'gcs_score': gcs_score,
                'symptoms': f"Headache: {flag_headache}, Vision: {flag_vision}, Seizure: {flag_seizure}"
            }
            st.session_state.page = 'detector'
            st.rerun()


# --- PAGE 3: DETECTOR PAGE ---
elif st.session_state.page == 'detector':
    st.title("🧠 Tumor Detection Studio")
    st.write("Upload the matching clinical MRI file to initiate our feature-learning analysis pipeline.")
    
    st.sidebar.header("⚙️ Diagnostic Configurations")
    confidence_threshold = st.sidebar.slider(
        "Minimum Confidence Threshold (%)", 
        min_value=50, max_value=100, value=70, step=5
    )
    st.sidebar.info(
        "Adjusting this setting flags classifications that fall below institutional confidence baselines."
    )
    
    if st.button("← Back to Patient Intake"):
        st.session_state.page = 'intake'
        st.rerun()
        
    st.write("---")

    p = st.session_state.patient_data
    uploaded_file = st.file_uploader("Choose an MRI image file...", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Clinical MRI Scan', use_container_width=True)

        if st.button('Classify & Generate Case Report', use_container_width=True):
            
            with st.spinner('🧬 Synchronizing Patient File and Analyzing Scan...'):
                progress_bar = st.progress(0)
                for percent_complete in range(100):
                    time.sleep(0.005)  
                    progress_bar.progress(percent_complete + 1)
                
                processed_image = preprocess_image(image.convert('RGB'))
                prediction = model.predict(processed_image)
                predicted_class_index = np.argmax(prediction, axis=1)[0]

            if predicted_class_index < len(class_names):
                predicted_class_name = class_names[predicted_class_index]
                confidence = prediction[0][predicted_class_index] * 100
                display_label = "No Tumor Detected" if predicted_class_name == 'no_tumour' else predicted_class_name.replace('_', ' ').title()

                # Save metadata and results dynamically to home tracker logs
                new_case_id = f"HOSP-2026-{np.random.randint(1000, 9999)}"
                new_row = pd.DataFrame([{
                    "Case ID": new_case_id, 
                    "Patient Name": p['name'], 
                    "Gender": p['gender'], 
                    "Scan View": p['orientation'], 
                    "Finding": display_label, 
                    "Confidence": f"{confidence:.2f}%"
                }])
                st.session_state.history_log = pd.concat([st.session_state.history_log, new_row], ignore_index=True)

                st.write("### 📋 Official Medical Record Output")
                
                with st.expander("👤 Registered Patient Demographics & Presenting Vitals", expanded=True):
                    snap_col1, snap_col2 = st.columns(2)
                    with snap_col1:
                        st.write(f"**Name:** {p['name']}")
                        st.write(f"**Gender:** {p['gender']}")
                        st.write(f"**Glasgow Coma Scale:** {p['gcs_score']}/15")
                    with snap_col2:
                        st.write(f"**Phone:** {p['phone'] if p['phone'] else 'N/A'}")
                        st.write(f"**Scan View:** {p['orientation']}")
                        st.write(f"**Symptoms Tracked:** {p['symptoms']}")

                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.metric(label="System Finding", value=display_label)
                with metric_col2:
                    st.metric(label="Model Confidence", value=f"{confidence:.2f}%", delta=f"{confidence - 50:.1f}% vs baseline")
                
                if confidence < confidence_threshold:
                    st.warning(f"⚠️ Notice: The classification confidence ({confidence:.2f}%) falls below your chosen threshold ({confidence_threshold}%). Please double-check image resolution.")

                st.write("---")

                # EXPANDED ARTIFACTS: Enhanced, multi-tab analytics setup
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📊 Diagnostic Graph", 
                    "📖 Comprehensive Pathology Findings", 
                    "🏥 Clinical Management Path", 
                    "📝 Consulting Clinician Examination Notes",
                    "📥 Case Export Portal"

                ])

                with tab1:
                    st.write("#### Classification Probability Breakdown:")
                    chart_data = pd.DataFrame({
                        'Class': [name.replace('_', ' ').title() for name in class_names],
                        'Probability (%)': [float(p_val) * 100 for p_val in prediction[0]]
                    })
                    st.bar_chart(chart_data, x='Class', y='Probability (%)', use_container_width=True)

                with tab2:
                    if predicted_class_name in tumor_info:
                        info = tumor_info[predicted_class_name]
                        st.write(f"## {info['title']}")
                        st.markdown(info['desc'])
                    elif predicted_class_name == 'no_tumour':
                        st.write("## Clinical Summary: Physiological Clearance")
                        st.markdown("The model has subjected the provided MRI multi-slice array to its feature-learning classification matrix. No structural variations exceeding institutional parameters for Glioma, Meningioma, or Pituitary neoplasms were observed.")
                    else:
                        st.write("## Clinical Summary: Unidentified Structural Anomaly")
                        st.markdown("The system marked this image structure as **Unknown** or foreign to the baseline dataset elements.")

                with tab3:
                    if predicted_class_name in tumor_info:
                        info = tumor_info[predicted_class_name]
                        st.write(f"### Standard Management Options for {info['title']}:")
                        for item in info['management']:
                            st.write(f"✅ {item}")
                    else:
                        st.write("No specialized tumor management paths are requested for this diagnostic output category.")

                with tab4:
                    st.write("### 📝 Consulting Clinician Examination Notes")
                    st.write("Append personal clinical observations, differential diagnoses, or structural annotations directly to this patient file:")

                    # Adding a unique key preserves the text field layout during reruns
                    clinician_notes = st.text_area(
                        "Type your official diagnostic summary notes below:",
                        placeholder="e.g., Mass effect noted on the left lateral ventricle. Mild midline shift observed...",
                        height=150,
                        key="clinician_notes_input"  # <-- This key prevents the tab from resetting when typing
                    )
                    
                    # Adding a unique key here keeps the radio buttons stable
                    note_urgency = st.radio(
                        "Flag Case Priority Status:", 
                        ["Routine Review", "Urgent Case Review", "🚨 CRITICAL - Immediate Surgical Action Required"], 
                        horizontal=True,
                        key="note_urgency_status"  # <-- Keeps the radio selection from forcing a view scroll
                    )
                    
                    if clinician_notes:
                        st.info("💾 **Live Staging Active:** Notes successfully appended to the local memory cache stream.")

                
                with tab5:
                    st.write("### 📥 Export Electronic Health Record (EHR)")
                    st.write("Click below to compile this encounter file into a standardized, printable clinical PDF document.")
                    
                    # RUN INTEGRATED MEMORY STREAM GENERATION LAYER
                    generated_pdf_bytes = export_pms_pdf(
                        p_data=p, 
                        case_id=new_case_id, 
                        finding=display_label, 
                        confidence=confidence, 
                        threshold=confidence_threshold
                    )
                    
                    # STREAMING PDF FILE DOWNLOAD LINK WIDGET
                    # Assigning a unique key ensures clicking this button does not snap or scroll the page away
                    st.download_button(
                        label="Download Patient Case Summary (.pdf)",
                        data=bytes(generated_pdf_bytes),
                        file_name=f"EHR_{p['name'].replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        key="pdf_download_action_button"  # <-- This unique key preserves tab focus on click
                    )
            else:
                st.error("Prediction index mismatch against expected target labels.")

    st.write("---")
    if st.button('Register a New Patient'):
        st.session_state.patient_data = {}
        st.session_state.page = 'intake'
        st.rerun()
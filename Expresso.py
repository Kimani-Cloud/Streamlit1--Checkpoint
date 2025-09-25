import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import io
from pandas_profiling import ProfileReport
import streamlit.components.v1 as components

# Set page configuration
st.set_page_config(
    page_title="Expresso Churn Prediction",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("📱 Expresso Churn Prediction Dashboard")
st.markdown("""
This application predicts customer churn for Expresso telecommunications services.
The model is trained on customer behavior data including recharge patterns, call usage, and package activations.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose a section", 
                               ["Data Exploration", "Model Training", "Churn Prediction"])

# Load data
@st.cache_data
def load_data():
    return pd.read_csv('Expresso_churn_dataset.csv')

@st.cache_data
def preprocess_data(_df):
    """Preprocess the data with caching for faster repeated access"""
    # Handle missing values
    df_clean = _df.copy()
    
    # Fill numerical missing values with median
    numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
    df_clean[numerical_cols] = df_clean[numerical_cols].fillna(df_clean[numerical_cols].median())
    
    # Fill categorical missing values with mode
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != 'user_id':  # Skip user_id
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown')
    
    # Encode categorical variables
    label_encoders = {}
    for col in ['REGION', 'TENURE', 'MRG', 'TOP_PACK']:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col].astype(str))
        label_encoders[col] = le
    
    return df_clean, label_encoders

# Load the dataset
df = load_data()

# Data Exploration Section
if app_mode == "Data Exploration":
    st.header("📊 Data Exploration")
    
    # Display dataset info
    st.subheader("Dataset Overview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Shape:**", df.shape)
        st.write("**Number of Features:**", len(df.columns))
        st.write("**Churn Rate:**", f"{df['CHURN'].mean():.2%}")
    
    with col2:
        st.write("**Missing Values:**")
        missing_data = df.isnull().sum()
        st.write(missing_data[missing_data > 0])
    
    # Display first few rows
    st.subheader("Sample Data")
    st.dataframe(df.head(10))
    
    # Data description
    st.subheader("Variable Definitions")
    variable_defs = {
        'REGION': 'The location of each client',
        'TENURE': 'Duration in the network',
        'MONTANT': 'Top-up amount',
        'FREQUENCE_RECH': 'Number of times the customer refilled',
        'REVENUE': 'Monthly income of each client',
        'ARPU_SEGMENT': 'Income over 90 days / 3',
        'FREQUENCE': 'Number of times the client has made an income',
        'DATA_VOLUME': 'Number of connections',
        'ON_NET': 'Inter expresso call',
        'ORANGE': 'Call to orange',
        'TIGO': 'Call to Tigo',
        'ZONE1': 'Call to zones1',
        'ZONE2': 'Call to zones2',
        'MRG': 'A client who is going',
        'REGULARITY': 'Number of times the client is active for 90 days',
        'TOP_PACK': 'The most active packs',
        'FREQ_TOP_PACK': 'Number of times the client has activated the top pack packages',
        'CHURN': 'Target variable to predict'
    }
    
    for var, desc in variable_defs.items():
        st.write(f"**{var}:** {desc}")
    
    # Basic statistics
    st.subheader("Descriptive Statistics")
    st.write(df.describe())
    
    # Visualization
    st.subheader("Data Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn distribution
        fig, ax = plt.subplots()
        df['CHURN'].value_counts().plot(kind='bar', ax=ax)
        ax.set_title('Churn Distribution')
        ax.set_xlabel('Churn')
        ax.set_ylabel('Count')
        st.pyplot(fig)
    
    with col2:
        # Region distribution
        fig, ax = plt.subplots()
        df['REGION'].value_counts().plot(kind='bar', ax=ax)
        ax.set_title('Region Distribution')
        ax.set_xlabel('Region')
        ax.set_ylabel('Count')
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# Model Training Section
elif app_mode == "Model Training":
    st.header("🤖 Model Training")
    
    # Data preprocessing
    st.subheader("Data Preprocessing")
    
    # Use cached preprocessing
    df_clean, label_encoders = preprocess_data(df)
    
    # Feature selection
    features = ['REGION', 'TENURE', 'MONTANT', 'FREQUENCE_RECH', 'REVENUE', 
                'ARPU_SEGMENT', 'FREQUENCE', 'DATA_VOLUME', 'ON_NET', 'ORANGE', 
                'TIGO', 'ZONE1', 'ZONE2', 'REGULARITY', 'FREQ_TOP_PACK']
    
    X = df_clean[features]
    y = df_clean['CHURN']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    st.write("**Training Data Shape:**", X_train.shape)
    st.write("**Testing Data Shape:**", X_test.shape)
    
    # Model training
    st.subheader("Model Training")
    
    # Add model parameter controls
    col1, col2, col3 = st.columns(3)
    with col1:
        n_estimators = st.slider("Number of Trees", 10, 200, 50, 10)
    with col2:
        max_depth = st.slider("Max Depth", 3, 20, 10)
    with col3:
        n_jobs = st.slider("CPU Cores", 1, 4, -1)
    
    if st.button("Train Random Forest Model"):
        with st.spinner("Training model..."):
            # Train Random Forest classifier with optimized parameters
            rf_model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=n_jobs,  # Use all available cores
                min_samples_split=10,  # Prevent overfitting and speed up training
                min_samples_leaf=5,    # Prevent overfitting and speed up training
                bootstrap=True,
                oob_score=True         # Out-of-bag score for validation
            )
            
            # Show training progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text('Training Random Forest model...')
            progress_bar.progress(50)
            
            rf_model.fit(X_train_scaled, y_train)
            
            progress_bar.progress(100)
            status_text.text('Model training completed!')
            
            # Make predictions
            y_pred = rf_model.predict(X_test_scaled)
            y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            oob_score = rf_model.oob_score_
            
            # Display results
            st.success("Model training completed!")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{accuracy:.2%}")
            
            with col2:
                st.metric("OOB Score", f"{oob_score:.2%}")
            
            with col3:
                st.metric("Training Samples", len(X_train))
            
            with col4:
                st.metric("Test Samples", len(X_test))
            
            # Feature importance
            st.subheader("Feature Importance")
            feature_importance = pd.DataFrame({
                'feature': features,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            fig, ax = plt.subplots()
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature', ax=ax)
            ax.set_title('Top 10 Feature Importance')
            st.pyplot(fig)
            
            # Confusion matrix
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots()
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)
            
            # Save model and preprocessing objects
            joblib.dump(rf_model, 'churn_model.pkl')
            joblib.dump(scaler, 'scaler.pkl')
            joblib.dump(label_encoders, 'label_encoders.pkl')
            joblib.dump(features, 'features.pkl')
            
            st.success("Model and preprocessing objects saved successfully!")

# Churn Prediction Section
elif app_mode == "Churn Prediction":
    st.header("🔮 Churn Prediction")
    
    try:
        # Load trained model and preprocessing objects
        model = joblib.load('churn_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        features = joblib.load('features.pkl')
        
        st.success("Model loaded successfully!")
        
        # Create input form
        st.subheader("Enter Customer Details")
        
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                region = st.selectbox("REGION", options=['DAKAR', 'FATICK', 'LOUGA', 'THIES', 'TAMBACOUNDA', 'KAOLACK', 'SAINT-LOUIS', 'KOLDA'])
                tenure = st.selectbox("TENURE", options=['K > 24 month', 'I 18-21 month', 'G 12-15 month', 'H 15-18 month'])
                montant = st.number_input("MONTANT (Top-up amount)", min_value=0, max_value=20000, value=1000)
                frequence_rech = st.number_input("FREQUENCE_RECH (Number of refills)", min_value=0, max_value=50, value=5)
                revenue = st.number_input("REVENUE (Monthly income)", min_value=0, max_value=20000, value=1000)
                arpu_segment = st.number_input("ARPU_SEGMENT (90-day income/3)", min_value=0, max_value=10000, value=500)
            
            with col2:
                frequence = st.number_input("FREQUENCE (Income frequency)", min_value=0, max_value=50, value=5)
                data_volume = st.number_input("DATA_VOLUME (Number of connections)", min_value=0, max_value=100000, value=1000)
                on_net = st.number_input("ON_NET (Inter expresso calls)", min_value=0, max_value=5000, value=100)
                orange = st.number_input("ORANGE (Calls to Orange)", min_value=0, max_value=500, value=50)
                tigo = st.number_input("TIGO (Calls to Tigo)", min_value=0, max_value=500, value=50)
                zone1 = st.number_input("ZONE1 (Calls to zone1)", min_value=0, max_value=20, value=2)
                zone2 = st.number_input("ZONE2 (Calls to zone2)", min_value=0, max_value=20, value=2)
                regularity = st.number_input("REGULARITY (Active days in 90 days)", min_value=0, max_value=100, value=30)
                freq_top_pack = st.number_input("FREQ_TOP_PACK (Top pack activations)", min_value=0, max_value=50, value=5)
            
            submitted = st.form_submit_button("Predict Churn")
            
            if submitted:
                # Prepare input data
                input_data = {
                    'REGION': region,
                    'TENURE': tenure,
                    'MONTANT': montant,
                    'FREQUENCE_RECH': frequence_rech,
                    'REVENUE': revenue,
                    'ARPU_SEGMENT': arpu_segment,
                    'FREQUENCE': frequence,
                    'DATA_VOLUME': data_volume,
                    'ON_NET': on_net,
                    'ORANGE': orange,
                    'TIGO': tigo,
                    'ZONE1': zone1,
                    'ZONE2': zone2,
                    'REGULARITY': regularity,
                    'FREQ_TOP_PACK': freq_top_pack
                }
                
                # Convert to DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Encode categorical variables
                for col in ['REGION', 'TENURE']:
                    if col in label_encoders:
                        input_df[col] = label_encoders[col].transform(input_df[col])
                
                # Ensure all features are present and in correct order
                for feature in features:
                    if feature not in input_df.columns:
                        input_df[feature] = 0
                
                input_df = input_df[features]
                
                # Scale features
                input_scaled = scaler.transform(input_df)
                
                # Make prediction
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0]
                
                # Display results
                st.subheader("Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.error(f"🚨 High Churn Risk: {prediction_proba[1]:.2%}")
                    else:
                        st.success(f"✅ Low Churn Risk: {prediction_proba[0]:.2%}")
                
                with col2:
                    st.metric("Probability of Churn", f"{prediction_proba[1]:.2%}")
                    st.metric("Probability of Retention", f"{prediction_proba[0]:.2%}")
                
                # Feature importance for this prediction
                st.subheader("Key Factors Influencing This Prediction")
                
                # Get feature contributions
                feature_contributions = pd.DataFrame({
                    'feature': features,
                    'importance': model.feature_importances_,
                    'value': input_df.iloc[0].values
                }).sort_values('importance', ascending=False)
                
                st.dataframe(feature_contributions.head(10))
                
    except FileNotFoundError:
        st.warning("Please train the model first in the 'Model Training' section.")

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    "Expresso Churn Prediction Dashboard | "
    "Based on Zindi Expresso Churn Prediction Challenge"
)
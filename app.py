
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# Application title
st.title("🩺 Diabetes Classification Using Decision Tree")
st.write("Machine Learning project to predict diabetes using medical measurements.")

st.info(
    "This application is for educational purposes only. "
    "It is not intended for medical diagnosis."
)

# Dataset upload
st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload diabetes_classification_100_records.csv",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # Dataset preview
    st.header("1. Dataset Overview")
    st.dataframe(df.head())

    st.write("Dataset Shape:", df.shape)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    # Required columns
    target = "Outcome"

    if target not in df.columns:
        st.error("Dataset must contain an 'Outcome' column.")
        st.stop()

    # Handle missing values
    df = df.dropna()

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Keep numeric columns
    X = X.select_dtypes(include=["number"])

    if X.empty or len(df) < 2:
        st.error("Dataset does not contain enough valid numeric records.")
        st.stop()

    # Train and test split
    st.header("2. Train-Test Split")

    stratify_value = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_value
    )

    st.write("Training Records:", len(X_train))
    st.write("Testing Records:", len(X_test))

    # Decision Tree model
    st.header("3. Decision Tree Model")

    max_depth = st.sidebar.slider(
        "Select Tree Depth",
        min_value=1,
        max_value=10,
        value=3
    )

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    st.header("4. Model Performance")

    col1, col2 = st.columns(2)

    col1.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Testing Records", len(X_test))

    # Classification report
    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
        output_dict=True
    )

    st.dataframe(pd.DataFrame(report).transpose())

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

    # Decision Tree visualization
    st.header("5. Decision Tree Visualization")

    fig, ax = plt.subplots(figsize=(20, 10))

    plot_tree(
        model,
        feature_names=X.columns,
        class_names=[str(c) for c in model.classes_],
        filled=True,
        rounded=True,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    # Custom prediction
    st.header("6. Predict Diabetes")

    st.write("Enter medical measurements below:")

    input_values = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns):
        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=float(X[feature].median()),
                step=1.0
            )

    if st.button("Predict Diabetes"):
        input_df = pd.DataFrame([input_values])

        prediction = model.predict(input_df)[0]

        if prediction == 1:
            st.error("Prediction: Diabetes (Class 1)")
        else:
            st.success("Prediction: No Diabetes (Class 0)")

else:
    st.warning("Please upload your diabetes CSV dataset to begin.")

    st.markdown("""
    ### Project workflow
    1. Upload the diabetes dataset.
    2. Explore the dataset.
    3. Handle missing values.
    4. Separate features and target.
    5. Split training and testing data.
    6. Train the Decision Tree Classifier.
    7. Evaluate model accuracy.
    8. Predict diabetes.
    """)

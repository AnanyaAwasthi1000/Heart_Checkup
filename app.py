import os    #operating system
import pandas as pd
import streamlit as st
from google import genai
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler
from streamlit_option_menu import option_menu


load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="Heart Disease Prediction",page_icon="🫀")



with st.sidebar:
    st.markdown("<h1 style='text-align:center'>🫀</h1>",unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center'>Heart Disease</h2>",unsafe_allow_html=True)
    st.caption("Dashboard")
    select = option_menu(menu_title="Navigation",options=["Dashboard","Visualization","Prediction"],icons=["table","bar-chart","cpu"],default_index=0)
    st.success("Ananya Awasthi")
    st.info("Project Ready")


#1st part
df = pd.read_csv("Dataset/heart.csv")

x = df.drop("target",axis=1)
y = df["target"]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
x_train_scaler = scaler.fit_transform(x_train)
x_test_scaler = scaler.fit_transform(x_test)

tree_model = DecisionTreeClassifier()
log_model = LogisticRegression()
forest_model = RandomForestClassifier()

tree_model.fit(x_train, y_train)
log_model.fit(x_train_scaler,y_train)
forest_model.fit(x_train,y_train)

tree_pred = tree_model.predict(x_test)
log_pred = log_model.predict(x_test_scaler)
forest_pred = forest_model.predict(x_test)

tree_acc = accuracy_score(y_test, tree_pred)
log_acc = accuracy_score(y_test,log_pred)
forest_acc = accuracy_score(y_test,forest_pred)

model_result = pd.DataFrame({
    "Model":["Decision Tree","Random Forest","Logistic Regression"],
    "Accuracy":[tree_acc,log_acc,forest_acc]
})

model_result = model_result.sort_values(by="Accuracy",ascending=False)

best_model_name = model_result.iloc[0]["Model"]
best_accuracy = model_result.iloc[0]["Accuracy"]

if select =="Dashboard":
    st.subheader("Model Coparision")
    st.dataframe(model_result,use_container_width=True)


    st.success(f"Best Model : {best_model_name}")
    st.info(f"Best Accuracy : {best_accuracy*100:.2f}")

    c1,c2,c3 = st.columns(3)
    with c1:
        st.metric("Logistic",f"{log_acc*100:.2f} %")
    with c2:
        st.metric("Decision Tree",f"{tree_acc*100:.2f} %")
    with c3:
        st.metric("Random Forest",f"{forest_acc*100:.2f} %")
    st.divider()


#2nd part
if select =="Visualization":

    st.subheader("Data Visualization")
    tab1,tab2,tab3 = st.tabs(["Distribution","Relationship","Heatmap"])

    with tab1:
        st.subheader("Distribution Graph")
        c1,c2 = st.columns(2)

        with c1:
            st.subheader("Heart Disease Distribution")
            fig,ax = plt.subplots(figsize=(4,3),facecolor="pink")
            target = df["target"].value_counts()
            ax.bar(["Healthy","Disease"],target.values)
            st.pyplot(fig)

        with c2:
            st.subheader("Gender Distribution")
            fig,ax = plt.subplots(figsize=(4,3),facecolor="pink")
            gender = df["gender"].value_counts()
            ax.bar(["Male","Female"],gender.values)
            st.pyplot(fig)


        c3,c4 = st.columns(2)
        with c3:
            st.subheader("Age Distribution")
            fig,ax= plt.subplots(figsize=(4,3),facecolor="pink")
            ax.hist(df["age"],bins=25)
            ax.set_xlabel("Age")
            st.pyplot(fig)

        with c4:
            st.subheader("Age Distribution")
            fig,ax= plt.subplots(figsize=(4,3),facecolor="pink")
            ax.hist(df["age"],bins=25)
            ax.set_xlabel("Age")
            st.pyplot(fig)



    with tab2:
        st.subheader("Relationship Graph")

        c1,c2 = st.columns(2)
        with c1:
            st.subheader("Age vs Cholesterol")
            fig,ax = plt.subplots(figsize=(4,3),facecolor="grey")
            ax.scatter(df["age"],df["chol"],alpha=0.8,c=df["age"],cmap="cool",s=7)
            ax.set_xlabel("Age")
            ax.set_ylabel("Cholesterol")
            st.pyplot(fig)

        with c2:
                st.subheader("Blood Pressure vs Heart Rate")
                fig,ax = plt.subplots(figsize=(4,3),facecolor="grey")
                ax.scatter(df["trestbps"],df["thalachh"],alpha=0.8,c=df["trestbps"],cmap="ocean",s=15)
                ax.set_xlabel("Blood Pressure")
                ax.set_ylabel("Heart Rate")
                st.pyplot(fig)



    with tab3:
        st.subheader("Correlation Heatmap Graph")
        fig,ax = plt.subplots(figsize=(8,5),facecolor="grey")
        heat = ax.imshow(df.corr(),cmap="coolwarm")
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels(df.columns,rotation=90,fontsize=10)
        ax.set_yticks(range(len(df.columns)))
        ax.set_yticklabels(df.columns,fontsize=10)
        plt.colorbar(heat)
        st.pyplot(fig)


    st.divider()




#3rd part
if select =="Prediction":
    st.subheader("Heart Disease Prediction")
    c1,c2 = st.columns(2)
    with c1:
        age = st.number_input("Enter your age:",18,100,20)
        gender = st.selectbox("Gender:",[0,1],format_func=lambda x:"Female" if x==0 else "Male")
        cp = st.selectbox("Chest Pain",[0,1,2,3])
        trestbps = st.number_input("Resting blood pressure",80,250,120)
        chol = st.number_input("Cholesterol",100,600,200)
        fbs = st.selectbox("Fasting Blood Sugar",[0,1])
        restecg = st.selectbox("Resting Electrocardiographic :",[0,1,2])

    with c2:
        thalachh = st.number_input("Maximum Heart Rate",60,220,150)
        exang = st.selectbox("Exersice:",[0,1],format_func=lambda x: "No" if x==0 else "Yes")
        oldpeak = st.number_input("OLd peak :",0.0,10.0,1.0)
        slope = st.selectbox("Slope:",[0,1,2])
        ca = st.selectbox("Major vessel:",[0,1,2,3,4])
        thal = st.selectbox("Thalassemia:",[0,1,2,3])

        st.divider()

    if st.button("Predict",use_container_width=True):
        patient = pd.DataFrame([{
            "age":age,
            "gender":gender,
            "cp":cp,
            "trestbps":trestbps,
            "chol":chol,
            "fbs":fbs,
            "restecg":restecg,
            "thalachh":thalachh,
            "exang":exang,
            "oldpeak":oldpeak,
            "slope":slope,
            "ca":ca,
            "thal":thal
        }])

        if best_model_name == "Logistic Regression":
            result = log_model.predict(scaler.transform(patient))
        elif best_model_name == "Decision Tree":
            result = tree_model.predict(patient)
        else:
            result = forest_model.predict(patient)

        st.subheader("Prediction Result")
        if result[0] == 1:
            st.error("You have Heart Disease")
            cp_map = {
                0: "Typical Angina",
                1: "Atypical Angina",
                2: "Non-Anginal Pain",
                3: "Asymptomatic"
            }
            restecg_map = {
                0: "Normal",
                1: "AT-T Wave Abnormality",
                2: "Left Ventricular Hypertrophy"
            }
            slope_map = {
                0: "Upsloping",
                1: "Flat",
                2: "Downsloping"    
            }
            thal_map = {
                0: "Normal",        
                1: "Fixed Defect",
                2: "Reversable Defect",
                3: "Unknown"
            }
            
            prompt = f"""
            You are a experienced cardiologist. 
            A patient heart disease prediction model classification this patient as having High Risk.
            Patient details are as follows:
            Age: {age}
            Gender: {"Male" if gender==1 else "Female"}
            Chest Pain Type: {cp_map[cp]}
            Resting Blood Pressure: {trestbps} 
            Cholesterol: {chol} mg/dl
            Fasting Blood Sugar: {"Greater than 120 mg/dl" if fbs==1 else "Less than 120 mg/dl"}
            Resting Electrocardiographic: {restecg_map[restecg]}
            Maximum Heart Rate: {thalachh}
            Exercise Angina: {"Yes" if exang==1 else "No"} 
            Old Peak: {oldpeak}
            Slope: {slope_map[slope]}
            Major Vessel: {ca}
            Thalassemia: {thal_map[thal]}

            Give response in this format:
            - Risk Analysis:
            - Possible Reasons:
            - Life Style Advice:
            - Diet instructions:
            - Exercise Instructions:
            - Doctor Recommendations:
            - keep response under 300 words. 
            """

            st.subheader("AI Health Suggestions:")
            try:
                with st.spinner("Generating AI Health Suggestions..."):
                    response = client.models.generate_content(model="gemini-flash-latest", contents=prompt )
                st.markdown(response.text)
                    
            except Exception:
                st.warning("AI Server is busy.this is by default suggestion")
                st.info("""
                - contact with doctor
                - monitor blood pressure
                - reduce cholestrol
                """)




        else:
            st.success("Low risk of Heart Disease")
            st.subheader("AI Health Suggestions:")
            st.info("""
            - Continue your daily exercise routine and maintain a healthy diet.
            - Monitor your blood pressure and cholesterol levels regularly.
            - Avoid smoking and limit alcohol consumption.
            - Manage stress through relaxation techniques and adequate sleep.
            - Schedule regular check-ups with your healthcare provider to track your heart health.
            """
            )

st.markdown("<p style='text-align:center'>Heart Disease Prediction System Developed By <b>ANANYA AWASTHI</b></p>",unsafe_allow_html=True)

                
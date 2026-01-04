import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer

# 1️⃣ Load dataset
data = pd.read_csv("dataset.csv")

# 2️⃣ Convert categorical columns to numbers first
level_map = {"Low": 0, "Medium": 1, "High": 2}
yes_no_map = {"Yes": 1, "No": 0}

data["Parental_Involvement"] = data["Parental_Involvement"].map(level_map)
data["Access_to_Resources"] = data["Access_to_Resources"].map(level_map)
data["Motivation_Level"] = data["Motivation_Level"].map(level_map)
data["Family_Income"] = data["Family_Income"].map(level_map)
data["Teacher_Quality"] = data["Teacher_Quality"].map(level_map)

data["Extracurricular_Activities"] = data["Extracurricular_Activities"].map(yes_no_map)
data["Internet_Access"] = data["Internet_Access"].map(yes_no_map)
data["Learning_Disabilities"] = data["Learning_Disabilities"].map(yes_no_map)

data["School_Type"] = data["School_Type"].map({"Public": 0, "Private": 1})
data["Gender"] = data["Gender"].map({"Male": 0, "Female": 1})

data["Peer_Influence"] = data["Peer_Influence"].map({"Negative":0,"Neutral":1,"Positive":2})
data["Distance_from_Home"] = data["Distance_from_Home"].map({"Near":0,"Moderate":1,"Far":2})
data["Parental_Education_Level"] = data["Parental_Education_Level"].map({"High School":0,"College":1,"Postgraduate":2})

# 3️⃣ Separate features and target
X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

# 4️⃣ Handle missing values using SimpleImputer
imputer = SimpleImputer(strategy="mean")  # fills numeric NaNs with mean
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# 5️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 7️⃣ Predict
y_pred = model.predict(X_test)

# 8️⃣ Show results
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

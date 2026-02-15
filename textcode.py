from sklearn.metrics import confusion_matrix
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tkinter as tk
from tkinter import ttk

df = pd.read_csv('heart.csv')
print(df.head())

fig = plt.figure(figsize=(24, 15))
i = 0
for i, column in enumerate(df):

    sub = fig.add_subplot(3, 5, i+1)
    sub.set_xlabel(column)
    df[column].plot(kind='hist')
    # i=i+1
plt.show()

# Grouped Bar Chart
categorical_list = ['sex', 'cp', 'fbs',
                    'restecg', 'exang', 'slope', 'ca', 'thal']
fig = plt.figure(figsize=(16, 8))
for i in range(len(categorical_list)):
    column = categorical_list[i]
    sub = fig.add_subplot(2, 4, i+1)
    chart = sns.countplot(data=df, x=column, hue='target', palette='RdYlBu')
plt.show()


num_list = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
fig = plt.figure(figsize=(15, 10))
for i in range(len(num_list)):
    column = num_list[i]
    sub = fig.add_subplot(2, 3, i+1)
    sns.boxplot(x='target', y=column, data=df, palette='RdYlBu_r')
plt.show()


X = df.drop(['target'], axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42)


model_logistic = LogisticRegression(solver='liblinear')
model_logistic.fit(X_train, y_train)
y_predict_logistic = model_logistic.predict(X_test)

model_svm = SVC()
model_svm.fit(X_train, y_train)
y_predict_svm = model_svm.predict(X_test)

model_KNN = KNeighborsClassifier()
model_KNN.fit(X_train, y_train)
y_predict_KNN = model_KNN.predict(X_test)

model_decisionTree = DecisionTreeClassifier()
model_decisionTree.fit(X_train, y_train)
y_predict_decisionTree = model_decisionTree.predict(X_test)

model_randomForest = RandomForestClassifier()
model_randomForest.fit(X_train, y_train)
y_predict_randomForest = model_randomForest.predict(X_test)


# accuracy = (true positive + true negative) / (true positive + false positive + false negative + true negative)
accuracy = []
accuracy.append(metrics.accuracy_score(y_test, y_predict_logistic))
accuracy.append(metrics.accuracy_score(y_test, y_predict_svm))
accuracy.append(metrics.accuracy_score(y_test, y_predict_KNN))
accuracy.append(metrics.accuracy_score(y_test, y_predict_decisionTree))
accuracy.append(metrics.accuracy_score(y_test, y_predict_randomForest))


fpr_logistic, tpr_logistic, _thresholds = metrics.roc_curve(
    y_test, y_predict_logistic)
fpr_svm, tpr_svm, _thresholds = metrics.roc_curve(y_test, y_predict_svm)
fpr_KNN, tpr_KNN, _thresholds = metrics.roc_curve(y_test, y_predict_KNN)
fpr_decisionTree, tpr_decisionTree, _thresholds = metrics.roc_curve(
    y_test, y_predict_decisionTree)
fpr_randomForest, tpr_randomForest, _thresholds = metrics.roc_curve(
    y_test, y_predict_randomForest)

auc = []
auc.append(round(metrics.auc(fpr_logistic, tpr_logistic), 2))
auc.append(round(metrics.auc(fpr_svm, tpr_svm), 2))
auc.append(round(metrics.auc(fpr_KNN, tpr_KNN), 2))
auc.append(round(metrics.auc(fpr_decisionTree, tpr_decisionTree), 2))
auc.append(round(metrics.auc(fpr_randomForest, tpr_randomForest), 2))

plt.plot(fpr_logistic, tpr_logistic, linestyle='--',
         color='orange', label='Logistic Regression')
plt.plot(fpr_svm, tpr_svm, linestyle='--', color='green', label='SVM')
plt.plot(fpr_KNN, tpr_KNN, linestyle='--', color='yellow', label='KNN')
plt.plot(fpr_decisionTree, tpr_decisionTree, linestyle='--',
         color='blue', label='Decision Tree')
plt.plot(fpr_randomForest, tpr_randomForest, linestyle='--',
         color='black', label='Random Forest')
plt.legend()
plt.show()


confusionmatrix = []
confusionmatrix.append(confusion_matrix(y_test, y_predict_logistic))
confusionmatrix.append(confusion_matrix(y_test, y_predict_svm))
confusionmatrix.append(confusion_matrix(y_test, y_predict_KNN))
confusionmatrix.append(confusion_matrix(y_test, y_predict_decisionTree))
confusionmatrix.append(confusion_matrix(y_test, y_predict_randomForest))


model_list = ['Logistic Regression', 'SVM',
              'KNN', 'Decision Tree', 'Random Forest']
fig = plt.figure(figsize=(18, 10))
for i in range(len(confusionmatrix)):
    cm = confusionmatrix[i]
    model = model_list[i]
    sub = fig.add_subplot(2, 3, i+1).set_title(model)
    cmPlot = sns.heatmap(cm, annot=True, cmap='Blues_r')
    cmPlot.set_xlabel('Predicted values')
    cmPlot.set_ylabel('Actual values')
plt.show()

# Create a DataFrame to store the predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Logistic Regression': y_predict_logistic,
    'SVM': y_predict_svm,
    'KNN': y_predict_KNN,
    'Decision Tree': y_predict_decisionTree,
    'Random Forest': y_predict_randomForest
})

# Display the predictions in a table using tkinter
root = tk.Tk()
root.title("Predictions Table")

frame = ttk.Frame(root)
frame.pack(fill='both', expand=True)

canvas = tk.Canvas(frame)
scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
scrollable_frame = ttk.Frame(canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

for r in range(len(predictions_df)):
    for c in range(len(predictions_df.columns)):
        tk.Label(scrollable_frame, text=predictions_df.iloc[r, c], borderwidth=1, relief="solid").grid(
            row=r, column=c, sticky="nsew")

for c in range(len(predictions_df.columns)):
    tk.Label(scrollable_frame, text=predictions_df.columns[c], borderwidth=1, relief="solid").grid(
        row=0, column=c, sticky="nsew")

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

root.mainloop()

user_input = []
predicted = []
for i, column in enumerate(df):
    # print('Enter the value of '+ column+":")
    if (column != 'target'):
        x = float(input('Enter the value of ' + column+":"))
        user_input.append(x)
predicted.append(user_input)

results = []
model_logistic = LogisticRegression(solver='liblinear')
model_logistic.fit(X.values, y.values)
y_predict_logistic = model_logistic.predict(predicted)
results.append(y_predict_logistic)
model_svm = SVC()
model_svm.fit(X.values, y.values)
y_predict_svm = model_svm.predict(predicted)
results.append(y_predict_svm)
model_KNN = KNeighborsClassifier()
model_KNN.fit(X.values, y.values)
y_predict_KNN = model_KNN.predict(predicted)
results.append(y_predict_KNN)
model_decisionTree = DecisionTreeClassifier()
model_decisionTree.fit(X.values, y.values)
y_predict_decisionTree = model_decisionTree.predict(predicted)
results.append(y_predict_decisionTree)
model_randomForest = RandomForestClassifier()
model_randomForest.fit(X.values, y.values)
y_predict_randomForest = model_randomForest.predict(predicted)
results.append(y_predict_randomForest)

for i in range(5):
    print(model_list[i] + ":")
    if (results[i] == 1):
        print("you have heart disease")
    else:
        print("you don't have heart disease")
print(3)

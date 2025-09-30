#!/usr/bin/env python
# coding: utf-8

# <h1>Importing Libraries and Read Data</h1>

# In[210]:


import pandas as pd
 

train = pd.read_csv(r"C:\Users\MALIIK\Downloads\titanic\train.csv")
testdata = pd.read_csv(r"C:\Users\MALIIK\Downloads\titanic\test.csv")

train.head()


# <h1>Exploratory Data Analysis</h1>

# In[211]:


print(train.head())
print(train.info())
print(train.describe())
print(train.shape)
print(train.columns)


# In[212]:


import matplotlib.pyplot as plt
train["Age"].hist(bins=20)
plt.show()


# In[213]:


train["Sex"].value_counts().plot(kind="bar")


# In[220]:


train.groupby("Sex")["Survived"].mean()


# <h1>Data Preprocessing and Feature Engineering</h1>

# In[215]:


def preprocess(df):
    #Remove unecessary columns
    df=df.drop(["PassengerId","Ticket","Cabin"],axis=1)
    print("after droping unecessary columns \n",df.head())
    
    #handling missing values
    print("before handling missing values: \n",df.isnull().any())
    df["Age"].fillna(df["Age"].mean())
    df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Fare"].fillna(df["Fare"].median())
    
    #Feature Engineering

    #extracting titles from names
    df["Title"]=df["Name"].str.extract("([A-Za-z]+)\.",expand=False)
    df["Title"]=df["Title"].replace(["Lady", "Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"],"Rare")
    df["Title"]=df["Title"].replace({"Mlle":"Miss", "Ms":"Miss", "Mme":"Mrs"})
    
    #removing name column
    df=df.drop("Name",axis=1)
    
    #making columns of familysize and IsAlone
    df["Familysize"]=df["SibSp"]+df["Parch"]+1
    df["IsAlone"]=0
    df.loc[df["Familysize"]==1,"IsAlone"]=1
    
    #maping male with 1 and female with 0
    df["Sex"]=df["Sex"].map({"male":1,"female":0})
    
    #making dummy columns
    df = pd.get_dummies(df, columns=["Embarked", "Title"], drop_first=True,dtype=int)
    print("first five rows \n",df.head())
    return df
    

    


# In[ ]:





# In[216]:


train = preprocess(train)
test = preprocess(testdata)

x= train.drop("Survived", axis=1)
y= train["Survived"]
x_test = test


# In[218]:


train.corr()


# <h1>Applying Train-Test-Split and Applying different models For Comparing</h1>

# In[142]:


#Import Libraries
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


#Train Test Split
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)

#Logistic Regression
log_reg=LogisticRegression(max_iter=1000)
log_reg.fit(x_train,y_train)
y_pred=log_reg.predict(x_val)
print(" logistic regression Validation Accuracy:", accuracy_score(y_val, y_pred))

#Decision Tree
dtree=DecisionTreeClassifier()
dtree.fit(x_train,y_train)
y_pred=dtree.predict(x_val)
print(" decision tree Validation Accuracy:", accuracy_score(y_val, y_pred))

#Random Forest
random=RandomForestClassifier()
random.fit(x_train,y_train)
y_pred=random.predict(x_val)
print("Random forest Validation Accuracy:", accuracy_score(y_val, y_pred))

#k nearest neighbor
knear=KNeighborsClassifier()
knear.fit(x_train,y_train)
y_pred=knear.predict(x_val)
print("K nearest neighbor Validation Accuracy:", accuracy_score(y_val, y_pred))

#SVM
svm=SVC()
svm.fit(x_train,y_train)
y_pred=svm.predict(x_val)
print("SVM Validation Accuracy:", accuracy_score(y_val, y_pred))

#Gradient Boosting Classifier
GBC=GradientBoostingClassifier()
GBC.fit(x_train,y_train)
y_pred=GBC.predict(x_val)
print("gradient boosting Validation Accuracy:", accuracy_score(y_val, y_pred))


# <h1>Finally applying best accuracy model on full dataset and making predictions</h1>

# In[132]:


random.fit(x, y)

# Predict on test.csv
predictions = random.predict(x_test)

# Create submission file
submission = pd.DataFrame({
    "PassengerId": testdata["PassengerId"], 
    "Survived": predictions
})
submission.to_csv("perdictions.csv",index=False)


# <h1>Finally applying best accuracy model on full dataset and making predictions</h1>

# In[133]:


GBC.fit(x, y)

# Predict on test.csv
predictionsGBC = GBC.predict(x_test)

# Create submission file
submission = pd.DataFrame({
    "PassengerId": testdata["PassengerId"], 
    "Survived": predictionsGBC
})
submission.to_csv("perdictionsGBC.csv",index=False)


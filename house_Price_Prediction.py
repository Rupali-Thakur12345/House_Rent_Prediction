import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv(r"C:\Users\user\Downloads\machine_learning_project\housing_price_dataset.csv")
print(pd.DataFrame(data))
print(data.isnull().sum())
#handle the Categorical data (Neighborhood)
data_label=data.copy()
le=LabelEncoder()
data_label['Neighborhood']=le.fit_transform(data_label['Neighborhood']) #0-rural, 1-suburb, 2-urban
print(data_label.head(10))

X =data_label.drop("Price",axis=1) #feature
y=data_label["Price"]   #target

# split data into tain and test
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=40)
#train model
model=LinearRegression()
model.fit(X_train,y_train)
#predict
y_pred=model.predict(X_test)

#evaluate
print("Mean Squared Error:",mean_squared_error(y_test,y_pred))
print("Mean Absolue Error:",mean_absolute_error(y_test,y_pred))
print("root mean squared Error:",root_mean_squared_error(y_test,y_pred))
print("R2:",r2_score(y_test,y_pred))

#scatter plot:Actual & predictied
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test,y=y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Oredicted price")
plt.title("Actual vs Predicted House price")
plt.show()

